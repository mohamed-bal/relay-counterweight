from __future__ import annotations

from typing import Any

import numpy as np

from conftest import N_VOCAB, record_diff
from relaycw import (
    CONTROLS,
    Enc,
    Probe,
    build_data,
    calibration,
    measure_controls,
    specificity,
    stat_gate,
    summarize,
)
from relaycw.controls import K_DRAWS

TOL = 1e-6
ARRAYS = (("d", "d"), ("r", "r"), ("r_ln", "rln"), ("r_blocks", "rblk"), ("y_clean", "yc"))
ROW17_KEYS = ("rho", "rho_ln", "rho_blocks", "c_dr", "c_dr_ln", "c_dr_blocks", "kappa", "damage_frozen", "n")
ROW18_KEYS = (
    "rho",
    "rho_ln",
    "rho_blocks",
    "c_dr",
    "c_dr_ln",
    "c_dr_blocks",
    "b",
    "b_ln",
    "b_blocks",
    "damage_frozen",
    "n",
)


def diff(a: Any, b: Any) -> float:
    if a is None or b is None:
        assert a is None and b is None
        return 0.0
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    assert a.shape == b.shape
    return float(np.max(np.abs(a - b))) if a.size else 0.0


def passes_diff(name: str, passes: Any, xs: dict[str, np.ndarray]) -> float:
    return max(record_diff(f"{name} {lib}", diff(getattr(passes, lib), xs[src])) for lib, src in ARRAYS)


def rows_diff(name: str, lib: dict[str, Any], src: dict[str, Any], keys: tuple[str, ...]) -> float:
    return max(record_diff(f"{name} {k}", diff(lib[k], src[k])) for k in keys)


def test_build_data_matches_source(source: Any, tiny_data: dict[str, Any]) -> None:
    src = source.R.build_data(source.R.Enc(None, n_vocab=N_VOCAB, bos=0), (130, 256))
    assert tiny_data["sha256"] == src["sha256"]
    assert tiny_data["sha256_task"] == src["sha256_task"]
    assert build_data(Enc(None, n_vocab=N_VOCAB, bos=0), (130, 256))["sha256"] == src["sha256"]


def test_calibration_matches_source(source: Any) -> None:
    values, ok = calibration()
    src, src_ok = source.calib.calibration()
    assert ok and src_ok
    names = dict(relay="AMP", counterweight="COMP", null="NULL")
    worst = max(diff(values[a][k], src[str(a)][v]) for a in values for k, v in names.items())
    assert record_diff("round12 calibration rho", worst) <= TOL


def test_stat_gate_matches_source(source: Any) -> None:
    ok, rows = stat_gate()
    src_ok, src_rows = source.R.stat_gate()
    assert ok and src_ok
    worst = max(
        diff(r[k], s[k]) for r, s in zip(rows, src_rows, strict=True) for k in ("counterweight", "relay", "null")
    )
    assert record_diff("round17 stat_gate", worst) <= TOL


def test_mean_z_and_selection_match_round17(library_run: dict, source_run: dict) -> None:
    src = source_run["r17"]
    worst = max(
        diff(library_run["means"][key][layer].numpy(), src["mz"][key][layer].numpy())
        for key in src["mz"]
        for layer in src["mz"][key]
    )
    assert record_diff("round17 mean_z", worst) <= TOL
    assert library_run["heads"] == src["heads"]
    assert record_diff("round17 select e2", diff(library_run["e2"], src["e2"])) <= TOL


def test_full_dose_matches_round17_measure(source: Any, library_run: dict, source_run: dict) -> None:
    src, r18 = source_run["r17"], source_run["r18"]
    for i, res in enumerate(library_run["doses"]):
        p = res.passes[1.0]
        for lib, key in (("d", "d"), ("r_ln", "rln"), ("y_clean", "yc")):
            assert record_diff(f"round17 alpha=1 {lib}", diff(getattr(p, lib), src["xs"][i][key])) <= TOL
        ours = summarize(p)
        via_round18 = source.R.head_row({**src["xs"][i], **r18["xs"][(i, 1.0)]}, [res.head], 0.0)
        for k in ROW17_KEYS:
            between = record_diff(f"source round17 vs round18 alpha=1 {k}", diff(src["rows"][i][k], via_round18[k]))
            assert record_diff(f"round17 alpha=1 {k}", diff(ours[k], src["rows"][i][k])) <= max(TOL, between)
        assert record_diff("round17 bookkeeping", diff(res.bookkeeping[1.0], src["book"][i])) <= TOL


def test_full_dose_r_matches_round17_as_closely_as_round18_does(library_run: dict, source_run: dict) -> None:
    r17, r18 = source_run["r17"], source_run["r18"]
    for i, res in enumerate(library_run["doses"]):
        for lib, key in (("r", "r"), ("r_blocks", "rblk")):
            between_sources = record_diff(
                f"source round17 vs round18 alpha=1 {lib}", diff(r17["xs"][i][key], r18["xs"][(i, 1.0)][key])
            )
            ours = record_diff(f"round17 alpha=1 {lib}", diff(getattr(res.passes[1.0], lib), r17["xs"][i][key]))
            assert ours <= max(TOL, between_sources)


def test_doses_match_round18_measure_dose(source: Any, library_run: dict, source_run: dict) -> None:
    src = source_run["r18"]
    for i, res in enumerate(library_run["doses"]):
        for a, p in res.passes.items():
            x = src["xs"][(i, a)]
            assert passes_diff(f"round18 alpha={a}", p, x) <= TOL
            assert rows_diff(f"round18 alpha={a}", summarize(p), source.Q.dose_row(x), ROW18_KEYS) <= TOL
            if a > 0:
                assert record_diff("round18 bookkeeping", diff(res.bookkeeping[a], src["book"][(i, a)])) <= TOL
        assert record_diff("round18 zero-dose noise", diff(res.zero_noise, src["zero"][i])) <= TOL
    lin = max(res.linearity for res in library_run["doses"])
    assert record_diff("round18 linearity of d", diff(lin, src["lin_d"])) <= TOL


def test_controls_match_round18c_measure_specific(library_run: dict, source_run: dict) -> None:
    src = source_run["r18c"]
    for i, res in enumerate(library_run["controls"]):
        for kind in CONTROLS:
            for j in range(K_DRAWS):
                key = (i, (kind, 1.0, j))
                assert passes_diff(f"round18c {kind}", res.controls[kind][j], src["xs"][key]) <= TOL
                assert record_diff("round18c scale", diff(res.scale[kind][j], src["scale"][key])) <= TOL
            if (i, (kind, 1.0, 0)) in src["book"]:
                book = diff(res.bookkeeping[kind], src["book"][(i, (kind, 1.0, 0))])
                assert record_diff("round18c bookkeeping", book) <= TOL
    norm = max(res.norm_error for res in library_run["controls"])
    assert record_diff("round18c norm-match error", diff(norm, src["nerr"])) <= TOL


def test_mean_doses_match_round18c_additive_path(library_run: dict, source_run: dict) -> None:
    src = source_run["r18c"]
    for i, res in enumerate(library_run["doses"]):
        for a in (0.0, 0.03, 1.0):
            assert passes_diff(f"round18c mean alpha={a}", res.passes[a], src["xs"][(i, ("mean", a, 0))]) <= TOL


def test_specificity_matches_round18c(library_run: dict, source_run: dict) -> None:
    src_rows = source_run["r18c"]["rows"]
    for res, ctl, row in zip(library_run["doses"], library_run["controls"], src_rows, strict=True):
        head = summarize(res.passes[1.0])
        draws = {kind: [summarize(p) for p in ctl.controls[kind]] for kind in CONTROLS}
        s = specificity(head, draws)
        worst = max(diff(s[kind], row["specificity"][kind]) for kind in CONTROLS)
        assert record_diff("round18c specificity S", worst) <= TOL


def test_null_gate_matches_round17(library_run: dict, source_run: dict) -> None:
    err, scale = library_run["null"]
    src_err, src_scale = source_run["r17"]["null"]
    assert record_diff("round17 null gate error", diff(err, src_err)) <= TOL
    assert record_diff("round17 null gate scale", diff(scale, src_scale)) <= TOL


def test_identity_rotation_reproduces_mean_ablation(
    library_run: dict, tiny_data: dict[str, Any], tiny_models: dict
) -> None:
    kind = "rot_n"
    task = library_run["task"]
    heads = library_run["heads"][:2]
    with Probe(tiny_models[library_run["parallel"]]) as probe:
        res = measure_controls(
            probe,
            task,
            tiny_data[task]["ev"],
            library_run["means"],
            heads,
            library_run["wmean"],
            kinds=(kind,),
            draws=1,
            identity=True,
        )
    for r, mean_res in zip(res, library_run["doses"][:2], strict=True):
        got = summarize(r.controls[kind][0])["rho_blocks"]
        want = summarize(mean_res.passes[1.0])["rho_blocks"]
        assert abs(got - want) < 1e-5
