from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import torch

from conftest import record_diff
from relaycw import DOSES, Enc, Probe, build_data, load_pythia, mean_z, measure, select_heads, summarize, unembed_mean

TOL = 1e-6
REPO, STEP, TOKENIZER = "EleutherAI/pythia-160m", 143000, "EleutherAI/pythia-70m"
ARRAYS = (("d", "d"), ("r", "r"), ("r_ln", "rln"), ("r_blocks", "rblk"), ("y_clean", "yc"))
KEYS = ("rho", "rho_ln", "rho_blocks", "c_dr", "c_dr_ln", "c_dr_blocks", "damage_frozen")


def worst(lib: Any, src: dict[str, np.ndarray], pairs: tuple[tuple[str, str], ...] = ARRAYS) -> float:
    return max(float(np.max(np.abs(getattr(lib, a) - src[b]))) for a, b in pairs)


@pytest.mark.slow
def test_pythia_160m_one_head_matches_round17_and_round18(source: Any) -> None:
    from transformers import AutoTokenizer

    R, Q = source.R, source.Q
    tok = AutoTokenizer.from_pretrained(TOKENIZER, revision=f"step{STEP}")
    data = build_data(Enc(tok))
    src_data = R.build_data(R.Enc(tok), R.IND_RANGE)
    assert data["sha256"] == src_data["sha256"]
    task = "ioi"
    split = data[task]
    model = load_pythia(REPO, STEP, "cpu")
    with Probe(model) as probe:
        means = mean_z(probe, split["mu"])
        wmean = unembed_mean(probe.unembed, len(tok))
        heads, _ = select_heads(probe, task, split["sel"], means, wmean)
        head = heads[0]
        res = measure(probe, task, split["ev"], means, [head], wmean, doses=DOSES)[0]
    dev = torch.device("cpu")
    with torch.no_grad():
        probe = R.Probe(model)
        try:
            wm = probe.WU[: len(tok)].mean(0)
            mz = R.mean_z_by_key(probe, split["mu"], dev)
            top, _, _ = R.select(task, probe, split["sel"], mz, dev, probe.WU, wm)
            xs17, book17, _ = R.measure(task, probe, split["ev"], mz, dev, probe.WU, wm, [[head]])
        finally:
            probe.close()
        probe = Q.DoseProbe(model)
        try:
            xs18, _, _, _ = Q.measure_dose(task, probe, split["ev"], mz, dev, probe.WU, wm, [[head]])
        finally:
            probe.close()
    assert tuple(top[0]) == head
    exact = (("d", "d"), ("r_ln", "rln"), ("y_clean", "yc"))
    assert record_diff("pythia-160m round17 alpha=1 d, r_ln, y_clean", worst(res.passes[1.0], xs17[0], exact)) <= TOL
    for lib_key, src_key in (("r", "r"), ("r_blocks", "rblk")):
        between = float(np.max(np.abs(xs17[0][src_key] - xs18[(0, 1.0)][src_key])))
        record_diff(f"pythia-160m source round17 vs round18 alpha=1 {lib_key}", between)
        ours = worst(res.passes[1.0], xs17[0], ((lib_key, src_key),))
        assert record_diff(f"pythia-160m round17 alpha=1 {lib_key}", ours) <= max(TOL, between)
    row = R.head_row(xs17[0], [head], book17[0])
    via_round18 = R.head_row({**xs17[0], **xs18[(0, 1.0)]}, [head], book17[0])
    lib = summarize(res.passes[1.0])
    for k in KEYS:
        between = record_diff(f"pythia-160m source round17 vs round18 alpha=1 {k}", abs(row[k] - via_round18[k]))
        assert record_diff(f"pythia-160m round17 alpha=1 {k}", abs(lib[k] - row[k])) <= max(TOL, between)
    for a in DOSES:
        assert record_diff("pythia-160m round18 arrays", worst(res.passes[a], xs18[(0, a)])) <= TOL
        ref = Q.dose_row(xs18[(0, a)])
        got = summarize(res.passes[a])
        gap = max(abs(got[k] - ref[k]) for k in KEYS + ("b", "b_ln", "b_blocks"))
        assert record_diff("pythia-160m round18 summary", gap) <= TOL
    assert record_diff("pythia-160m bookkeeping", max(res.bookkeeping.values())) < 1e-3
