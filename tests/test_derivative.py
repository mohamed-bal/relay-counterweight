from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
import torch
import torch.autograd.forward_ad as fwad

from relaycw import Probe, mean_z, measure, select_heads, summarize_doses, unembed_mean
from relaycw.derivative import (
    CALIBRATION_BETA,
    CALIBRATION_V,
    ForwardModeError,
    calibration_exact,
    calibration_inputs,
    calibration_tangents,
    chunk_state,
    derivative,
    exact_dose_ratio,
    finite_readouts,
    head_tangents,
    signed_passes,
    slopes,
)
from relaycw.gates import BOOKKEEPING_TOL, CALIBRATION_TOL
from relaycw.passes import Passes
from relaycw.readout import SLOPE_KEYS, coupling_stats

FP32_UNIT_ROUNDOFF = 2.0**-24
ROUNDING_ULPS = 64
FD_STEP = 0.02
NOISE_STEP = 1e-3
NOISE_WINDOWS = (-6, 0, 6)
NOISE_REACH = 9
PEAK_FACTOR = 2.0
STENCIL = {2: -1.0, 1: 8.0, -1: -8.0, -2: 1.0}
STENCIL_DENOM = 12.0
FIFTH = {3: 1.0, 2: -4.0, 1: 5.0, -1: -5.0, -2: 4.0, -3: -1.0}
SIXTH = {-3: 1.0, -2: -6.0, -1: 15.0, 0: -20.0, 1: 15.0, 2: -6.0, 3: 1.0}
MUTATION = 0.99
SYM_DOSE = 0.02
SIGMA_ALLOWANCE = 5.0
BIAS_MUTATION = 0.05
RICHARDSON = {1: 2.0 / 3.0, 2: -1.0 / 6.0}
EQUIVALENCE_DOSES = (0.03, 0.3, 1.0)
D1_ULPS = 16
HELD_OUT_PARALLEL = False
HELD_OUT_TASK = "ioi"
HELD_OUT_HEADS = slice(3, 6)
HELD_OUT_CHUNKS = slice(3, 6)
FD_CHUNKS = 3
N_HEADS = 3
CASES = [(True, "ioi"), (False, "ioi"), (True, "induction_w"), (False, "induction_w")]
PASSES = ("frozen", "ln", "full")
FIELDS = ("d", "r", "r_ln", "r_blocks")
COMBOS = dict(
    frozen=(("frozen", 1.0),),
    ln=(("ln", 1.0),),
    full=(("full", 1.0),),
    d=(("frozen", 1.0),),
    r=(("full", 1.0), ("frozen", -1.0)),
    r_ln=(("ln", 1.0), ("frozen", -1.0)),
    r_blocks=(("full", 1.0), ("ln", -1.0)),
)
SLOPE_FIELDS = dict(b="r", b_ln="r_ln", b_blocks="r_blocks")


def combine(values: torch.Tensor, name: str) -> torch.Tensor:
    return sum(sign * values[PASSES.index(p)] for p, sign in COMBOS[name])


def stencil_noise_gain() -> float:
    return math.sqrt(sum(c * c for c in STENCIL.values())) / STENCIL_DENOM


def sixth_noise_gain() -> float:
    return math.sqrt(sum(c * c for c in SIXTH.values()))


def noise_samples(near: dict[int, torch.Tensor]) -> torch.Tensor:
    return torch.cat([sum(c * near[center + k] for k, c in SIXTH.items()) for center in NOISE_WINDOWS])


def noise_peak(near: dict[int, torch.Tensor]) -> float:
    return float(noise_samples(near).abs().max()) / sixth_noise_gain()


def fd_check(far: dict[int, torch.Tensor], near: dict[int, torch.Tensor], tangent: torch.Tensor):
    h = FD_STEP
    central = sum(c * far[k] for k, c in STENCIL.items()) / (STENCIL_DENOM * h)
    fifth = sum(c * far[k] for k, c in FIFTH.items()) / (2 * h**5)
    rounding = PEAK_FACTOR * noise_peak(near) * stencil_noise_gain() / h
    truncation = h**4 * float(fifth.abs().max()) / 30
    tol = rounding + truncation + ROUNDING_ULPS * FP32_UNIT_ROUNDOFF * tangent.abs()
    return (tangent - central).abs(), tol


def field_grid(grid: dict[int, torch.Tensor], name: str) -> dict[int, torch.Tensor]:
    return {k: combine(v, name) for k, v in grid.items()}


def fd_passes(check: dict, name: str, scale: float = 1.0) -> bool:
    err, tol = fd_check(field_grid(check["far"], name), field_grid(check["near"], name), scale * check["tangent"][name])
    return bool((err <= tol).all())


def finite_difference_data(probe: Probe, task: str, chunks: list, means: dict, head, wmean) -> list[dict]:
    out = []
    for chunk in chunks:
        s = chunk_state(probe, task, chunk, means[chunk["key"]], wmean)
        far = {k: finite_readouts(s, head, k * FD_STEP).double() for k in range(-3, 4)}
        near = {k: finite_readouts(s, head, k * NOISE_STEP).double() for k in range(-NOISE_REACH, NOISE_REACH + 1)}
        tangent32 = head_tangents(s, head)[:3]
        tangent = {name: combine(tangent32, name).double() for name in FIELDS}
        out.append(dict(far=far, near=near, tangent=tangent, tangent32=tangent32))
    return out


@pytest.fixture(scope="module", params=CASES, ids=[f"{'parallel' if p else 'sequential'}-{t}" for p, t in CASES])
def exact_run(request: pytest.FixtureRequest, tiny_data: dict[str, Any], tiny_models: dict) -> dict[str, Any]:
    parallel, task = request.param
    split = tiny_data[task]
    chunks = split["ev"][:FD_CHUNKS]
    with Probe(tiny_models[parallel]) as probe:
        means = mean_z(probe, split["mu"])
        wmean = unembed_mean(probe.unembed, 256)
        heads, _ = select_heads(probe, task, split["sel"], means, wmean, k=N_HEADS)
        exact = derivative(probe, task, chunks, means, heads, wmean)
        unit = measure(probe, task, chunks, means, heads, wmean, doses=EQUIVALENCE_DOSES)
        doses = [m * SYM_DOSE for m in (1, 2, 4)]
        signed = {a: signed_passes(probe, task, chunks, means, heads, wmean, a) for a in [*doses, *(-a for a in doses)]}
        equivalent = {a: signed_passes(probe, task, chunks, means, heads, wmean, a) for a in EQUIVALENCE_DOSES}
        fd = [finite_difference_data(probe, task, chunks, means, head, wmean) for head in heads]
    return dict(task=task, heads=heads, exact=exact, unit=unit, signed=signed, equivalent=equivalent, fd=fd)


@pytest.fixture(scope="module")
def held_out_fd(tiny_data: dict[str, Any], tiny_models: dict) -> dict[str, Any]:
    split = tiny_data[HELD_OUT_TASK]
    chunks = split["ev"][HELD_OUT_CHUNKS]
    with Probe(tiny_models[HELD_OUT_PARALLEL]) as probe:
        means = mean_z(probe, split["mu"])
        wmean = unembed_mean(probe.unembed, 256)
        ranked, _ = select_heads(probe, HELD_OUT_TASK, split["sel"], means, wmean, k=HELD_OUT_HEADS.stop)
        heads = ranked[HELD_OUT_HEADS]
        fd = [finite_difference_data(probe, HELD_OUT_TASK, chunks, means, head, wmean) for head in heads]
    return dict(heads=heads, fd=fd, n_chunks=len(chunks))


def assert_fd_matches(run: dict) -> None:
    for head, checks in zip(run["heads"], run["fd"], strict=True):
        for check in checks:
            for name in FIELDS:
                assert fd_passes(check, name), (head, name)


def assert_fd_rejects_mutation(run: dict) -> None:
    for head, checks in zip(run["heads"], run["fd"], strict=True):
        for name in FIELDS:
            assert not all(fd_passes(check, name, MUTATION) for check in checks), (head, name)


def test_jvp_matches_fourth_order_central_differences(exact_run: dict) -> None:
    assert_fd_matches(exact_run)


def test_the_finite_difference_check_rejects_a_one_percent_error(exact_run: dict) -> None:
    assert_fd_rejects_mutation(exact_run)


def test_held_out_jvp_matches_fourth_order_central_differences(held_out_fd: dict) -> None:
    assert len(held_out_fd["heads"]) == 3
    assert held_out_fd["n_chunks"] == 3
    assert_fd_matches(held_out_fd)


def test_held_out_check_rejects_a_one_percent_error(held_out_fd: dict) -> None:
    assert_fd_rejects_mutation(held_out_fd)


def test_exact_passes_are_the_chunk_tangents(exact_run: dict) -> None:
    for res, checks in zip(exact_run["exact"], exact_run["fd"], strict=True):
        for name in FIELDS:
            joined = np.concatenate([combine(c["tangent32"], name).double().numpy() for c in checks])
            assert np.array_equal(getattr(res.passes, name), joined)


def test_signed_passes_reproduce_measure_bit_for_bit(exact_run: dict) -> None:
    for alpha in EQUIVALENCE_DOSES:
        for got, res in zip(exact_run["equivalent"][alpha], exact_run["unit"], strict=True):
            want = res.passes[alpha]
            for name in (*FIELDS, "y_clean"):
                assert np.array_equal(getattr(got, name), getattr(want, name)), (alpha, name)


def test_frozen_derivative_equals_unit_dose_direct_effect(exact_run: dict) -> None:
    for res, fin in zip(exact_run["exact"], exact_run["unit"], strict=True):
        unit = fin.passes[1.0]
        scale = float(np.abs(unit.y_clean).max() + np.abs(unit.d).max())
        tol = D1_ULPS * FP32_UNIT_ROUNDOFF * scale
        assert np.abs(res.passes.d - unit.d).max() <= tol
        assert np.array_equal(res.passes.y_clean, unit.y_clean)


def pooled_sigma(checks: list[dict], name: str) -> float:
    sixth = torch.cat([noise_samples(field_grid(check["near"], name)) for check in checks])
    return float(torch.sqrt((sixth * sixth).mean())) / sixth_noise_gain()


def slope_weights(p: Passes, key: str) -> tuple[np.ndarray, np.ndarray]:
    d, v = p.d, getattr(p, SLOPE_FIELDS[key])
    var_d = float(np.var(d))
    assert var_d > 0
    scale = d.size * var_d
    dc, vc = d - d.mean(), v - v.mean()
    return (vc - 2 * slopes(p)[key] * dc) / scale, dc / scale


def pass_coefficients(key: str, a: np.ndarray, b: np.ndarray) -> dict[str, np.ndarray]:
    if key == "b":
        return dict(frozen=a - b, full=b)
    if key == "b_ln":
        return dict(frozen=a - b, ln=b)
    return dict(frozen=a, full=b, ln=-b)


def combination(signed: dict, i: int, weights: dict[int, float], key: str, sigma: dict) -> tuple[float, float]:
    value, variance, clean = 0.0, 0.0, 0.0
    for m, w in weights.items():
        for alpha in (m * SYM_DOSE, -(m * SYM_DOSE)):
            p = signed[alpha][i]
            value += w * slopes(p)[key]
            a, b = slope_weights(p, key)
            clean = clean - w * a
            for name, c in pass_coefficients(key, a, b).items():
                variance += w * w * float((c * c).sum()) * sigma[name] ** 2
    variance += sigma["ln"] ** 2 * float(np.sum(clean * clean))
    return value, math.sqrt(variance)


def richardson_weights(m0: int) -> dict[int, float]:
    return {m0 * m: w for m, w in RICHARDSON.items()}


def truncation_weights() -> dict[int, float]:
    out: dict[int, float] = {}
    for sign, m0 in ((1.0, 2), (-1.0, 1)):
        for m, w in richardson_weights(m0).items():
            out[m] = out.get(m, 0.0) + sign * w / 15
    return out


def richardson_checks(exact_run: dict) -> list[dict]:
    rows = []
    for i, (res, checks) in enumerate(zip(exact_run["exact"], exact_run["fd"], strict=True)):
        sigma = {name: pooled_sigma(checks, name) for name in PASSES}
        b0 = slopes(res.passes)
        for key in SLOPE_KEYS:
            r1, s1 = combination(exact_run["signed"], i, richardson_weights(1), key, sigma)
            r2, s2 = combination(exact_run["signed"], i, richardson_weights(2), key, sigma)
            trunc, s_trunc = combination(exact_run["signed"], i, truncation_weights(), key, sigma)
            margin = abs(trunc) + SIGMA_ALLOWANCE * s_trunc
            rows.append(
                dict(
                    head=res.head,
                    key=key,
                    b0=b0[key],
                    r1=r1,
                    r2=r2,
                    allow1=SIGMA_ALLOWANCE * s1 + margin,
                    allow2=SIGMA_ALLOWANCE * s2 + 16 * margin,
                )
            )
    return rows


def richardson_fails(row: dict, b0: float) -> bool:
    return abs(row["r1"] - b0) > row["allow1"] or abs(row["r2"] - b0) > row["allow2"]


def test_symmetric_doses_extrapolate_to_the_exact_slope(exact_run: dict) -> None:
    rows = richardson_checks(exact_run)
    assert len(rows) == N_HEADS * len(SLOPE_KEYS)
    for row in rows:
        assert not richardson_fails(row, row["b0"]), row


def test_symmetric_slope_check_rejects_a_biased_exact_slope(exact_run: dict) -> None:
    for row in richardson_checks(exact_run):
        assert richardson_fails(row, row["b0"] * (1 + BIAS_MUTATION)), row
        assert richardson_fails(row, row["b0"] * (1 - BIAS_MUTATION)), row


def test_exact_dose_ratio_matches_summarize_doses(exact_run: dict) -> None:
    for res, fin in zip(exact_run["exact"], exact_run["unit"], strict=True):
        independent = summarize_doses({0.0: res.passes, 1.0: fin.passes[1.0]}, small=0.0)["dose_ratio"]
        assert exact_dose_ratio(res.passes, fin.passes[1.0]) == independent


def test_derivative_bookkeeping_is_below_tolerance(exact_run: dict) -> None:
    for res in exact_run["exact"]:
        assert res.bookkeeping <= BOOKKEEPING_TOL


def test_zero_dose_full_pass_is_the_clean_pass(exact_run: dict) -> None:
    for res in exact_run["exact"]:
        assert res.zero_noise == 0.0


def test_calibration_networks_give_exact_signs() -> None:
    rho, ok = calibration_exact()
    assert ok
    assert abs(rho["counterweight"] + 1) <= ROUNDING_ULPS * FP32_UNIT_ROUNDOFF
    assert abs(rho["relay"] - 1) <= CALIBRATION_TOL
    assert rho["null"] == 0.0


def test_calibration_tangents_match_closed_forms() -> None:
    h, _ = calibration_inputs(8, 12000)
    h = h.double().numpy()
    v, beta = CALIBRATION_V, CALIBRATION_BETA
    sech2 = 1 - np.tanh(beta * h) ** 2
    expected = dict(
        counterweight=(-v * h, v * h),
        relay=(-v * h, -v * h * sech2),
        null=(-v * h, np.zeros_like(h)),
    )
    tol = ROUNDING_ULPS * FP32_UNIT_ROUNDOFF * v
    tangents = calibration_tangents()
    for name, (d, r) in expected.items():
        got_d, got_r = tangents[name]
        assert np.abs(got_d - d).max() <= tol, name
        assert np.abs(got_r - r).max() <= tol, name
    relay_rho = coupling_stats(*expected["relay"])["rho"]
    assert abs(coupling_stats(*tangents["relay"])["rho"] - relay_rho) <= tol


@pytest.mark.parametrize("grad_enabled", [True, False])
def test_autograd_state_is_unchanged(grad_enabled: bool, tiny_data: dict[str, Any], tiny_models: dict) -> None:
    split = tiny_data["ioi"]
    previous = torch.is_grad_enabled()
    torch.set_grad_enabled(grad_enabled)
    try:
        with Probe(tiny_models[True]) as probe:
            means = mean_z(probe, split["mu"][:1])
            wmean = unembed_mean(probe.unembed, 256)
            res = derivative(probe, "ioi", split["ev"][:1], means, [(1, 0)], wmean)
            assert torch.is_grad_enabled() is grad_enabled
            again = derivative(probe, "ioi", split["ev"][:1], means, [(1, 0)], wmean)
        assert torch.is_grad_enabled() is grad_enabled
    finally:
        torch.set_grad_enabled(previous)
    assert np.array_equal(res[0].passes.r, again[0].passes.r)
    assert np.abs(res[0].passes.d).max() > 0


def test_missing_tangent_fails_closed(
    monkeypatch: pytest.MonkeyPatch, tiny_data: dict[str, Any], tiny_models: dict
) -> None:
    original = Probe.run

    def run_with_float_alpha(self: Probe, ids: torch.Tensor, **kw: Any):
        if isinstance(kw.get("alpha"), torch.Tensor):
            kw["alpha"] = float(fwad.unpack_dual(kw["alpha"]).primal)
        return original(self, ids, **kw)

    split = tiny_data["ioi"]
    with Probe(tiny_models[True]) as probe:
        means = mean_z(probe, split["mu"][:1])
        wmean = unembed_mean(probe.unembed, 256)
        monkeypatch.setattr(Probe, "run", run_with_float_alpha)
        with pytest.raises(ForwardModeError, match="no forward-mode tangent"):
            derivative(probe, "ioi", split["ev"][:1], means, [(1, 0)], wmean)


def test_nested_forward_level_raises_a_clear_error(tiny_data: dict[str, Any], tiny_models: dict) -> None:
    split = tiny_data["ioi"]
    with Probe(tiny_models[True]) as probe:
        means = mean_z(probe, split["mu"][:1])
        wmean = unembed_mean(probe.unembed, 256)
        with fwad.dual_level():
            with pytest.raises(ForwardModeError, match="outside that context"):
                derivative(probe, "ioi", split["ev"][:1], means, [(1, 0)], wmean)
        res = derivative(probe, "ioi", split["ev"][:1], means, [(1, 0)], wmean)
    assert len(res) == 1


def test_empty_heads_and_chunks_follow_measure(tiny_data: dict[str, Any], tiny_models: dict) -> None:
    split = tiny_data["ioi"]
    with Probe(tiny_models[True]) as probe:
        means = mean_z(probe, split["mu"][:1])
        wmean = unembed_mean(probe.unembed, 256)
        assert measure(probe, "ioi", split["ev"][:1], means, [], wmean) == []
        assert derivative(probe, "ioi", split["ev"][:1], means, [], wmean) == []
        assert signed_passes(probe, "ioi", split["ev"][:1], means, [], wmean, 0.5) == []
        with pytest.raises(ValueError):
            measure(probe, "ioi", [], means, [(0, 0)], wmean)
        with pytest.raises(ValueError):
            derivative(probe, "ioi", [], means, [(0, 0)], wmean)
