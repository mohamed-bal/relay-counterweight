from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
import pytest

from relaycw import corr, coupling, slope, summarize, summarize_doses
from relaycw.passes import Passes
from relaycw.stats import (
    BootstrapConfig,
    Guarded,
    bootstrap_dose_ratio,
    bootstrap_passes,
    dumps,
    groups_for,
    guarded_coupling,
    guarded_ratio,
    guarded_rho,
    guarded_slope,
    to_jsonable,
)

PASS_STATS = ("rho", "rho_ln", "rho_blocks", "c_dr", "c_dr_ln", "c_dr_blocks", "b", "b_ln", "b_blocks")
FAST = BootstrapConfig(n_resamples=300, seed=11)


def make_passes(d: np.ndarray, r: np.ndarray, r_ln: np.ndarray, rng: np.random.Generator) -> Passes:
    return Passes(d=d, r=r, r_ln=r_ln, r_blocks=r - r_ln, y_clean=rng.normal(size=d.shape[0]))


def grouped_data(seed: int, n_groups: int = 40, size: int = 25) -> tuple[Passes, np.ndarray]:
    rng = np.random.default_rng(seed)
    groups = np.repeat(np.arange(n_groups), size)
    a = rng.normal(size=n_groups)
    c = 0.5 * a + rng.normal(size=n_groups)
    d = a[groups] + 0.1 * rng.normal(size=groups.shape[0])
    r = c[groups] + 0.1 * rng.normal(size=groups.shape[0])
    r_ln = 0.3 * r + 0.2 * rng.normal(size=groups.shape[0])
    return make_passes(d, r, r_ln, rng), groups


def width(report: Any, name: str) -> float:
    interval = report.estimates[name].interval
    return interval.high - interval.low


def permuted(p: Passes, perm: np.ndarray) -> Passes:
    return Passes(d=p.d[perm], r=p.r[perm], r_ln=p.r_ln[perm], r_blocks=p.r_blocks[perm], y_clean=p.y_clean[perm])


def test_groups_for_repeats_induction_positions() -> None:
    chunks = [dict(cluster=np.array([0, 1])), dict(cluster=np.array([2]))]
    assert np.array_equal(groups_for("induction_w", chunks), np.repeat([0, 1, 2], 23))
    assert np.array_equal(groups_for("ioi", chunks), np.array([0, 1, 2]))
    assert groups_for("ioi", []).shape == (0,)


def test_groups_for_on_built_data(tiny_data: dict[str, Any]) -> None:
    ind = groups_for("induction_w", tiny_data["induction_w"]["ev"])
    ioi = groups_for("ioi", tiny_data["ioi"]["ev"])
    n_prompts = sum(c["ids"].shape[0] for c in tiny_data["induction_w"]["ev"])
    assert ind.shape == (n_prompts * 23,)
    assert np.array_equal(ind, np.repeat(np.arange(n_prompts), 23))
    n_ioi = sum(c["ids"].shape[0] for c in tiny_data["ioi"]["ev"])
    assert np.array_equal(ioi, np.arange(n_ioi))


def test_groups_is_a_required_keyword() -> None:
    p, groups = grouped_data(0, n_groups=5, size=4)
    with pytest.raises(TypeError):
        bootstrap_passes(p)
    with pytest.raises(TypeError):
        bootstrap_passes(p, groups)
    with pytest.raises(TypeError):
        bootstrap_dose_ratio(p, p)


def test_point_estimates_equal_readout_exactly() -> None:
    p, groups = grouped_data(0)
    rep = bootstrap_passes(p, groups=groups, config=FAST)
    reference = summarize(p)
    for name in PASS_STATS:
        assert rep.estimates[name].point.value == reference[name]


def test_dose_ratio_point_equals_summarize_doses_exactly() -> None:
    rng = np.random.default_rng(3)
    d1 = rng.normal(size=600)
    groups = np.repeat(np.arange(60), 10)
    passes = {}
    for a in (0.03, 1.0):
        r = -0.5 * a * a * d1 + 0.01 * a * rng.normal(size=600)
        r_ln = 0.2 * r + 0.001 * a * rng.normal(size=600)
        passes[a] = make_passes(a * d1, r, r_ln, rng)
    rep = bootstrap_dose_ratio(passes[0.03], passes[1.0], groups=groups, config=FAST)
    ratio = summarize_doses(passes)["dose_ratio"]
    assert rep.estimates["lambda"].point.value == ratio["b"]
    assert rep.estimates["lambda_ln"].point.value == ratio["b_ln"]
    assert rep.estimates["lambda_blocks"].point.value == ratio["b_blocks"]
    interval = rep.estimates["lambda"].interval
    assert interval.low is not None and interval.low <= ratio["b"] <= interval.high
    assert rep.estimates["lambda"].top_share is None


def test_perfect_correlation_gives_degenerate_interval() -> None:
    rng = np.random.default_rng(1)
    d = rng.normal(size=400)
    p = make_passes(d, 0.5 * d, 0.2 * d, rng)
    rep = bootstrap_passes(p, groups=np.repeat(np.arange(40), 10), config=FAST)
    for name, expected in (("rho", 1.0), ("rho_ln", 1.0), ("rho_blocks", 1.0), ("c_dr", 0.5), ("b", 0.5)):
        est = rep.estimates[name]
        assert est.point.value == pytest.approx(expected, abs=1e-12)
        assert est.interval.low == pytest.approx(expected, abs=1e-12)
        assert est.interval.high == pytest.approx(expected, abs=1e-12)
        assert est.interval.high - est.interval.low <= 1e-12
        assert est.interval.n_undefined == 0


@pytest.mark.parametrize("seed", range(3))
def test_group_interval_wider_than_example_interval(seed: int) -> None:
    p, groups = grouped_data(seed, n_groups=30, size=15)
    grouped = bootstrap_passes(p, groups=groups, config=FAST)
    example = bootstrap_passes(p, groups=None, config=FAST)
    for name in ("rho", "b", "c_dr"):
        assert width(grouped, name) > 2.0 * width(example, name)
    assert grouped.n_groups == 30
    assert example.n_groups == p.d.shape[0]


def test_none_groups_equals_one_group_per_example() -> None:
    p, _ = grouped_data(4, n_groups=20, size=10)
    a = bootstrap_passes(p, groups=None, config=FAST)
    b = bootstrap_passes(p, groups=np.arange(p.d.shape[0]), config=FAST)
    assert to_jsonable(a) == to_jsonable(b)


@pytest.mark.parametrize("seed", range(3))
def test_interleaved_group_labels_give_same_interval(seed: int) -> None:
    p, groups = grouped_data(seed, n_groups=20, size=10)
    labels = 7 * groups + 3
    perm = np.random.default_rng(300 + seed).permutation(groups.shape[0])
    a = bootstrap_passes(p, groups=labels, config=FAST)
    b = bootstrap_passes(permuted(p, perm), groups=labels[perm], config=FAST)
    assert a.n_groups == b.n_groups == 20
    for name in PASS_STATS:
        ea, eb = a.estimates[name], b.estimates[name]
        assert eb.point.value == pytest.approx(ea.point.value, abs=1e-12)
        assert eb.interval.low == pytest.approx(ea.interval.low, abs=1e-12)
        assert eb.interval.high == pytest.approx(ea.interval.high, abs=1e-12)
        assert eb.leave_one_group_out.low_group == ea.leave_one_group_out.low_group


def test_single_group_has_no_interval() -> None:
    p, _ = grouped_data(17, n_groups=4, size=10)
    one = np.zeros(p.d.shape[0], dtype=np.int64)
    rep = bootstrap_passes(p, groups=one, config=FAST)
    reference = summarize(p)
    assert rep.n_groups == 1
    for name in PASS_STATS:
        est = rep.estimates[name]
        assert est.point.value == reference[name]
        assert est.interval.low is None and est.interval.high is None
        assert est.interval.reason == "fewer than 2 groups"
        assert est.leave_one_group_out.low is None
        assert est.leave_one_group_out.reason == "fewer than 2 groups"
    lam = bootstrap_dose_ratio(p, p, groups=one, config=FAST).estimates["lambda"]
    assert lam.point.value == pytest.approx(1.0, abs=1e-12)
    assert lam.interval.low is None and lam.interval.reason == "fewer than 2 groups"


def test_near_zero_denominators_give_none_with_reason() -> None:
    rng = np.random.default_rng(5)
    d = rng.normal(size=100)
    zero = np.zeros(100)
    assert coupling(zero, d) == 0.0
    c = guarded_coupling(zero, d)
    assert c.value is None and "identically zero" in str(c.reason)
    tiny = guarded_coupling(1e-9 * d, d)
    assert tiny.value is None and "near zero" in str(tiny.reason)
    s = guarded_slope(np.full(100, 3.0), d)
    assert s.value is None and "float64 resolution" in str(s.reason)
    shifted_constant = guarded_rho(d, np.full(100, 1e7))
    assert shifted_constant.value is None and "float64 resolution" in str(shifted_constant.reason)
    assert corr(d, zero) == 0.0
    rho = guarded_rho(d, zero)
    assert rho.value is None and "identically zero" in str(rho.reason)
    ratio = guarded_ratio(1.0, 1e-12, scale=1.0)
    assert ratio.value is None and "rel_tol" in str(ratio.reason)
    assert guarded_ratio(1.0, 4.0, scale=1.0).value == 0.25
    nan = guarded_rho(np.array([1.0, np.nan, 2.0]), np.array([1.0, 2.0, 3.0]))
    assert nan.value is None and "non-finite" in str(nan.reason)


@pytest.mark.parametrize("seed", range(4))
def test_large_shift_keeps_rho_and_slope_defined(seed: int) -> None:
    rng = np.random.default_rng(400 + seed)
    d = rng.normal(size=500)
    r = rng.uniform(-1.0, 1.0) * d + rng.normal(size=500)
    d_shift, r_shift = d + 1e7, r + 1e7
    for a, b in ((d, r_shift), (d_shift, r), (d_shift, r_shift)):
        rho = guarded_rho(a, b)
        b_hat = guarded_slope(a, b)
        assert rho.value is not None and rho.value == corr(a, b)
        assert b_hat.value is not None and b_hat.value == slope(a, b)
        assert rho.value == pytest.approx(corr(d, r), abs=1e-6)
        assert b_hat.value == pytest.approx(slope(d, r), abs=1e-6)
    shifted = Passes(d=d_shift, r=r_shift, r_ln=r_shift, r_blocks=r_shift, y_clean=d)
    rep = bootstrap_passes(shifted, groups=np.repeat(np.arange(50), 10), config=BootstrapConfig(n_resamples=100))
    reference = summarize(shifted)
    for name in ("rho", "b"):
        est = rep.estimates[name]
        assert est.point.value == reference[name]
        assert est.interval.low is not None and est.interval.n_undefined == 0


def test_integer_inputs_are_coerced_to_float64() -> None:
    rng = np.random.default_rng(18)
    d = rng.integers(-4_000_000_000, 4_000_000_000, size=500, dtype=np.int64)
    r = 3 * d + rng.integers(-1_000_000_000, 1_000_000_000, size=500, dtype=np.int64)
    d_f, r_f = d.astype(np.float64), r.astype(np.float64)
    assert abs(coupling(d, r) - 3.0) > 0.1
    assert guarded_coupling(d, r).value == coupling(d_f, r_f)
    p = Passes(d=d, r=r, r_ln=r, r_blocks=r, y_clean=d)
    rep = bootstrap_passes(p, groups=np.repeat(np.arange(50), 10), config=BootstrapConfig(n_resamples=100))
    assert rep.estimates["c_dr"].point.value == coupling(d_f, r_f)
    assert rep.estimates["c_dr"].point.value == pytest.approx(3.0, abs=0.1)
    assert rep.estimates["b"].point.value == slope(d_f, r_f)
    assert rep.estimates["rho"].point.value == corr(d_f, r_f)
    assert rep.estimates["c_dr"].interval.low is not None


def test_undefined_point_blocks_interval_and_leave_one_out() -> None:
    p, groups = grouped_data(19, n_groups=10, size=5)
    d = p.d.copy()
    d[3] = np.nan
    broken = Passes(d=d, r=p.r, r_ln=p.r_ln, r_blocks=p.r_blocks, y_clean=p.y_clean)
    config = BootstrapConfig(n_resamples=100, max_undefined_share=0.9)
    rep = bootstrap_passes(broken, groups=groups, config=config)
    for name in PASS_STATS:
        est = rep.estimates[name]
        assert est.point.value is None and "non-finite" in str(est.point.reason)
        assert est.leave_one_group_out.low is None and est.leave_one_group_out.high is None
        assert est.leave_one_group_out.low_group is None
        assert est.leave_one_group_out.reason == est.point.reason
        assert est.interval.low is None and est.interval.reason == est.point.reason


def test_lambda_none_when_full_slope_vanishes() -> None:
    rng = np.random.default_rng(6)
    d = rng.normal(size=300)
    small = make_passes(0.03 * d, -0.01 * d + 0.001 * rng.normal(size=300), 0 * d, rng)
    full = make_passes(d, np.zeros(300), np.zeros(300), rng)
    rep = bootstrap_dose_ratio(small, full, groups=None, config=FAST)
    est = rep.estimates["lambda"]
    assert est.point.value is None and "b(full)" in str(est.point.reason)
    assert est.interval.low is None and est.interval.n_undefined == FAST.n_resamples


def test_lambda_guard_uses_scale_of_full_slope() -> None:
    rng = np.random.default_rng(7)
    d = rng.normal(size=2000)
    small = make_passes(0.03 * d, -0.02 * d + 0.01 * rng.normal(size=2000), 0 * d, rng)
    full = make_passes(d, 0.01 * d + rng.normal(size=2000), 0 * d, rng)
    groups = np.repeat(np.arange(100), 20)
    loose = bootstrap_dose_ratio(small, full, groups=groups, config=BootstrapConfig(n_resamples=50, rel_tol=1e-6))
    strict = bootstrap_dose_ratio(small, full, groups=groups, config=BootstrapConfig(n_resamples=50, rel_tol=0.5))
    assert loose.estimates["lambda"].point.value is not None
    reason = str(strict.estimates["lambda"].point.reason)
    assert strict.estimates["lambda"].point.value is None and "b(full)" in reason and "rel_tol" in reason


def test_undefined_resamples_suppress_interval_unless_allowed() -> None:
    rng = np.random.default_rng(8)
    d = np.concatenate([np.ones(10), rng.normal(size=10)])
    p = make_passes(d, 0.5 * d + 0.1 * rng.normal(size=20), 0.1 * d, rng)
    groups = np.repeat([0, 1], 10)
    strict = bootstrap_passes(p, groups=groups, config=BootstrapConfig(n_resamples=400, seed=2))
    est = strict.estimates["b"]
    assert est.point.value == slope(p.d, p.r)
    assert est.interval.low is None and est.interval.n_undefined > 0
    assert "undefined" in str(est.interval.reason)
    loose_config = BootstrapConfig(n_resamples=400, seed=2, max_undefined_share=0.5)
    allowed = bootstrap_passes(p, groups=groups, config=loose_config).estimates["b"].interval
    assert allowed.low is not None and allowed.n_undefined == est.interval.n_undefined
    assert allowed.n_defined + allowed.n_undefined == 400


@pytest.mark.parametrize("seed", range(4))
def test_rho_and_interval_invariant_under_positive_rescaling(seed: int) -> None:
    p, groups = grouped_data(seed)
    rng = np.random.default_rng(100 + seed)
    sd, sr = rng.uniform(0.01, 100.0, size=2)
    scaled = Passes(d=sd * p.d, r=sr * p.r, r_ln=sr * p.r_ln, r_blocks=sr * p.r_blocks, y_clean=p.y_clean)
    a = bootstrap_passes(p, groups=groups, config=FAST)
    b = bootstrap_passes(scaled, groups=groups, config=FAST)
    for name in ("rho", "rho_ln", "rho_blocks"):
        ea, eb = a.estimates[name], b.estimates[name]
        assert eb.point.value == pytest.approx(ea.point.value, abs=1e-12)
        assert eb.interval.low == pytest.approx(ea.interval.low, abs=1e-12)
        assert eb.interval.high == pytest.approx(ea.interval.high, abs=1e-12)


@pytest.mark.parametrize("seed", range(4))
def test_slope_and_interval_invariant_under_shift_of_r(seed: int) -> None:
    p, groups = grouped_data(seed)
    shift = float(np.random.default_rng(200 + seed).uniform(-50.0, 50.0))
    shifted = Passes(d=p.d, r=p.r + shift, r_ln=p.r_ln + shift, r_blocks=p.r_blocks + shift, y_clean=p.y_clean)
    a = bootstrap_passes(p, groups=groups, config=FAST)
    b = bootstrap_passes(shifted, groups=groups, config=FAST)
    for name in ("b", "b_ln", "b_blocks"):
        ea, eb = a.estimates[name], b.estimates[name]
        assert eb.point.value == pytest.approx(ea.point.value, rel=1e-9, abs=1e-12)
        assert eb.interval.low == pytest.approx(ea.interval.low, rel=1e-9, abs=1e-12)
        assert eb.interval.high == pytest.approx(ea.interval.high, rel=1e-9, abs=1e-12)


def test_same_seed_is_deterministic_and_other_seed_differs() -> None:
    p, groups = grouped_data(9)
    first = bootstrap_passes(p, groups=groups, config=FAST)
    second = bootstrap_passes(p, groups=groups, config=FAST)
    assert to_jsonable(first) == to_jsonable(second)
    other = bootstrap_passes(p, groups=groups, config=BootstrapConfig(n_resamples=300, seed=12))
    assert other.estimates["rho"].interval != first.estimates["rho"].interval


def test_interval_narrows_with_level() -> None:
    p, groups = grouped_data(10)
    wide = bootstrap_passes(p, groups=groups, config=BootstrapConfig(n_resamples=300, seed=1, level=0.99))
    narrow = bootstrap_passes(p, groups=groups, config=BootstrapConfig(n_resamples=300, seed=1, level=0.5))
    assert width(narrow, "rho") < width(wide, "rho")


def test_leave_one_group_out_matches_manual_loop() -> None:
    p, groups = grouped_data(11, n_groups=12, size=10)
    rep = bootstrap_passes(p, groups=groups, config=FAST)
    manual = {g: corr(p.d[groups != g], p.r[groups != g]) for g in range(12)}
    logo = rep.estimates["rho"].leave_one_group_out
    assert logo.low == min(manual.values()) and logo.high == max(manual.values())
    assert manual[logo.low_group] == logo.low and manual[logo.high_group] == logo.high
    assert logo.n_undefined == 0


def test_leave_one_group_out_finds_dominant_group() -> None:
    rng = np.random.default_rng(12)
    groups = np.repeat(np.arange(20), 5)
    d = rng.normal(size=100)
    r = 0.1 * rng.normal(size=100)
    d[groups == 7] = 20.0 + rng.normal(size=5)
    r[groups == 7] = 20.0 + rng.normal(size=5)
    rep = bootstrap_passes(make_passes(d, r, 0 * r, rng), groups=groups, config=FAST)
    logo = rep.estimates["c_dr"].leave_one_group_out
    assert logo.low_group == 7
    assert logo.low == coupling(d[groups != 7], r[groups != 7])


def test_top_share_of_coupling() -> None:
    rng = np.random.default_rng(13)
    d = 0.1 * rng.normal(size=300)
    r = 0.5 * d + 0.01 * rng.normal(size=300)
    d[5], r[5] = 10.0, 10.0
    d[17], r[17] = -10.0, -8.0
    rep = bootstrap_passes(make_passes(d, r, 0.1 * r, rng), groups=None, config=FAST)
    top = rep.estimates["c_dr"].top_share
    assert top is not None and top.k == 3
    t = d * r
    chosen = np.argsort(-np.abs(t), kind="stable")[:3]
    assert {5, 17} <= set(chosen.tolist())
    assert top.share.value == pytest.approx(t[chosen].sum() / t.sum(), rel=1e-12)
    assert top.abs_share.value == pytest.approx(np.abs(t[chosen]).sum() / np.abs(t).sum(), rel=1e-12)
    assert top.share.value > 0.9
    centered = rep.estimates["rho"].top_share
    assert centered is not None and centered.k == 3 and centered.share.value > 0.9


def test_top_share_undefined_when_contributions_cancel() -> None:
    d = np.array([1.0, -1.0, 1.0, -1.0])
    r = np.array([1.0, 1.0, -1.0, -1.0])
    rep = bootstrap_passes(make_passes(d, r, 0.5 * r, np.random.default_rng(0)), groups=None, config=FAST)
    top = rep.estimates["c_dr"].top_share
    assert top is not None and top.k == 1
    assert top.share.value is None and "sum of contributions" in str(top.share.reason)
    assert top.abs_share.value == 0.25


def test_strict_json_round_trip_has_no_nan_tokens() -> None:
    rng = np.random.default_rng(14)
    d = rng.normal(size=200)
    p = make_passes(d, np.zeros(200), np.zeros(200), rng)
    rep = bootstrap_passes(p, groups=np.repeat(np.arange(20), 10), config=BootstrapConfig(n_resamples=50))
    payload = dict(
        report=rep,
        doses={0.03: np.float64("nan"), 1.0: np.array([1.0, np.inf, -np.inf])},
        head=(np.int64(3), np.int32(5)),
        flags=np.array([True, False]),
        keyed={(3, 5): np.float32(0.5), np.int64(2): np.bool_(True)},
    )
    text = dumps(payload)
    for token in ("NaN", "Infinity"):
        assert token not in text
    loaded = json.loads(text)
    assert loaded == to_jsonable(payload)
    assert loaded["doses"] == {"0.03": None, "1.0": [1.0, None, None]}
    assert loaded["keyed"] == {"[3, 5]": 0.5, "2": True}
    assert loaded["report"]["estimates"]["rho"]["point"]["value"] is None
    assert loaded["report"]["estimates"]["rho"]["point"]["reason"]
    assert loaded["report"]["config"]["n_resamples"] == 50


def test_json_rejects_unsupported_and_colliding_inputs() -> None:
    with pytest.raises(TypeError):
        to_jsonable({1, 2})
    with pytest.raises(ValueError):
        to_jsonable({1: "a", "1": "b"})
    with pytest.raises(ValueError):
        to_jsonable({math.nan: 1})


def test_validation_errors() -> None:
    p, groups = grouped_data(15, n_groups=5, size=4)
    with pytest.raises(ValueError):
        bootstrap_passes(p, groups=groups[:-1], config=FAST)
    with pytest.raises(ValueError):
        BootstrapConfig(level=1.0)
    with pytest.raises(ValueError):
        BootstrapConfig(n_resamples=0)
    with pytest.raises(ValueError):
        BootstrapConfig(seed=-1)
    with pytest.raises(ValueError):
        Guarded(None, None)
    with pytest.raises(ValueError):
        Guarded(1.0, "both")
    short = Passes(d=p.d[:5], r=p.r[:5], r_ln=p.r_ln[:5], r_blocks=p.r_blocks[:5], y_clean=p.y_clean[:5])
    with pytest.raises(ValueError):
        bootstrap_dose_ratio(short, p, groups=None, config=FAST)
