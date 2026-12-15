from __future__ import annotations

import pytest

from relaycw import BOOKKEEPING_TOL, bookkeeping_error, bookkeeping_gate, calibration, stat_gate
from relaycw.gates import CALIBRATION_DOSES


def test_calibration_returns_plus_one_minus_one_and_zero() -> None:
    values, ok = calibration()
    assert ok
    assert sorted(values) == sorted(CALIBRATION_DOSES)
    for alpha in (0.25, 0.5, 0.75, 1.0):
        v = values[alpha]
        assert f"{v['relay']:.4f}" == "1.0000"
        assert f"{v['counterweight']:.4f}" == "-1.0000"
        assert v["null"] == 0.0


def test_stat_gate_passes() -> None:
    ok, rows = stat_gate()
    assert ok
    assert [r["dose"] for r in rows] == list(CALIBRATION_DOSES)


def test_bookkeeping_below_tolerance_for_mean_doses(library_run: dict) -> None:
    err = bookkeeping_error(library_run["doses"])
    assert err < BOOKKEEPING_TOL
    assert bookkeeping_gate(library_run["doses"])


def test_bookkeeping_below_tolerance_for_controls(library_run: dict) -> None:
    err = max(e for res in library_run["controls"] for e in res.bookkeeping.values())
    assert err < BOOKKEEPING_TOL


def test_zero_dose_changes_nothing(library_run: dict) -> None:
    for res in library_run["doses"]:
        assert res.zero_noise == 0.0


def test_norm_matched_controls_match_the_natural_write(library_run: dict) -> None:
    assert max(res.norm_error for res in library_run["controls"]) < 1e-4


def test_null_gate_on_parallel_models(library_run: dict) -> None:
    if not library_run["parallel"]:
        pytest.skip("the null gate is exact only for parallel residual blocks")
    err, scale = library_run["null"]
    assert err <= 1e-3 * (1 + scale)
