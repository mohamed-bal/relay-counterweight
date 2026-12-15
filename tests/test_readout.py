from __future__ import annotations

import numpy as np
import pytest

from relaycw import corr, coupling, dose_ratio, kappa, slope, summarize_doses
from relaycw.passes import Passes


def total_form(d: np.ndarray, r: np.ndarray) -> float:
    return 1 - float(np.mean((d + r) ** 2)) / float(np.mean(d * d))


@pytest.mark.parametrize("seed", range(5))
def test_kappa_identity_on_random_arrays(seed: int) -> None:
    rng = np.random.default_rng(seed)
    d = rng.normal(size=1000)
    r = rng.normal(size=1000) * rng.uniform(0.1, 3) + rng.uniform(-2, 2) * d
    assert kappa(d, r) == pytest.approx(total_form(d, r), abs=1e-12)


def test_kappa_special_cases() -> None:
    d = np.random.default_rng(1).normal(size=500)
    assert kappa(d, d) == pytest.approx(-3.0, abs=1e-12)
    assert kappa(d, -d) == pytest.approx(1.0, abs=1e-12)
    assert kappa(d, 0 * d) == 0.0
    assert kappa(0 * d, d) is None


def test_corr_coupling_and_slope() -> None:
    rng = np.random.default_rng(2)
    d = rng.normal(size=2000)
    assert corr(d, 0.3 * d) == pytest.approx(1.0, abs=1e-12)
    assert corr(d, -0.3 * d) == pytest.approx(-1.0, abs=1e-12)
    assert corr(d, 0 * d) == 0.0
    assert coupling(d, -0.5 * d) == pytest.approx(-0.5, abs=1e-12)
    assert slope(d, 2.0 * d + 7.0) == pytest.approx(2.0, abs=1e-12)


def test_dose_ratio() -> None:
    assert dose_ratio(-0.2, -0.4) == pytest.approx(0.5)
    assert dose_ratio(1.0, 0.0) is None


def test_summarize_doses_reports_lambda() -> None:
    rng = np.random.default_rng(3)
    d1 = rng.normal(size=4000)
    passes = {}
    for a in (0.03, 1.0):
        d = a * d1
        r = -0.5 * a * a * d1
        passes[a] = Passes(d=d, r=r, r_ln=0 * r, r_blocks=r, y_clean=rng.normal(size=4000))
    out = summarize_doses(passes)
    assert out["dose_ratio"]["b_blocks"] == pytest.approx(0.03, abs=1e-9)
    assert out["doses"][1.0]["rho_blocks"] == pytest.approx(-1.0, abs=1e-12)
