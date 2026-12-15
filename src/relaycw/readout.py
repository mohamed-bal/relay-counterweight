from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np

from relaycw.passes import Passes

SLOPE_KEYS = ("b", "b_ln", "b_blocks")


def corr(a: np.ndarray, b: np.ndarray) -> float:
    if np.std(b) <= 1e-7 * max(np.std(a), 1e-12) or np.std(a) == 0:
        return 0.0
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / math.sqrt(float((a * a).sum()) * float((b * b).sum())))


def coupling(d: np.ndarray, v: np.ndarray) -> float:
    ed2 = float(np.mean(d * d))
    return float(np.mean(d * v)) / ed2 if ed2 > 0 else 0.0


def slope(d: np.ndarray, v: np.ndarray) -> float:
    vd = float(np.var(d))
    return float(np.mean((d - d.mean()) * (v - v.mean()))) / vd if vd > 0 else 0.0


def kappa(d: np.ndarray, r: np.ndarray) -> float | None:
    ed2 = float(np.mean(d * d))
    return -(2 * float(np.mean(d * r)) + float(np.mean(r * r))) / ed2 if ed2 > 0 else None


def dose_ratio(b_small: float, b_full: float) -> float | None:
    return b_small / b_full if b_full != 0 else None


def coupling_stats(d: np.ndarray, r: np.ndarray) -> dict[str, float | None]:
    ed2 = float(np.mean(d * d))
    edr = float(np.mean(d * r))
    er2 = float(np.mean(r * r))
    c_rr = er2 / ed2 if ed2 > 0 else 0.0
    if c_rr < 1e-6 or np.std(r) == 0 or np.std(d) == 0:
        rho = 0.0
    else:
        rho = float(np.corrcoef(d, r)[0, 1])
    return dict(
        rho=rho,
        c_dr=edr / ed2 if ed2 > 0 else 0.0,
        c_rr=c_rr,
        kappa=-(2 * edr + er2) / ed2 if ed2 > 0 else None,
        ed2=ed2,
    )


def summarize(p: Passes) -> dict[str, float | int | None]:
    d, r = p.d, p.r
    ed2 = float(np.mean(d * d))
    vy = float(np.var(p.y_clean))
    return dict(
        rho=corr(d, r),
        rho_ln=corr(d, p.r_ln),
        rho_blocks=corr(d, p.r_blocks),
        c_dr=coupling(d, r),
        c_dr_ln=coupling(d, p.r_ln),
        c_dr_blocks=coupling(d, p.r_blocks),
        b=slope(d, r),
        b_ln=slope(d, p.r_ln),
        b_blocks=slope(d, p.r_blocks),
        kappa=kappa(d, r),
        damage_frozen=ed2 / vy if vy > 0 else 0.0,
        n=int(d.shape[0]),
    )


def summarize_doses(
    passes: Mapping[float, Passes], small: float = 0.03, full: float = 1.0
) -> dict[str, dict[float, dict[str, float | int | None]] | dict[str, float | None] | None]:
    rows = {a: summarize(p) for a, p in passes.items()}
    ratio = None
    if small in rows and full in rows:
        ratio = {k: dose_ratio(rows[small][k], rows[full][k]) for k in SLOPE_KEYS}
    return dict(doses=rows, dose_ratio=ratio)


def specificity(
    head: Mapping[str, float | int | None],
    controls: Mapping[str, Sequence[Mapping[str, float | int | None]]],
    key: str = "rho_blocks",
) -> dict[str, float]:
    return {kind: head[key] - float(np.mean([draw[key] for draw in draws])) for kind, draws in controls.items()}
