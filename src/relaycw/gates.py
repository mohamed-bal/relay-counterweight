from __future__ import annotations

from collections.abc import Hashable, Iterable, Sequence

import numpy as np
import torch

from relaycw.passes import HeadResult
from relaycw.probe import MeanZ, Probe
from relaycw.readout import corr, coupling_stats
from relaycw.tasks import Chunk, readout

BOOKKEEPING_TOL = 1e-5
CALIBRATION_DOSES = (0.25, 0.5, 0.75, 1.0)
CALIBRATION_TOL = 5e-5


def calibration(
    d_in: int = 8, seed: int = 12000, tol: float = CALIBRATION_TOL
) -> tuple[dict[float, dict[str, float]], bool]:
    g = np.random.default_rng(seed)
    x = g.normal(size=(30000, d_in)).astype(np.float32)
    w = g.normal(size=d_in).astype(np.float32)
    u = np.tanh(x @ g.normal(size=d_in).astype(np.float32))
    h = np.tanh(x @ w)
    v, beta = 1.3, 0.05
    out: dict[float, dict[str, float]] = {}
    for alpha in CALIBRATION_DOSES:
        ha = (1 - alpha) * h
        counter_clean = v * h
        counter_frozen = v * ha
        counter_full = v * ha + (v / beta) * np.tanh(beta * (h - ha))
        relay_clean = v * h + (v / beta) * np.tanh(beta * h)
        relay_frozen = v * ha + (v / beta) * np.tanh(beta * h)
        relay_full = v * ha + (v / beta) * np.tanh(beta * ha)
        null_clean = v * h + 0.8 * np.tanh(0.9 * u)
        null_frozen = v * ha + 0.8 * np.tanh(0.9 * u)
        null_full = null_frozen.copy()
        out[alpha] = dict(
            relay=coupling_stats(relay_frozen - relay_clean, relay_full - relay_frozen)["rho"],
            counterweight=coupling_stats(counter_frozen - counter_clean, counter_full - counter_frozen)["rho"],
            null=coupling_stats(null_frozen - null_clean, null_full - null_frozen)["rho"],
        )
    ok = all(
        abs(o["relay"] - 1) <= tol and abs(o["counterweight"] + 1) <= tol and o["null"] == 0.0 for o in out.values()
    )
    return out, ok


def stat_gate(n: int = 4000, seed: int = 0) -> tuple[bool, list[dict[str, float]]]:
    rng = np.random.default_rng(seed)
    d = rng.normal(size=n)
    rows = []
    ok = True
    for a in CALIBRATION_DOSES:
        vals = dict(counterweight=corr(d, -a * d), relay=corr(d, a * d), null=corr(d, 0 * d))
        ok &= abs(vals["counterweight"] + 1) < 1e-9 and abs(vals["relay"] - 1) < 1e-9 and vals["null"] == 0.0
        rows.append(dict(dose=a, **vals))
    return bool(ok), rows


def bookkeeping_error(results: Iterable[HeadResult]) -> float:
    return max((err for res in results for err in res.bookkeeping.values()), default=0.0)


def bookkeeping_gate(results: Sequence[HeadResult], tol: float = BOOKKEEPING_TOL) -> bool:
    return bookkeeping_error(results) <= tol


@torch.no_grad()
def null_gate(
    probe: Probe,
    task: str,
    chunks: Sequence[Chunk],
    means: dict[Hashable, MeanZ],
    wmean: torch.Tensor,
) -> tuple[float, float]:
    last, n_heads = probe.n_layers - 1, probe.n_heads
    err, scale = 0.0, 0.0
    for c in chunks[:2]:
        ids = c["ids"].to(probe.device)
        resid, rec = probe.run(ids, record=True)
        m = means[c["key"]]
        for h in sorted({0, n_heads - 1}):
            y_ln = readout(task, c, probe.ln_live(resid + probe.head_write(rec, m, (last, h))), probe.unembed, wmean)
            full, _ = probe.run(ids, replace={last: [h]}, mean_z=m)
            y_full = readout(task, c, probe.ln_live(full), probe.unembed, wmean)
            err = max(err, float((y_full - y_ln).abs().max()))
        scale = max(scale, float(readout(task, c, probe.ln_live(resid), probe.unembed, wmean).std()))
    return err, scale
