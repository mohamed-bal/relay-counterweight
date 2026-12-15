from __future__ import annotations

from collections.abc import Hashable, Iterable, Sequence
from dataclasses import dataclass

import numpy as np
import torch

from relaycw.probe import Head, MeanZ, Probe
from relaycw.tasks import Chunk, readout

DOSES = (0.0, 0.03, 0.1, 0.3, 1.0)
K_HEADS = 8
PARTS = ("d", "r", "r_ln", "r_blocks", "y_clean")


@dataclass(frozen=True)
class Passes:
    d: np.ndarray
    r: np.ndarray
    r_ln: np.ndarray
    r_blocks: np.ndarray
    y_clean: np.ndarray


@dataclass(frozen=True)
class HeadResult:
    head: Head
    passes: dict[float, Passes]
    bookkeeping: dict[float, float]
    zero_noise: float
    linearity: float


def to_numpy(t: torch.Tensor) -> np.ndarray:
    return t.double().cpu().numpy()


def collect(parts: dict[str, list[np.ndarray]]) -> Passes:
    return Passes(**{k: np.concatenate(v) for k, v in parts.items()})


def append_parts(
    parts: dict[str, list[np.ndarray]],
    y_clean: torch.Tensor,
    y_frozen: torch.Tensor,
    y_ln: torch.Tensor,
    y_full: torch.Tensor,
) -> None:
    parts["d"].append(to_numpy(y_frozen - y_clean))
    parts["r"].append(to_numpy(y_full - y_frozen))
    parts["r_ln"].append(to_numpy(y_ln - y_frozen))
    parts["r_blocks"].append(to_numpy(y_full - y_ln))
    parts["y_clean"].append(to_numpy(y_clean))


def empty_parts() -> dict[str, list[np.ndarray]]:
    return {k: [] for k in PARTS}


@torch.no_grad()
def mean_z(probe: Probe, chunks: Iterable[Chunk]) -> dict[Hashable, dict[int, torch.Tensor]]:
    acc: dict[Hashable, tuple[dict[int, torch.Tensor] | None, int]] = {}
    for c in chunks:
        _, rec = probe.run(c["ids"].to(probe.device), record=True)
        total, n = acc.get(c["key"], (None, 0))
        part = {layer: z.sum(0) for layer, z in rec.z.items()}
        merged = part if total is None else {layer: total[layer] + part[layer] for layer in part}
        acc[c["key"]] = (merged, n + c["ids"].shape[0])
    return {key: {layer: v / n for layer, v in total.items()} for key, (total, n) in acc.items()}


@torch.no_grad()
def select_heads(
    probe: Probe,
    task: str,
    chunks: Iterable[Chunk],
    means: dict[Hashable, MeanZ],
    wmean: torch.Tensor,
    k: int = K_HEADS,
) -> tuple[list[Head], np.ndarray]:
    n_layers, n_heads = probe.n_layers, probe.n_heads
    e2 = np.zeros((n_layers, n_heads))
    n = 0
    for c in chunks:
        resid, rec = probe.run(c["ids"].to(probe.device), record=True)
        stats = probe.stats(resid)
        y0 = readout(task, c, probe.ln_frozen(resid, stats), probe.unembed, wmean)
        m = means[c["key"]]
        for layer in range(n_layers - 1):
            for h in range(n_heads):
                shifted = resid + probe.head_write(rec, m, (layer, h))
                yf = readout(task, c, probe.ln_frozen(shifted, stats), probe.unembed, wmean)
                d = to_numpy(yf - y0)
                e2[layer, h] += float((d * d).sum())
        n += y0.shape[0]
    e2 /= n
    ranked = sorted(((e2[layer, h], layer, h) for layer in range(n_layers - 1) for h in range(n_heads)), reverse=True)
    return [(layer, h) for _, layer, h in ranked[:k]], e2


@torch.no_grad()
def measure(
    probe: Probe,
    task: str,
    chunks: Iterable[Chunk],
    means: dict[Hashable, MeanZ],
    heads: Sequence[Head],
    wmean: torch.Tensor,
    doses: Iterable[float] = (1.0,),
) -> list[HeadResult]:
    doses = tuple(sorted({float(a) for a in doses}, reverse=True))
    if not doses or doses[-1] < 0:
        raise ValueError(f"doses must be a non-empty set of values >= 0, got {doses}")
    parts = [{a: empty_parts() for a in doses} for _ in heads]
    book = [{a: 0.0 for a in doses if a > 0} for _ in heads]
    zero = [0.0 for _ in heads]
    linearity = [0.0 for _ in heads]
    unembed = probe.unembed
    for c in chunks:
        ids = c["ids"].to(probe.device)
        m = means[c["key"]]
        resid, rec = probe.run(ids, record=True)
        stats = probe.stats(resid)
        y_clean = readout(task, c, probe.ln_live(resid), unembed, wmean)
        for i, head in enumerate(heads):
            layer, h = head
            write = probe.head_write(rec, m, head)
            clamp_z, clamp_mlp = probe.downstream_clamps(rec, layer)
            d1 = None
            for a in doses:
                shifted = resid + a * write
                y_frozen = readout(task, c, probe.ln_frozen(shifted, stats), unembed, wmean)
                y_ln = readout(task, c, probe.ln_live(shifted), unembed, wmean)
                full, _ = probe.run(ids, replace={layer: [h]}, mean_z=m, alpha=a)
                y_full = readout(task, c, probe.ln_live(full), unembed, wmean)
                if a == 1.0:
                    d1 = y_frozen - y_clean
                elif a > 0 and d1 is not None:
                    linearity[i] = max(linearity[i], float(((y_frozen - y_clean) / a - d1).abs().max()))
                if a == 0.0:
                    zero[i] = max(zero[i], float((y_full - y_clean).abs().max()))
                else:
                    clamped, _ = probe.run(
                        ids, replace={layer: [h]}, mean_z=m, alpha=a, clamp_z=clamp_z, clamp_mlp=clamp_mlp
                    )
                    y_clamped = readout(task, c, probe.ln_live(clamped), unembed, wmean)
                    book[i][a] = max(book[i][a], float((y_clamped - y_ln).abs().max()))
                append_parts(parts[i][a], y_clean, y_frozen, y_ln, y_full)
    return [
        HeadResult(
            head=tuple(head),
            passes={a: collect(parts[i][a]) for a in doses},
            bookkeeping=book[i],
            zero_noise=zero[i],
            linearity=linearity[i],
        )
        for i, head in enumerate(heads)
    ]
