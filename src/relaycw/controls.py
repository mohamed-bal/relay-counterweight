from __future__ import annotations

from collections.abc import Hashable, Iterable, Sequence
from dataclasses import dataclass

import numpy as np
import torch

from relaycw.models import NormStats
from relaycw.passes import Passes, append_parts, collect, empty_parts
from relaycw.probe import Head, MeanZ, Probe
from relaycw.tasks import Chunk, readout

CONTROLS = ("rot_n", "gauss_n", "rot_d", "gauss_d")
BASE_INDEX = {"rot": 0, "gauss": 1}
K_DRAWS = 3
SEED = 1803


@dataclass(frozen=True)
class ControlResult:
    head: Head
    controls: dict[str, list[Passes]]
    scale: dict[str, list[float]]
    bookkeeping: dict[str, float]
    norm_error: float


def generator(seed: int, *key: int) -> torch.Generator:
    g = torch.Generator(device="cpu")
    g.manual_seed(int(np.random.SeedSequence([seed] + [int(k) for k in key]).generate_state(1)[0]))
    return g


def rotation(dh: int, g: torch.Generator) -> torch.Tensor:
    a = torch.randn(dh, dh, generator=g, dtype=torch.float64)
    q, r = torch.linalg.qr(a)
    return q * torch.sign(torch.diagonal(r)).unsqueeze(0)


def norm_match(u: torch.Tensor, target: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    n = (u @ w.T).norm(dim=-1, keepdim=True)
    scale = torch.where(n > 0, target / n.clamp_min(1e-30), torch.zeros_like(n))
    return u * scale


def control_z(
    kind: str,
    e: torch.Tensor,
    w: torch.Tensor,
    key: Sequence[int],
    seed: int = SEED,
    identity: bool = False,
) -> torch.Tensor:
    target = (e @ w.T).norm(dim=-1, keepdim=True)
    g = generator(seed, *key)
    if kind.startswith("rot"):
        q = torch.eye(e.shape[-1], dtype=torch.float64) if identity else rotation(e.shape[-1], g)
        u = e @ q.to(e.dtype).to(e.device).T
    elif kind.startswith("gauss"):
        u = torch.randn(e.shape, generator=g, dtype=torch.float64).to(e.dtype).to(e.device)
    else:
        raise ValueError(f"unknown control kind {kind!r}")
    return norm_match(u, target, w)


def base_of(kind: str) -> str:
    if kind not in CONTROLS:
        raise ValueError(f"unknown control kind {kind!r}; choose from {CONTROLS}")
    return kind.split("_")[0]


def natural_perturbation(probe: Probe, rec_z: dict[int, torch.Tensor], m: MeanZ, head: Head) -> torch.Tensor:
    layer, h = head
    s = probe.head_slice(h)
    return m[layer][..., s] - rec_z[layer][..., s]


@dataclass(frozen=True)
class FrozenReadout:
    probe: Probe
    task: str
    chunk: Chunk
    resid: torch.Tensor
    stats: NormStats
    y0: torch.Tensor
    wmean: torch.Tensor

    def energy(self, write: torch.Tensor) -> float:
        h = self.probe.ln_frozen(self.resid + write, self.stats)
        d = (readout(self.task, self.chunk, h, self.probe.unembed, self.wmean) - self.y0).double()
        return float((d * d).sum())


@torch.no_grad()
def damage_scales(
    probe: Probe,
    task: str,
    chunks: Sequence[Chunk],
    means: dict[Hashable, MeanZ],
    heads: Sequence[Head],
    wmean: torch.Tensor,
    bases: Iterable[str],
    draws: int,
    seed: int,
    identity: bool,
) -> list[dict[tuple[str, int], float]]:
    bases = tuple(bases)
    natural = [0.0 for _ in heads]
    control = [{(base, j): 0.0 for base in bases for j in range(draws)} for _ in heads]
    for ci, c in enumerate(chunks):
        resid, rec = probe.run(c["ids"].to(probe.device), record=True)
        stats = probe.stats(resid)
        y0 = readout(task, c, probe.ln_frozen(resid, stats), probe.unembed, wmean)
        m = means[c["key"]]
        frozen = FrozenReadout(probe, task, c, resid, stats, y0, wmean)
        for i, head in enumerate(heads):
            layer, h = head
            w = probe.out_weights[layer][:, probe.head_slice(h)]
            e = natural_perturbation(probe, rec.z, m, head)
            natural[i] += frozen.energy(e @ w.T)
            for base in bases:
                for j in range(draws):
                    u = control_z(base, e, w, (ci, i, BASE_INDEX[base], j), seed, identity)
                    control[i][(base, j)] += frozen.energy(u @ w.T)
    return [
        {key: float(np.sqrt(natural[i] / src)) if src > 0 else 0.0 for key, src in control[i].items()}
        for i in range(len(heads))
    ]


@torch.no_grad()
def measure_controls(
    probe: Probe,
    task: str,
    chunks: Sequence[Chunk],
    means: dict[Hashable, MeanZ],
    heads: Sequence[Head],
    wmean: torch.Tensor,
    kinds: Sequence[str] = CONTROLS,
    draws: int = K_DRAWS,
    seed: int = SEED,
    identity: bool = False,
) -> list[ControlResult]:
    kinds = tuple(kinds)
    damage_bases = sorted({base_of(k) for k in kinds if k.endswith("_d")}, key=BASE_INDEX.get)
    scales = (
        damage_scales(probe, task, chunks, means, heads, wmean, damage_bases, draws, seed, identity)
        if damage_bases
        else [{} for _ in heads]
    )
    parts = [{k: [empty_parts() for _ in range(draws)] for k in kinds} for _ in heads]
    book = [{k: 0.0 for k in kinds} for _ in heads]
    norm_error = [0.0 for _ in heads]
    unembed = probe.unembed
    for ci, c in enumerate(chunks):
        ids = c["ids"].to(probe.device)
        m = means[c["key"]]
        resid, rec = probe.run(ids, record=True)
        stats = probe.stats(resid)
        y_clean = readout(task, c, probe.ln_live(resid), unembed, wmean)
        for i, head in enumerate(heads):
            layer, h = head
            s = probe.head_slice(h)
            w = probe.out_weights[layer][:, s]
            e = natural_perturbation(probe, rec.z, m, head)
            target = (e @ w.T).norm(dim=-1)
            clamp_z, clamp_mlp = probe.downstream_clamps(rec, layer)
            for kind in kinds:
                base = base_of(kind)
                for j in range(draws):
                    factor = scales[i][(base, j)] if kind.endswith("_d") else 1.0
                    u = factor * control_z(base, e, w, (ci, i, BASE_INDEX[base], j), seed, identity)
                    write = u @ w.T
                    if kind.endswith("_n"):
                        gap = float((write.norm(dim=-1) - target).abs().max() / (1 + target.max()))
                        norm_error[i] = max(norm_error[i], gap)
                    add = torch.zeros_like(rec.z[layer])
                    add[..., s] = u
                    y_frozen = readout(task, c, probe.ln_frozen(resid + write, stats), unembed, wmean)
                    y_ln = readout(task, c, probe.ln_live(resid + write), unembed, wmean)
                    full, _ = probe.run(ids, add={layer: add})
                    y_full = readout(task, c, probe.ln_live(full), unembed, wmean)
                    if j == 0:
                        clamped, _ = probe.run(ids, add={layer: add}, clamp_z=clamp_z, clamp_mlp=clamp_mlp)
                        y_clamped = readout(task, c, probe.ln_live(clamped), unembed, wmean)
                        book[i][kind] = max(book[i][kind], float((y_clamped - y_ln).abs().max()))
                    append_parts(parts[i][kind][j], y_clean, y_frozen, y_ln, y_full)
    return [
        ControlResult(
            head=tuple(head),
            controls={k: [collect(p) for p in parts[i][k]] for k in kinds},
            scale={k: [scales[i][(base_of(k), j)] if k.endswith("_d") else 1.0 for j in range(draws)] for k in kinds},
            bookkeeping=book[i],
            norm_error=norm_error[i],
        )
        for i, head in enumerate(heads)
    ]
