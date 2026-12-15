from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np
import torch
from torch import nn

from relaycw.gates import BOOKKEEPING_TOL
from relaycw.models import Adapter, LayerNormFreeze, NormStats
from relaycw.passes import to_numpy
from relaycw.probe import Head, MeanZ, Probe, Record
from relaycw.tasks import Chunk, readout

ATTN = "attn"
MLP = "mlp"
LEVELS = ("layer", "head")

HeadHook = Callable[[nn.Module, tuple[Any, ...]], tuple[Any, ...]]
SliceClamps = dict[int, dict[int, torch.Tensor]]


class AttributionError(RuntimeError):
    pass


class Component(NamedTuple):
    kind: str
    layer: int
    head: int | None = None


@dataclass(frozen=True)
class Attribution:
    components: tuple[Component, ...]
    r_blocks: np.ndarray
    telescoping: np.ndarray
    single_release: np.ndarray
    single_clamp: np.ndarray
    release_interaction: np.ndarray
    clamp_interaction: np.ndarray
    clamped_offset: np.ndarray
    clamped_gap: float
    final_gap: float


@dataclass(frozen=True)
class HeadAttribution:
    head: Head
    level: str
    doses: dict[float, Attribution]


@dataclass(frozen=True)
class LnSplit:
    r_ln: np.ndarray
    r_ln_mu: np.ndarray
    r_ln_sigma: np.ndarray


@dataclass(frozen=True)
class HeadLnSplit:
    head: Head
    doses: dict[float, LnSplit]


@dataclass(frozen=True)
class Clamps:
    z: dict[int, torch.Tensor]
    mlp: dict[int, torch.Tensor]
    slices: SliceClamps


@dataclass(frozen=True)
class ChunkParts:
    r_blocks: np.ndarray
    telescoping: np.ndarray
    single_release: np.ndarray
    single_clamp: np.ndarray
    clamped_offset: np.ndarray
    final_gap: float


class AttributionProbe(Probe):
    def __init__(self, model: nn.Module | Adapter) -> None:
        self.slice_clamps: SliceClamps = {}
        super().__init__(model)

    def _head_hook(self, layer: int) -> HeadHook:
        inner = super()._head_hook(layer)

        def hook(module: nn.Module, args: tuple[Any, ...]) -> tuple[Any, ...]:
            out = inner(module, args)
            clamps = self.slice_clamps.get(layer)
            if not clamps:
                return out
            z = out[0].clone()
            for head, value in clamps.items():
                z[..., self.head_slice(head)] = value
            return (z,) + tuple(out[1:])

        return hook

    def run_sliced(
        self, ids: torch.Tensor, slice_clamps: SliceClamps, **kwargs: Any
    ) -> tuple[torch.Tensor, Record | None]:
        for name in ("replace", "add"):
            shared = sorted(set(slice_clamps) & set(kwargs.get(name) or {}))
            if shared:
                raise ValueError(
                    f"slice clamps and {name} target the same layers {shared}; the slice clamp would overwrite "
                    f"the {name} result, so clamp only layers that {name} does not touch"
                )
        self.slice_clamps = slice_clamps
        try:
            return self.run(ids, **kwargs)
        finally:
            self.slice_clamps = {}


@dataclass(frozen=True)
class PassContext:
    probe: AttributionProbe
    task: str
    chunk: Chunk
    ids: torch.Tensor
    rec: Record
    head: Head
    mean: MeanZ
    alpha: float
    wmean: torch.Tensor

    def readout(self, resid: torch.Tensor) -> np.ndarray:
        return to_numpy(readout(self.task, self.chunk, self.probe.ln_live(resid), self.probe.unembed, self.wmean))

    def y(self, clamped: Iterable[Component]) -> np.ndarray:
        clamps = build_clamps(self.probe, self.rec, clamped)
        layer, h = self.head
        resid, _ = self.probe.run_sliced(
            self.ids,
            clamps.slices,
            replace={layer: [h]},
            mean_z=self.mean,
            alpha=self.alpha,
            clamp_z=clamps.z or None,
            clamp_mlp=clamps.mlp or None,
        )
        return self.readout(resid)

    def y_full(self) -> np.ndarray:
        layer, h = self.head
        resid, _ = self.probe.run(self.ids, replace={layer: [h]}, mean_z=self.mean, alpha=self.alpha)
        return self.readout(resid)


def check_level(level: str) -> None:
    if level not in LEVELS:
        raise ValueError(f"level must be one of {LEVELS}, got {level!r}")


def check_doses(doses: Iterable[float]) -> tuple[float, ...]:
    out = tuple(sorted({float(a) for a in doses}, reverse=True))
    if not out or out[-1] < 0:
        raise ValueError(f"doses must be a non-empty set of values >= 0, got {out}")
    return out


def attention_components(probe: Probe, layer: int, level: str) -> list[Component]:
    if level == "layer":
        return [Component(ATTN, layer)]
    return [Component(ATTN, layer, h) for h in range(probe.n_heads)]


def downstream_components(probe: Probe, layer: int, level: str = "layer") -> tuple[Component, ...]:
    check_level(level)
    out = [] if probe.parallel else [Component(MLP, layer)]
    for later in range(layer + 1, probe.n_layers):
        out.extend(attention_components(probe, later, level))
        out.append(Component(MLP, later))
    return tuple(out)


def build_clamps(probe: Probe, rec: Record, clamped: Iterable[Component]) -> Clamps:
    z: dict[int, torch.Tensor] = {}
    mlp: dict[int, torch.Tensor] = {}
    heads: dict[int, set[int]] = {}
    for comp in clamped:
        if comp.kind == MLP:
            mlp[comp.layer] = rec.mlp[comp.layer]
        elif comp.head is None:
            z[comp.layer] = rec.z[comp.layer]
        else:
            heads.setdefault(comp.layer, set()).add(comp.head)
    slices: SliceClamps = {}
    for layer, hs in heads.items():
        if len(hs) == probe.n_heads:
            z[layer] = rec.z[layer]
        else:
            slices[layer] = {h: rec.z[layer][..., probe.head_slice(h)] for h in sorted(hs)}
    return Clamps(z, mlp, slices)


def stacked(rows: list[np.ndarray], n: int) -> np.ndarray:
    return np.stack(rows) if rows else np.zeros((0, n))


def telescoping_parts(passes: list[np.ndarray], y_ln: np.ndarray) -> np.ndarray:
    bases = [y_ln, *passes[1:-1]][: len(passes) - 1]
    return stacked([after - before for after, before in zip(passes[1:], bases, strict=True)], y_ln.shape[0])


def single_releases(ctx: PassContext, comps: tuple[Component, ...], passes: list[np.ndarray]) -> list[np.ndarray]:
    if not comps:
        return []
    later = [ctx.y(c for c in comps if c != u) for u in comps[1:]]
    return [y - passes[0] for y in [passes[1], *later]]


def single_clamps(
    ctx: PassContext, comps: tuple[Component, ...], passes: list[np.ndarray], y_full: np.ndarray
) -> list[np.ndarray]:
    if not comps:
        return []
    earlier = [ctx.y([u]) for u in comps[:-1]]
    return [y_full - y for y in [*earlier, passes[len(comps) - 1]]]


def check_clamped_gap(ctx: PassContext, offset: np.ndarray) -> None:
    gap = float(np.abs(offset).max(initial=0.0))
    if gap > BOOKKEEPING_TOL:
        raise AttributionError(
            f"head {ctx.head} at alpha {ctx.alpha}: the pass with every downstream write clamped differs from y_ln "
            f"by {gap:.3e} > {BOOKKEEPING_TOL:.0e}; the downstream clamp set is incomplete or the forward pass is "
            "not deterministic, so no attribution is returned"
        )


def chunk_parts(ctx: PassContext, comps: tuple[Component, ...], y_ln: np.ndarray) -> ChunkParts:
    n = y_ln.shape[0]
    y_full = ctx.y_full()
    passes = [ctx.y(comps[k:]) for k in range(len(comps) + 1)]
    offset = passes[0] - y_ln
    check_clamped_gap(ctx, offset)
    return ChunkParts(
        r_blocks=y_full - y_ln,
        telescoping=telescoping_parts(passes, y_ln),
        single_release=stacked(single_releases(ctx, comps, passes), n),
        single_clamp=stacked(single_clamps(ctx, comps, passes, y_full), n),
        clamped_offset=offset,
        final_gap=float(np.abs(passes[-1] - y_full).max(initial=0.0)),
    )


def join_parts(comps: tuple[Component, ...], parts: list[ChunkParts]) -> Attribution:
    r = np.concatenate([p.r_blocks for p in parts])
    release = np.concatenate([p.single_release for p in parts], axis=1)
    clamp = np.concatenate([p.single_clamp for p in parts], axis=1)
    offset = np.concatenate([p.clamped_offset for p in parts])
    return Attribution(
        components=comps,
        r_blocks=r,
        telescoping=np.concatenate([p.telescoping for p in parts], axis=1),
        single_release=release,
        single_clamp=clamp,
        release_interaction=r - release.sum(0),
        clamp_interaction=r - clamp.sum(0),
        clamped_offset=offset,
        clamped_gap=float(np.abs(offset).max(initial=0.0)),
        final_gap=max(p.final_gap for p in parts),
    )


@torch.no_grad()
def attribute(
    probe: AttributionProbe,
    task: str,
    chunks: Iterable[Chunk],
    means: dict[Hashable, MeanZ],
    heads: Sequence[Head],
    wmean: torch.Tensor,
    doses: Iterable[float] = (1.0,),
    level: str = "layer",
) -> list[HeadAttribution]:
    check_level(level)
    doses = check_doses(doses)
    comps = [downstream_components(probe, head[0], level) for head in heads]
    acc: list[dict[float, list[ChunkParts]]] = [{a: [] for a in doses} for _ in heads]
    for c in chunks:
        ids = c["ids"].to(probe.device)
        m = means[c["key"]]
        resid, rec = probe.run(ids, record=True)
        for i, head in enumerate(heads):
            write = probe.head_write(rec, m, head)
            for a in doses:
                ctx = PassContext(probe, task, c, ids, rec, tuple(head), m, a, wmean)
                acc[i][a].append(chunk_parts(ctx, comps[i], ctx.readout(resid + a * write)))
    if not all(acc[i][a] for i in range(len(heads)) for a in doses):
        raise ValueError("attribute needs at least one chunk")
    return [
        HeadAttribution(head=tuple(head), level=level, doses={a: join_parts(comps[i], acc[i][a]) for a in doses})
        for i, head in enumerate(heads)
    ]


def layer_totals(components: Sequence[Component], values: np.ndarray) -> tuple[tuple[Component, ...], np.ndarray]:
    keys = tuple(dict.fromkeys(Component(c.kind, c.layer) for c in components))
    out = np.zeros((len(keys),) + values.shape[1:])
    for comp, row in zip(components, values, strict=True):
        out[keys.index(Component(comp.kind, comp.layer))] += row
    return keys, out


def ln_split_reason(probe: Probe) -> str | None:
    freeze = probe.adapter.norm_freeze
    if isinstance(freeze, LayerNormFreeze):
        return None
    return (
        f"the final norm {type(probe.final_norm).__name__} (frozen by {type(freeze).__name__}) has no mean "
        "statistic, so r_LN has no mean/sigma split"
    )


def ln_sigma(probe: Probe, x: torch.Tensor, stats: NormStats) -> torch.Tensor:
    _, sd = stats
    return probe.ln_frozen(x, (x.mean(-1, keepdim=True), sd))


def split_chunk(
    probe: Probe, task: str, c: Chunk, shifted: torch.Tensor, stats: NormStats, wmean: torch.Tensor
) -> LnSplit:
    def y(h: torch.Tensor) -> np.ndarray:
        return to_numpy(readout(task, c, h, probe.unembed, wmean))

    y_frozen = y(probe.ln_frozen(shifted, stats))
    y_sigma = y(ln_sigma(probe, shifted, stats))
    y_ln = y(probe.ln_live(shifted))
    return LnSplit(r_ln=y_ln - y_frozen, r_ln_mu=y_sigma - y_frozen, r_ln_sigma=y_ln - y_sigma)


def join_splits(parts: list[LnSplit]) -> LnSplit:
    return LnSplit(
        r_ln=np.concatenate([p.r_ln for p in parts]),
        r_ln_mu=np.concatenate([p.r_ln_mu for p in parts]),
        r_ln_sigma=np.concatenate([p.r_ln_sigma for p in parts]),
    )


@torch.no_grad()
def ln_split(
    probe: Probe,
    task: str,
    chunks: Iterable[Chunk],
    means: dict[Hashable, MeanZ],
    heads: Sequence[Head],
    wmean: torch.Tensor,
    doses: Iterable[float] = (1.0,),
) -> tuple[list[HeadLnSplit] | None, str | None]:
    doses = check_doses(doses)
    reason = ln_split_reason(probe)
    if reason is not None:
        return None, reason
    acc: list[dict[float, list[LnSplit]]] = [{a: [] for a in doses} for _ in heads]
    for c in chunks:
        m = means[c["key"]]
        resid, rec = probe.run(c["ids"].to(probe.device), record=True)
        stats = probe.stats(resid)
        for i, head in enumerate(heads):
            write = probe.head_write(rec, m, head)
            for a in doses:
                acc[i][a].append(split_chunk(probe, task, c, resid + a * write, stats, wmean))
    if not all(acc[i][a] for i in range(len(heads)) for a in doses):
        raise ValueError("ln_split needs at least one chunk")
    return [
        HeadLnSplit(head=tuple(head), doses={a: join_splits(acc[i][a]) for a in doses}) for i, head in enumerate(heads)
    ], None
