from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Collection, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from torch import nn

from relaycw.models import Adapter
from relaycw.passes import Passes, append_parts, collect, empty_parts
from relaycw.probe import MeanZ, Probe, Record
from relaycw.tasks import Chunk, readout

Z = "z"
MLP = "mlp"
HIDDEN = "hidden"
RESID = "resid"
STREAM_KINDS = (Z, MLP, HIDDEN, RESID)
EDIT_KINDS = (MLP, HIDDEN, RESID)

Stream = tuple[str, int]
StreamMeans = Mapping[Stream, torch.Tensor]
SiteMeans = dict[Hashable, dict[Stream, torch.Tensor]]
Clamps = tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]
EditFn = Callable[[torch.Tensor], torch.Tensor]
Edit = tuple[Stream, EditFn]


@dataclass
class SiteState:
    capture: dict[Stream, torch.Tensor] | None = None
    wanted: frozenset[Stream] = frozenset()
    edit: Edit | None = None


def neutral_site_state() -> SiteState:
    return SiteState()


class SiteProbe(Probe):
    def __init__(self, model: nn.Module | Adapter) -> None:
        super().__init__(model)
        self.site_state = neutral_site_state()
        a = self.adapter
        for layer in range(self.n_layers):
            self._handles.append(a.mlp_hidden(layer).register_forward_pre_hook(self._hidden_hook(layer)))
            self._handles.append(a.mlp(layer).register_forward_hook(self._mlp_out_hook(layer)))
            self._handles.append(a.layer_module(layer).register_forward_hook(self._resid_hook(layer)))

    def check_stream(self, stream: Stream, kinds: tuple[str, ...]) -> None:
        kind, layer = stream
        if kind not in kinds:
            raise ValueError(f"stream kind {kind!r} not allowed here; expected one of {kinds}")
        if isinstance(layer, bool) or not isinstance(layer, (int, np.integer)) or not 0 <= layer < self.n_layers:
            raise ValueError(f"stream layer {layer!r} out of range for a model with {self.n_layers} layers")

    def d_mlp(self, layer: int) -> int:
        return int(self.adapter.mlp_out_weight(layer).shape[1])

    def _visit(self, stream: Stream, x: torch.Tensor) -> torch.Tensor | None:
        st = self.site_state
        if st.capture is not None and stream in st.wanted:
            st.capture[stream] = x.detach()
        if st.edit is not None and st.edit[0] == stream:
            return st.edit[1](x)
        return None

    def _hidden_hook(self, layer: int) -> Callable[[nn.Module, tuple[Any, ...]], tuple[Any, ...] | None]:
        def hook(module: nn.Module, args: tuple[Any, ...]) -> tuple[Any, ...] | None:
            new = self._visit((HIDDEN, layer), args[0])
            return None if new is None else (new,) + tuple(args[1:])

        return hook

    def _mlp_out_hook(self, layer: int) -> Callable[[nn.Module, tuple[Any, ...], torch.Tensor], torch.Tensor | None]:
        def hook(module: nn.Module, args: tuple[Any, ...], out: torch.Tensor) -> torch.Tensor | None:
            return self._visit((MLP, layer), out)

        return hook

    def _resid_hook(self, layer: int) -> Callable[[nn.Module, tuple[Any, ...], Any], Any]:
        def hook(module: nn.Module, args: tuple[Any, ...], out: Any) -> Any:
            if isinstance(out, tuple):
                new = self._visit((RESID, layer), out[0])
                return None if new is None else (new,) + tuple(out[1:])
            return self._visit((RESID, layer), out)

        return hook

    def run_sites(
        self,
        ids: torch.Tensor,
        *,
        capture: Collection[Stream] = (),
        edit: Edit | None = None,
        record: bool = False,
        replace: Mapping[int, Sequence[int]] | None = None,
        mean_z: MeanZ | None = None,
        alpha: float = 1.0,
        clamp_z: Mapping[int, torch.Tensor] | None = None,
        clamp_mlp: Mapping[int, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, Record | None, dict[Stream, torch.Tensor]]:
        for stream in capture:
            self.check_stream(stream, STREAM_KINDS)
        if edit is not None:
            self.check_stream(edit[0], EDIT_KINDS)
        own = frozenset(s for s in capture if s[0] in (HIDDEN, RESID))
        record = record or any(s[0] in (Z, MLP) for s in capture)
        self.site_state = SiteState(capture={}, wanted=own, edit=edit)
        try:
            resid, rec = self.run(
                ids,
                record=record,
                replace=replace,
                mean_z=mean_z,
                alpha=alpha,
                clamp_z=clamp_z,
                clamp_mlp=clamp_mlp,
            )
            captured = dict(self.site_state.capture or {})
        finally:
            self.site_state = neutral_site_state()
        for kind, layer in capture:
            if kind == Z:
                captured[(kind, layer)] = rec.z[layer]
            elif kind == MLP:
                captured[(kind, layer)] = rec.mlp[layer]
        return resid, rec, captured


def check_layer(probe: Probe, layer: int) -> None:
    if not 0 <= layer < probe.n_layers:
        raise ValueError(f"layer {layer} out of range for a model with {probe.n_layers} layers")


class Site(ABC):
    layer: int

    @property
    @abstractmethod
    def stream(self) -> Stream: ...

    @abstractmethod
    def check(self, probe: SiteProbe) -> None: ...

    @abstractmethod
    def quantity(self, probe: SiteProbe, x: torch.Tensor) -> torch.Tensor: ...

    @abstractmethod
    def write(self, probe: SiteProbe, x: torch.Tensor, xbar: torch.Tensor) -> torch.Tensor: ...

    @abstractmethod
    def perturbed(
        self,
        probe: SiteProbe,
        ids: torch.Tensor,
        xbar: torch.Tensor,
        alpha: float,
        clamps: Clamps | None = None,
    ) -> torch.Tensor: ...

    def clamp_from(self, parallel: bool) -> tuple[int, int]:
        return self.layer + 1, self.layer + 1

    def mean(self, probe: SiteProbe, stream_means: StreamMeans) -> torch.Tensor:
        return self.quantity(probe, stream_means[self.stream])


def unpack(clamps: Clamps | None) -> tuple[dict[int, torch.Tensor] | None, dict[int, torch.Tensor] | None]:
    return (None, None) if clamps is None else clamps


class HeadOutputSite(Site):
    @property
    def stream(self) -> Stream:
        return (Z, self.layer)

    @abstractmethod
    def heads(self, probe: SiteProbe) -> list[int]: ...

    def clamp_from(self, parallel: bool) -> tuple[int, int]:
        return self.layer + 1, self.layer + (1 if parallel else 0)

    def perturbed(
        self,
        probe: SiteProbe,
        ids: torch.Tensor,
        xbar: torch.Tensor,
        alpha: float,
        clamps: Clamps | None = None,
    ) -> torch.Tensor:
        clamp_z, clamp_mlp = unpack(clamps)
        resid, _, _ = probe.run_sites(
            ids,
            replace={self.layer: self.heads(probe)},
            mean_z={self.layer: xbar},
            alpha=alpha,
            clamp_z=clamp_z,
            clamp_mlp=clamp_mlp,
        )
        return resid


class EditSite(Site):
    @abstractmethod
    def edit(self, probe: SiteProbe, xbar: torch.Tensor, alpha: float) -> EditFn: ...

    def perturbed(
        self,
        probe: SiteProbe,
        ids: torch.Tensor,
        xbar: torch.Tensor,
        alpha: float,
        clamps: Clamps | None = None,
    ) -> torch.Tensor:
        clamp_z, clamp_mlp = unpack(clamps)
        resid, _, _ = probe.run_sites(
            ids,
            edit=(self.stream, self.edit(probe, xbar, alpha)),
            clamp_z=clamp_z,
            clamp_mlp=clamp_mlp,
        )
        return resid


@dataclass(frozen=True)
class HeadSite(HeadOutputSite):
    layer: int
    head: int

    def check(self, probe: SiteProbe) -> None:
        check_layer(probe, self.layer)
        if not 0 <= self.head < probe.n_heads:
            raise ValueError(f"head {self.head} out of range for {probe.n_heads} heads")

    def heads(self, probe: SiteProbe) -> list[int]:
        return [self.head]

    def quantity(self, probe: SiteProbe, x: torch.Tensor) -> torch.Tensor:
        return x[..., probe.head_slice(self.head)]

    def write(self, probe: SiteProbe, x: torch.Tensor, xbar: torch.Tensor) -> torch.Tensor:
        s = probe.head_slice(self.head)
        return (xbar[..., s] - x[..., s]) @ probe.out_weights[self.layer][:, s].T


@dataclass(frozen=True)
class AttentionSite(HeadOutputSite):
    layer: int

    def check(self, probe: SiteProbe) -> None:
        check_layer(probe, self.layer)

    def heads(self, probe: SiteProbe) -> list[int]:
        return list(range(probe.n_heads))

    def quantity(self, probe: SiteProbe, x: torch.Tensor) -> torch.Tensor:
        return x

    def write(self, probe: SiteProbe, x: torch.Tensor, xbar: torch.Tensor) -> torch.Tensor:
        return (xbar - x) @ probe.out_weights[self.layer].T


@dataclass(frozen=True)
class MLPSite(EditSite):
    layer: int

    @property
    def stream(self) -> Stream:
        return (MLP, self.layer)

    def check(self, probe: SiteProbe) -> None:
        check_layer(probe, self.layer)

    def quantity(self, probe: SiteProbe, x: torch.Tensor) -> torch.Tensor:
        return x

    def write(self, probe: SiteProbe, x: torch.Tensor, xbar: torch.Tensor) -> torch.Tensor:
        return xbar - x

    def edit(self, probe: SiteProbe, xbar: torch.Tensor, alpha: float) -> EditFn:
        def fn(x: torch.Tensor) -> torch.Tensor:
            return x + alpha * (xbar - x)

        return fn


@dataclass(frozen=True)
class NeuronSite(EditSite):
    layer: int
    neuron: int

    @property
    def stream(self) -> Stream:
        return (HIDDEN, self.layer)

    def check(self, probe: SiteProbe) -> None:
        check_layer(probe, self.layer)
        if not 0 <= self.neuron < probe.d_mlp(self.layer):
            raise ValueError(f"neuron {self.neuron} out of range for {probe.d_mlp(self.layer)} MLP neurons")

    def quantity(self, probe: SiteProbe, x: torch.Tensor) -> torch.Tensor:
        return x[..., self.neuron]

    def write(self, probe: SiteProbe, x: torch.Tensor, xbar: torch.Tensor) -> torch.Tensor:
        n = self.neuron
        return (xbar[..., n] - x[..., n]).unsqueeze(-1) * probe.adapter.mlp_out_weight(self.layer)[:, n]

    def edit(self, probe: SiteProbe, xbar: torch.Tensor, alpha: float) -> EditFn:
        n = self.neuron

        def fn(x: torch.Tensor) -> torch.Tensor:
            out = x.clone()
            out[..., n] = x[..., n] + alpha * (xbar[..., n] - x[..., n])
            return out

        return fn


def unit(direction: torch.Tensor | np.ndarray | Sequence[float]) -> torch.Tensor:
    u = torch.as_tensor(direction).detach().to(torch.float64).reshape(-1)
    norm = float(u.norm())
    if not np.isfinite(norm) or norm == 0.0:
        raise ValueError("a direction site needs a finite, nonzero direction")
    return (u / norm).to(torch.float32)


def position_index(positions: tuple[int, ...] | None, n_pos: int, device: torch.device) -> torch.Tensor:
    if positions is None:
        return torch.arange(n_pos, device=device)
    resolved = []
    for p in positions:
        if not -n_pos <= p < n_pos:
            raise IndexError(f"position {p} out of range for sequences of length {n_pos}")
        resolved.append(p % n_pos)
    if len(set(resolved)) != len(resolved):
        raise ValueError(f"positions {positions} repeat a position for sequences of length {n_pos}")
    return torch.tensor(resolved, dtype=torch.long, device=device)


def check_resid_shapes(x: torch.Tensor, xbar: torch.Tensor) -> None:
    if x.dim() != 3:
        raise ValueError(f"the residual stream must be [batch, positions, d_model], got shape {tuple(x.shape)}")
    if xbar.dim() != 2:
        raise ValueError(f"the residual mean must be [positions, d_model], got shape {tuple(xbar.shape)}")
    if xbar.shape != x.shape[1:]:
        raise ValueError(
            f"the residual mean has shape {tuple(xbar.shape)} but the inputs have {tuple(x.shape[1:])}; "
            "the reference and evaluation sequences of a chunk key must have the same length"
        )


@dataclass(frozen=True, eq=False)
class DirectionSite(EditSite):
    layer: int
    direction: torch.Tensor = field(repr=False)
    positions: tuple[int, ...] | None = None
    _unit: torch.Tensor = field(init=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_unit", unit(self.direction))
        if self.positions is not None:
            object.__setattr__(self, "positions", tuple(int(p) for p in self.positions))

    @property
    def stream(self) -> Stream:
        return (RESID, self.layer)

    @property
    def u(self) -> torch.Tensor:
        return self._unit

    def check(self, probe: SiteProbe) -> None:
        check_layer(probe, self.layer)
        if self._unit.shape[0] != probe.d_model:
            raise ValueError(f"direction has {self._unit.shape[0]} entries, the residual stream has {probe.d_model}")

    def quantity(self, probe: SiteProbe, x: torch.Tensor) -> torch.Tensor:
        idx = position_index(self.positions, x.shape[-2], x.device)
        return x[..., idx, :] @ self._unit.to(x.device)

    def delta(self, x: torch.Tensor, xbar: torch.Tensor) -> torch.Tensor:
        check_resid_shapes(x, xbar)
        idx = position_index(self.positions, x.shape[-2], x.device)
        u = self._unit.to(x.device)
        q = x[:, idx] @ u
        qbar = xbar[idx] @ u
        out = torch.zeros_like(x)
        out[:, idx] = (qbar - q).unsqueeze(-1) * u
        return out

    def write(self, probe: SiteProbe, x: torch.Tensor, xbar: torch.Tensor) -> torch.Tensor:
        return self.delta(x, xbar)

    def edit(self, probe: SiteProbe, xbar: torch.Tensor, alpha: float) -> EditFn:
        def fn(x: torch.Tensor) -> torch.Tensor:
            return x + alpha * self.delta(x, xbar)

        return fn


def head_sites(heads: Iterable[tuple[int, int]]) -> list[HeadSite]:
    return [HeadSite(int(layer), int(h)) for layer, h in heads]


def site_clamps(probe: SiteProbe, rec: Record, site: Site) -> Clamps:
    z0, m0 = site.clamp_from(probe.parallel)
    clamp_z = {lj: rec.z[lj] for lj in range(z0, probe.n_layers)}
    clamp_mlp = {lj: rec.mlp[lj] for lj in range(m0, probe.n_layers)}
    return clamp_z, clamp_mlp


def require_site_probe(probe: Probe) -> SiteProbe:
    if not isinstance(probe, SiteProbe):
        raise TypeError("sites need a relaycw.sites.SiteProbe, got a plain Probe; build one with SiteProbe(model)")
    return probe


def check_sites(probe: SiteProbe, sites: Sequence[Site]) -> None:
    for site in sites:
        if not isinstance(site, Site):
            raise TypeError(f"expected a relaycw.sites.Site, got {type(site).__name__}")
        site.check(probe)


@torch.no_grad()
def site_means(probe: Probe, chunks: Iterable[Chunk], sites: Sequence[Site]) -> SiteMeans:
    probe = require_site_probe(probe)
    check_sites(probe, sites)
    streams = frozenset(site.stream for site in sites)
    acc: dict[Hashable, tuple[dict[Stream, torch.Tensor] | None, int]] = {}
    for c in chunks:
        _, _, x = probe.run_sites(c["ids"].to(probe.device), capture=streams)
        total, n = acc.get(c["key"], (None, 0))
        part = {s: v.sum(0) for s, v in x.items()}
        merged = part if total is None else {s: total[s] + part[s] for s in part}
        acc[c["key"]] = (merged, n + c["ids"].shape[0])
    return {key: {s: v / n for s, v in total.items()} for key, (total, n) in acc.items()}


@dataclass(frozen=True)
class SiteResult:
    site: Site
    passes: dict[float, Passes]
    bookkeeping: dict[float, float]
    zero_noise: float
    linearity: float


def checked_doses(doses: Iterable[float]) -> tuple[float, ...]:
    out = tuple(sorted({float(a) for a in doses}, reverse=True))
    if not out or out[-1] < 0:
        raise ValueError(f"doses must be a non-empty set of values >= 0, got {out}")
    return out


@torch.no_grad()
def measure_sites(
    probe: Probe,
    task: str,
    chunks: Iterable[Chunk],
    means: SiteMeans,
    sites: Sequence[Site],
    wmean: torch.Tensor,
    doses: Iterable[float] = (1.0,),
) -> list[SiteResult]:
    probe = require_site_probe(probe)
    check_sites(probe, sites)
    doses = checked_doses(doses)
    streams = frozenset(site.stream for site in sites)
    parts = [{a: empty_parts() for a in doses} for _ in sites]
    book = [{a: 0.0 for a in doses if a > 0} for _ in sites]
    zero = [0.0 for _ in sites]
    linearity = [0.0 for _ in sites]
    unembed = probe.unembed
    for c in chunks:
        ids = c["ids"].to(probe.device)
        m = means[c["key"]]
        resid, rec, x = probe.run_sites(ids, capture=streams, record=True)
        stats = probe.stats(resid)
        y_clean = readout(task, c, probe.ln_live(resid), unembed, wmean)
        for i, site in enumerate(sites):
            xbar = m[site.stream]
            write = site.write(probe, x[site.stream], xbar)
            clamps = site_clamps(probe, rec, site)
            d1 = None
            for a in doses:
                shifted = resid + a * write
                y_frozen = readout(task, c, probe.ln_frozen(shifted, stats), unembed, wmean)
                y_ln = readout(task, c, probe.ln_live(shifted), unembed, wmean)
                full = site.perturbed(probe, ids, xbar, a)
                y_full = readout(task, c, probe.ln_live(full), unembed, wmean)
                if a == 1.0:
                    d1 = y_frozen - y_clean
                elif a > 0 and d1 is not None:
                    linearity[i] = max(linearity[i], float(((y_frozen - y_clean) / a - d1).abs().max()))
                if a == 0.0:
                    zero[i] = max(zero[i], float((y_full - y_clean).abs().max()))
                else:
                    clamped = site.perturbed(probe, ids, xbar, a, clamps)
                    y_clamped = readout(task, c, probe.ln_live(clamped), unembed, wmean)
                    book[i][a] = max(book[i][a], float((y_clamped - y_ln).abs().max()))
                append_parts(parts[i][a], y_clean, y_frozen, y_ln, y_full)
    return [
        SiteResult(
            site=site,
            passes={a: collect(parts[i][a]) for a in doses},
            bookkeeping=book[i],
            zero_noise=zero[i],
            linearity=linearity[i],
        )
        for i, site in enumerate(sites)
    ]
