from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from typing import Any

import numpy as np
import torch
import torch.autograd.forward_ad as fwad

from relaycw.gates import CALIBRATION_TOL
from relaycw.passes import Passes
from relaycw.probe import Head, MeanZ, Probe, Record
from relaycw.readout import SLOPE_KEYS, coupling_stats, dose_ratio, slope
from relaycw.tasks import Chunk, readout

Clamps = tuple[Mapping[int, torch.Tensor] | None, Mapping[int, torch.Tensor] | None]
NO_CLAMPS: Clamps = (None, None)
CALIBRATION_V = 1.3
CALIBRATION_BETA = 0.05
NESTED_LEVEL_MARKER = "Nested forward mode"


class ForwardModeError(RuntimeError):
    pass


@dataclass(frozen=True)
class DerivativeResult:
    head: Head
    passes: Passes
    bookkeeping: float
    zero_noise: float


@contextmanager
def forward_level() -> Iterator[None]:
    try:
        fwad.enter_dual_level()
    except RuntimeError as err:
        if NESTED_LEVEL_MARKER not in str(err):
            raise
        raise ForwardModeError(
            "relaycw.derivative opens its own forward-mode AD level and cannot run inside "
            "torch.autograd.forward_ad.dual_level(); call it outside that context"
        ) from err
    try:
        yield
    finally:
        fwad.exit_dual_level()


def unpack_tangent(index: int, out: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    primal, tangent = fwad.unpack_dual(out)
    if tangent is None:
        raise ForwardModeError(
            f"output {index} carries no forward-mode tangent: alpha did not reach it as a dual tensor"
        )
    return primal.clone(), tangent.clone()


def jvp_at_zero(
    fn: Callable[[torch.Tensor], Sequence[torch.Tensor]], device: torch.device | str = "cpu"
) -> tuple[torch.Tensor, torch.Tensor]:
    with torch.no_grad(), forward_level():
        zero = torch.zeros((), dtype=torch.float32, device=device)
        pairs = [unpack_tangent(i, out) for i, out in enumerate(fn(fwad.make_dual(zero, torch.ones_like(zero))))]
    if not pairs:
        raise ValueError("jvp_at_zero needs at least one output")
    return torch.stack([p for p, _ in pairs]), torch.stack([t for _, t in pairs])


@contextmanager
def final_inputs(probe: Probe) -> Iterator[list[torch.Tensor]]:
    seen: list[torch.Tensor] = []

    def keep(module: torch.nn.Module, args: tuple[Any, ...]) -> None:
        seen.append(args[0])

    handle = probe.final_norm.register_forward_pre_hook(keep)
    try:
        yield seen
    finally:
        handle.remove()


def replaced_resid(
    probe: Probe, ids: torch.Tensor, head: Head, mean: MeanZ, alpha: torch.Tensor, clamps: Clamps = NO_CLAMPS
) -> torch.Tensor:
    layer, h = head
    clamp_z, clamp_mlp = clamps
    with final_inputs(probe) as seen:
        probe.run(ids, replace={layer: [h]}, mean_z=mean, alpha=alpha, clamp_z=clamp_z, clamp_mlp=clamp_mlp)
    if len(seen) != 1:
        raise RuntimeError(f"expected one final-norm input per forward pass, saw {len(seen)}")
    return seen[0]


def to_float64(t: torch.Tensor) -> np.ndarray:
    return t.double().cpu().numpy()


def pass_fields(
    y_clean: torch.Tensor, d: torch.Tensor, frozen: torch.Tensor, ln: torch.Tensor, full: torch.Tensor
) -> dict[str, np.ndarray]:
    return dict(
        d=to_float64(d),
        r=to_float64(full - frozen),
        r_ln=to_float64(ln - frozen),
        r_blocks=to_float64(full - ln),
        y_clean=to_float64(y_clean),
    )


def join_passes(parts: Sequence[dict[str, np.ndarray]]) -> Passes:
    return Passes(**{key: np.concatenate([p[key] for p in parts]) for key in parts[0]})


@dataclass(frozen=True)
class ChunkState:
    probe: Probe
    task: str
    chunk: Chunk
    ids: torch.Tensor
    resid: torch.Tensor
    rec: Record
    stats: tuple[torch.Tensor, ...]
    mean: MeanZ
    wmean: torch.Tensor

    def read(self, h: torch.Tensor) -> torch.Tensor:
        return readout(self.task, self.chunk, h, self.probe.unembed, self.wmean)

    def clean(self) -> torch.Tensor:
        return self.read(self.probe.ln_live(self.resid))


def chunk_state(probe: Probe, task: str, chunk: Chunk, mean: MeanZ, wmean: torch.Tensor) -> ChunkState:
    ids = chunk["ids"].to(probe.device)
    resid, rec = probe.run(ids, record=True)
    return ChunkState(probe, task, chunk, ids, resid, rec, probe.stats(resid), mean, wmean)


def shifted_readouts(s: ChunkState, head: Head, alpha: float | torch.Tensor) -> list[torch.Tensor]:
    shifted = s.resid + alpha * s.probe.head_write(s.rec, s.mean, head)
    return [s.read(s.probe.ln_frozen(shifted, s.stats)), s.read(s.probe.ln_live(shifted))]


def dual_readouts(s: ChunkState, head: Head, alpha: torch.Tensor) -> list[torch.Tensor]:
    probe = s.probe
    full = replaced_resid(probe, s.ids, head, s.mean, alpha)
    clamped = replaced_resid(probe, s.ids, head, s.mean, alpha, probe.downstream_clamps(s.rec, head[0]))
    return [*shifted_readouts(s, head, alpha), s.read(probe.ln_live(full)), s.read(probe.ln_live(clamped))]


@torch.no_grad()
def finite_readouts(s: ChunkState, head: Head, alpha: float) -> torch.Tensor:
    layer, h = head
    full, _ = s.probe.run(s.ids, replace={layer: [h]}, mean_z=s.mean, alpha=alpha)
    return torch.stack([*shifted_readouts(s, head, alpha), s.read(s.probe.ln_live(full))])


def head_jvp(s: ChunkState, head: Head) -> tuple[torch.Tensor, torch.Tensor]:
    return jvp_at_zero(partial(dual_readouts, s, head), s.probe.device)


def head_tangents(s: ChunkState, head: Head) -> torch.Tensor:
    return head_jvp(s, head)[1]


@torch.no_grad()
def derivative(
    probe: Probe,
    task: str,
    chunks: Iterable[Chunk],
    means: dict[Hashable, MeanZ],
    heads: Sequence[Head],
    wmean: torch.Tensor,
) -> list[DerivativeResult]:
    if not heads:
        return []
    parts: list[list[dict[str, np.ndarray]]] = [[] for _ in heads]
    book = [0.0 for _ in heads]
    zero = [0.0 for _ in heads]
    for chunk in chunks:
        s = chunk_state(probe, task, chunk, means[chunk["key"]], wmean)
        y_clean = s.clean()
        for i, head in enumerate(heads):
            primal, (frozen, ln, full, clamped) = head_jvp(s, head)
            parts[i].append(pass_fields(y_clean, frozen, frozen, ln, full))
            book[i] = max(book[i], float((clamped - ln).abs().max()))
            zero[i] = max(zero[i], float((primal[2] - y_clean).abs().max()))
    if not parts[0]:
        raise ValueError("derivative needs at least one chunk")
    return [
        DerivativeResult(head=tuple(head), passes=join_passes(parts[i]), bookkeeping=book[i], zero_noise=zero[i])
        for i, head in enumerate(heads)
    ]


@torch.no_grad()
def signed_passes(
    probe: Probe,
    task: str,
    chunks: Iterable[Chunk],
    means: dict[Hashable, MeanZ],
    heads: Sequence[Head],
    wmean: torch.Tensor,
    alpha: float,
) -> list[Passes]:
    if not heads:
        return []
    parts: list[list[dict[str, np.ndarray]]] = [[] for _ in heads]
    for chunk in chunks:
        s = chunk_state(probe, task, chunk, means[chunk["key"]], wmean)
        y_clean = s.clean()
        for i, head in enumerate(heads):
            frozen, ln, full = finite_readouts(s, head, float(alpha))
            parts[i].append(pass_fields(y_clean, frozen - y_clean, frozen, ln, full))
    if not parts[0]:
        raise ValueError("signed_passes needs at least one chunk")
    return [join_passes(p) for p in parts]


def slopes(p: Passes) -> dict[str, float]:
    return dict(b=slope(p.d, p.r), b_ln=slope(p.d, p.r_ln), b_blocks=slope(p.d, p.r_blocks))


def exact_dose_ratio(at_zero: Passes, at_one: Passes) -> dict[str, float | None]:
    small, full = slopes(at_zero), slopes(at_one)
    return {key: dose_ratio(small[key], full[key]) for key in SLOPE_KEYS}


def calibration_inputs(d_in: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    g = np.random.default_rng(seed)
    x = g.normal(size=(30000, d_in)).astype(np.float32)
    w = g.normal(size=d_in).astype(np.float32)
    u = np.tanh(x @ g.normal(size=d_in).astype(np.float32))
    h = np.tanh(x @ w)
    return torch.from_numpy(h), torch.from_numpy(u)


def counterweight_net(h: torch.Tensor, u: torch.Tensor, alpha: torch.Tensor) -> list[torch.Tensor]:
    v, beta = CALIBRATION_V, CALIBRATION_BETA
    ha = (1 - alpha) * h
    return [v * ha, v * ha + (v / beta) * torch.tanh(beta * (h - ha))]


def relay_net(h: torch.Tensor, u: torch.Tensor, alpha: torch.Tensor) -> list[torch.Tensor]:
    v, beta = CALIBRATION_V, CALIBRATION_BETA
    ha = (1 - alpha) * h
    return [v * ha + (v / beta) * torch.tanh(beta * h), v * ha + (v / beta) * torch.tanh(beta * ha)]


def null_net(h: torch.Tensor, u: torch.Tensor, alpha: torch.Tensor) -> list[torch.Tensor]:
    ha = (1 - alpha) * h
    frozen = CALIBRATION_V * ha + 0.8 * torch.tanh(0.9 * u)
    return [frozen, frozen]


CALIBRATION_NETS = dict(relay=relay_net, counterweight=counterweight_net, null=null_net)


def calibration_tangents(d_in: int = 8, seed: int = 12000) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    h, u = calibration_inputs(d_in, seed)
    out = {}
    for name, net in CALIBRATION_NETS.items():
        _, (frozen, full) = jvp_at_zero(partial(net, h, u))
        out[name] = (to_float64(frozen), to_float64(full - frozen))
    return out


def calibration_exact(d_in: int = 8, seed: int = 12000, tol: float = CALIBRATION_TOL) -> tuple[dict[str, float], bool]:
    rho = {name: coupling_stats(d, r)["rho"] for name, (d, r) in calibration_tangents(d_in, seed).items()}
    ok = abs(rho["relay"] - 1) <= tol and abs(rho["counterweight"] + 1) <= tol and rho["null"] == 0.0
    return rho, ok
