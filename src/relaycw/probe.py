from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn

from relaycw.models import Adapter, NormStats, adapter_for, check_model

Head = tuple[int, int]
MeanZ = Mapping[int, torch.Tensor]


@dataclass
class Record:
    z: dict[int, torch.Tensor] = field(default_factory=dict)
    mlp: dict[int, torch.Tensor] = field(default_factory=dict)


@dataclass
class HookState:
    record: Record | None = None
    clamp_z: Mapping[int, torch.Tensor] | None = None
    clamp_mlp: Mapping[int, torch.Tensor] | None = None
    replace: Mapping[int, Sequence[int]] | None = None
    mean_z: MeanZ | None = None
    alpha: float = 1.0
    add: Mapping[int, torch.Tensor] | None = None
    resid: torch.Tensor | None = None
    active: bool = False


def neutral_state() -> HookState:
    return HookState()


class Probe:
    def __init__(self, model: nn.Module | Adapter) -> None:
        self.adapter = adapter_for(model)
        check_model(self.adapter.model)
        a = self.adapter
        self.n_layers = a.n_layers
        self.n_heads = a.n_heads
        self.d_model = a.d_model
        self.d_head = a.d_head
        self.parallel = a.parallel
        self.final_norm = a.final_norm
        self.unembed = a.unembed
        self.state = neutral_state()
        self._handles: list[Any] = []
        for layer in range(self.n_layers):
            self._handles.append(a.head_output(layer).register_forward_pre_hook(self._head_hook(layer)))
            self._handles.append(a.mlp(layer).register_forward_hook(self._mlp_hook(layer)))
        self._handles.append(self.final_norm.register_forward_pre_hook(self._final_hook))

    def __enter__(self) -> Probe:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles = []

    @property
    def device(self) -> torch.device:
        return self.unembed.device

    @property
    def out_weights(self) -> list[torch.Tensor]:
        return self.adapter.out_weights

    def head_slice(self, head: int) -> slice:
        return slice(head * self.d_head, (head + 1) * self.d_head)

    def _head_hook(self, layer: int) -> Callable[[nn.Module, tuple[Any, ...]], tuple[Any, ...]]:
        def hook(module: nn.Module, args: tuple[Any, ...]) -> tuple[Any, ...]:
            st = self.state
            z = args[0]
            if st.record is not None:
                st.record.z[layer] = z.detach()
            if st.clamp_z is not None and layer in st.clamp_z:
                z = st.clamp_z[layer].clone()
            if st.replace is not None and layer in st.replace:
                z = z.clone()
                for head in st.replace[layer]:
                    s = self.head_slice(head)
                    z[..., s] = z[..., s] + st.alpha * (st.mean_z[layer][..., s] - z[..., s])
            if st.add is not None and layer in st.add:
                z = z + st.add[layer]
            return (z,) + tuple(args[1:])

        return hook

    def _mlp_hook(self, layer: int) -> Callable[[nn.Module, tuple[Any, ...], torch.Tensor], torch.Tensor | None]:
        def hook(module: nn.Module, args: tuple[Any, ...], out: torch.Tensor) -> torch.Tensor | None:
            st = self.state
            if st.record is not None:
                st.record.mlp[layer] = out.detach()
            if st.clamp_mlp is not None and layer in st.clamp_mlp:
                return st.clamp_mlp[layer]
            return None

        return hook

    def _final_hook(self, module: nn.Module, args: tuple[Any, ...]) -> None:
        if self.state.active:
            self.state.resid = args[0].detach()

    def run(
        self,
        ids: torch.Tensor,
        *,
        record: bool = False,
        replace: Mapping[int, Sequence[int]] | None = None,
        mean_z: MeanZ | None = None,
        alpha: float = 1.0,
        add: Mapping[int, torch.Tensor] | None = None,
        clamp_z: Mapping[int, torch.Tensor] | None = None,
        clamp_mlp: Mapping[int, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, Record | None]:
        if replace is not None and mean_z is None:
            raise ValueError("replace needs mean_z")
        check_model(self.adapter.model)
        rec = Record() if record else None
        self.state = HookState(
            record=rec,
            clamp_z=clamp_z,
            clamp_mlp=clamp_mlp,
            replace=replace,
            mean_z=mean_z,
            alpha=alpha,
            add=add,
            active=True,
        )
        try:
            with torch.no_grad():
                self.adapter.forward(ids)
            resid = self.state.resid
        finally:
            self.state = neutral_state()
        if resid is None:
            raise RuntimeError("the final norm was not reached during the forward pass")
        return resid, rec

    def stats(self, x: torch.Tensor) -> NormStats:
        return self.adapter.norm_freeze.stats(x)

    def ln_live(self, x: torch.Tensor) -> torch.Tensor:
        return self.final_norm(x)

    def ln_frozen(self, x: torch.Tensor, stats: NormStats) -> torch.Tensor:
        return self.adapter.norm_freeze.frozen(x, stats)

    def head_write(self, rec: Record, mean_z: MeanZ, head: Head) -> torch.Tensor:
        layer, h = head
        s = self.head_slice(h)
        return (mean_z[layer][..., s] - rec.z[layer][..., s]) @ self.out_weights[layer][:, s].T

    def downstream_clamps(self, rec: Record, layer: int) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]:
        clamp_z = {lj: rec.z[lj] for lj in range(layer + 1, self.n_layers)}
        clamp_mlp = {lj: rec.mlp[lj] for lj in range(layer + (1 if self.parallel else 0), self.n_layers)}
        return clamp_z, clamp_mlp
