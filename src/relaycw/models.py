from __future__ import annotations

import importlib.util
from typing import Any, Protocol

import torch
from torch import nn

MEASUREMENT_DTYPE = torch.float32
MEASUREMENT_ATTENTION = "eager"


class PrecisionError(ValueError):
    pass


def require_precision(dtype: torch.dtype | str, attn: str) -> None:
    if dtype not in (torch.float32, "float32", "fp32"):
        raise PrecisionError(
            f"relaycw measures in float32 only, got {dtype}: bf16 and fp16 change Pythia-160m losses "
            "by 0.4-0.9 nats or give NaN"
        )
    if attn != MEASUREMENT_ATTENTION:
        raise PrecisionError(
            f"relaycw needs eager attention, got {attn!r}: the AOTriton sdpa backward computes wrong gradients"
        )


def check_model(model: nn.Module) -> None:
    dtypes = sorted({str(p.dtype) for p in model.parameters() if p.dtype != MEASUREMENT_DTYPE})
    if dtypes:
        raise PrecisionError(f"model parameters must all be float32, found {', '.join(dtypes)}")
    attn = getattr(model.config, "_attn_implementation", None)
    require_precision(MEASUREMENT_DTYPE, attn)


NormStats = tuple[torch.Tensor, ...]


class NormFreeze(Protocol):
    module: nn.Module

    def stats(self, x: torch.Tensor) -> NormStats: ...

    def frozen(self, x: torch.Tensor, stats: NormStats) -> torch.Tensor: ...


class LayerNormFreeze:
    def __init__(self, module: nn.LayerNorm) -> None:
        self.module = module

    def stats(self, x: torch.Tensor) -> NormStats:
        mu = x.mean(-1, keepdim=True)
        sd = torch.sqrt(x.var(-1, unbiased=False, keepdim=True) + self.module.eps)
        return mu, sd

    def frozen(self, x: torch.Tensor, stats: NormStats) -> torch.Tensor:
        mu, sd = stats
        return (x - mu) / sd * self.module.weight + self.module.bias


class Adapter(Protocol):
    model: nn.Module
    n_layers: int
    n_heads: int
    d_head: int
    d_model: int
    parallel: bool
    final_norm: nn.Module
    norm_freeze: NormFreeze
    unembed: torch.Tensor
    out_weights: list[torch.Tensor]

    def head_output(self, layer: int) -> nn.Module: ...

    def mlp(self, layer: int) -> nn.Module: ...

    def mlp_hidden(self, layer: int) -> nn.Module: ...

    def mlp_out_weight(self, layer: int) -> torch.Tensor: ...

    def layer_module(self, layer: int) -> nn.Module: ...

    def forward(self, ids: torch.Tensor) -> None: ...


class GPTNeoXAdapter:
    def __init__(self, model: nn.Module) -> None:
        check_model(model)
        cfg = model.config
        self.model = model
        self.base = model.gpt_neox
        self.n_layers = int(cfg.num_hidden_layers)
        self.n_heads = int(cfg.num_attention_heads)
        self.d_model = int(cfg.hidden_size)
        self.d_head = self.d_model // self.n_heads
        self.parallel = bool(cfg.use_parallel_residual)
        self.final_norm = self.base.final_layer_norm
        self.norm_freeze = LayerNormFreeze(self.final_norm)
        self.unembed = model.get_output_embeddings().weight
        self.out_weights = [blk.attention.dense.weight for blk in self.base.layers]

    def head_output(self, layer: int) -> nn.Module:
        return self.base.layers[layer].attention.dense

    def mlp(self, layer: int) -> nn.Module:
        return self.base.layers[layer].mlp

    def mlp_hidden(self, layer: int) -> nn.Module:
        return self.base.layers[layer].mlp.dense_4h_to_h

    def mlp_out_weight(self, layer: int) -> torch.Tensor:
        return self.base.layers[layer].mlp.dense_4h_to_h.weight

    def layer_module(self, layer: int) -> nn.Module:
        return self.base.layers[layer]

    def forward(self, ids: torch.Tensor) -> None:
        self.base(input_ids=ids, use_cache=False)


ADAPTERS: dict[str, type] = {"gpt_neox": GPTNeoXAdapter}


def register_adapter(model_type: str, cls: type) -> None:
    ADAPTERS[model_type] = cls


def adapter_for(model: nn.Module | Adapter) -> Adapter:
    if not isinstance(model, nn.Module):
        return model
    model_type = getattr(getattr(model, "config", None), "model_type", None)
    if model_type not in ADAPTERS:
        raise NotImplementedError(
            f"no relaycw adapter for model type {model_type!r}; available: {sorted(ADAPTERS)}; "
            "importing relaycw registers the families in relaycw.families, "
            "and register_adapter(model_type, cls) adds a new one"
        )
    return ADAPTERS[model_type](model)


def setup_torch() -> None:
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def load_pythia(
    repo: str,
    step: int,
    device: torch.device | str = "cpu",
    dtype: torch.dtype | str = torch.float32,
    attn: str = MEASUREMENT_ATTENTION,
) -> nn.Module:
    require_precision(dtype, attn)
    import transformers
    from transformers import GPTNeoXForCausalLM

    kw: dict[str, Any] = dict(revision=f"step{step}", attn_implementation=attn)
    kw["dtype" if int(transformers.__version__.split(".")[0]) >= 5 else "torch_dtype"] = torch.float32
    if importlib.util.find_spec("accelerate") is not None:
        kw["device_map"] = {"": str(device)}
    model = GPTNeoXForCausalLM.from_pretrained(repo, **kw)
    return model.float().to(device).eval()


def tiny_gpt_neox(parallel: bool, scale: float = 8.0, seed: int = 0) -> nn.Module:
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

    cfg = GPTNeoXConfig(
        vocab_size=256,
        hidden_size=64,
        num_attention_heads=4,
        num_hidden_layers=4,
        intermediate_size=256,
        max_position_embeddings=128,
        rotary_pct=0.25,
        use_parallel_residual=parallel,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        tie_word_embeddings=False,
        attn_implementation=MEASUREMENT_ATTENTION,
    )
    torch.manual_seed(seed)
    model = GPTNeoXForCausalLM(cfg).float().eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "layernorm" not in name and "layer_norm" not in name:
                p.mul_(scale)
    return model
