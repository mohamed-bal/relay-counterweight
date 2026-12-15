from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from torch import nn

from relaycw.models import (
    ADAPTERS,
    MEASUREMENT_ATTENTION,
    LayerNormFreeze,
    NormFreeze,
    NormStats,
    check_model,
    register_adapter,
)

TINY_VOCAB = 256
TINY_D_MODEL = 64
TINY_HEADS = 4
TINY_KV_HEADS = 2
TINY_LAYERS = 4
TINY_D_MLP = 256
TINY_POSITIONS = 128
TINY_GEMMA_HEAD_DIM = 24
NORM_JITTER = 0.1


def rms_eps(module: nn.Module) -> float:
    for name in ("variance_epsilon", "eps"):
        if hasattr(module, name):
            return float(getattr(module, name))
    raise TypeError(f"{type(module).__name__} has neither variance_epsilon nor eps")


class RMSNormFreeze:
    def __init__(self, module: nn.Module) -> None:
        self.module = module
        self.eps = rms_eps(module)

    def stats(self, x: torch.Tensor) -> NormStats:
        return (torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps),)

    def frozen(self, x: torch.Tensor, stats: NormStats) -> torch.Tensor:
        (scale,) = stats
        return self.module.weight * (x * scale)


class GemmaRMSNormFreeze(RMSNormFreeze):
    def frozen(self, x: torch.Tensor, stats: NormStats) -> torch.Tensor:
        (scale,) = stats
        return (x * scale) * (1.0 + self.module.weight)


def require_head_layout(name: str, in_features: int, n_heads: int, d_head: int) -> None:
    if in_features != n_heads * d_head:
        raise ValueError(f"{name} reads {in_features} features, expected n_heads * d_head = {n_heads} * {d_head}")


class GPT2Adapter:
    def __init__(self, model: nn.Module) -> None:
        check_model(model)
        cfg = model.config
        self.model = model
        self.base = model.transformer
        self.n_layers = int(cfg.n_layer)
        self.n_heads = int(cfg.n_head)
        self.d_model = int(cfg.n_embd)
        self.d_head = int(self.base.h[0].attn.head_dim)
        self.parallel = False
        self.final_norm = self.base.ln_f
        self.norm_freeze: NormFreeze = LayerNormFreeze(self.final_norm)
        self.unembed = model.get_output_embeddings().weight
        require_head_layout("attn.c_proj", self.base.h[0].attn.c_proj.weight.shape[0], self.n_heads, self.d_head)

    @property
    def out_weights(self) -> list[torch.Tensor]:
        return [blk.attn.c_proj.weight.T for blk in self.base.h]

    def head_output(self, layer: int) -> nn.Module:
        return self.base.h[layer].attn.c_proj

    def mlp(self, layer: int) -> nn.Module:
        return self.base.h[layer].mlp

    def mlp_hidden(self, layer: int) -> nn.Module:
        return self.base.h[layer].mlp.c_proj

    def mlp_out_weight(self, layer: int) -> torch.Tensor:
        return self.base.h[layer].mlp.c_proj.weight.T

    def layer_module(self, layer: int) -> nn.Module:
        return self.base.h[layer]

    def forward(self, ids: torch.Tensor) -> None:
        self.base(input_ids=ids, use_cache=False)


class LlamaFamilyAdapter:
    norm_freeze_type: type[RMSNormFreeze] = RMSNormFreeze

    def __init__(self, model: nn.Module) -> None:
        check_model(model)
        cfg = model.config
        self.model = model
        self.base = model.model
        self.n_layers = int(cfg.num_hidden_layers)
        self.n_heads = int(cfg.num_attention_heads)
        self.n_kv_heads = int(cfg.num_key_value_heads)
        self.d_model = int(cfg.hidden_size)
        self.d_head = int(self.base.layers[0].self_attn.head_dim)
        self.parallel = False
        self.final_norm = self.base.norm
        self.norm_freeze: NormFreeze = self.norm_freeze_type(self.final_norm)
        self.unembed = model.get_output_embeddings().weight
        self.out_weights = [layer.self_attn.o_proj.weight for layer in self.base.layers[: self.n_layers]]
        require_head_layout("self_attn.o_proj", self.out_weights[0].shape[1], self.n_heads, self.d_head)

    def head_output(self, layer: int) -> nn.Module:
        return self.base.layers[layer].self_attn.o_proj

    def mlp(self, layer: int) -> nn.Module:
        return self.base.layers[layer].mlp

    def mlp_hidden(self, layer: int) -> nn.Module:
        return self.base.layers[layer].mlp.down_proj

    def mlp_out_weight(self, layer: int) -> torch.Tensor:
        return self.base.layers[layer].mlp.down_proj.weight

    def layer_module(self, layer: int) -> nn.Module:
        return self.base.layers[layer]

    def forward(self, ids: torch.Tensor) -> None:
        self.base(input_ids=ids, use_cache=False)


class GemmaAdapter(LlamaFamilyAdapter):
    norm_freeze_type = GemmaRMSNormFreeze


FAMILY_ADAPTERS: dict[str, type] = {
    "gpt2": GPT2Adapter,
    "llama": LlamaFamilyAdapter,
    "mistral": LlamaFamilyAdapter,
    "qwen2": LlamaFamilyAdapter,
    "gemma": GemmaAdapter,
}


def register_family_adapters(overwrite: bool = False) -> list[str]:
    registered = []
    for model_type, cls in FAMILY_ADAPTERS.items():
        if overwrite or model_type not in ADAPTERS:
            register_adapter(model_type, cls)
            registered.append(model_type)
    return registered


def is_norm(module: nn.Module) -> bool:
    return isinstance(module, nn.LayerNorm) or type(module).__name__.endswith("RMSNorm")


def norm_parameter_ids(model: nn.Module) -> set[int]:
    return {id(p) for m in model.modules() if is_norm(m) for p in m.parameters(recurse=False)}


def randomize(model: nn.Module, scale: float, seed: int) -> nn.Module:
    norms = norm_parameter_ids(model)
    gen = torch.Generator().manual_seed(seed + 1)
    with torch.no_grad():
        for p in model.parameters():
            if id(p) in norms:
                p.add_(NORM_JITTER * torch.randn(p.shape, generator=gen, dtype=p.dtype))
            else:
                p.mul_(scale)
    return model


def build(model_cls: Callable[[Any], nn.Module], cfg: Any, scale: float, seed: int) -> nn.Module:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = model_cls(cfg).float().eval()
    return randomize(model, scale, seed)


def llama_family_kwargs() -> dict[str, Any]:
    return dict(
        vocab_size=TINY_VOCAB,
        hidden_size=TINY_D_MODEL,
        intermediate_size=TINY_D_MLP,
        num_hidden_layers=TINY_LAYERS,
        num_attention_heads=TINY_HEADS,
        num_key_value_heads=TINY_KV_HEADS,
        max_position_embeddings=TINY_POSITIONS,
        attention_dropout=0.0,
        pad_token_id=None,
        tie_word_embeddings=False,
        attn_implementation=MEASUREMENT_ATTENTION,
    )


def tiny_gpt2(scale: float = 8.0, seed: int = 0) -> nn.Module:
    from transformers import GPT2Config, GPT2LMHeadModel

    cfg = GPT2Config(
        vocab_size=TINY_VOCAB,
        n_embd=TINY_D_MODEL,
        n_head=TINY_HEADS,
        n_layer=TINY_LAYERS,
        n_inner=TINY_D_MLP,
        n_positions=TINY_POSITIONS,
        resid_pdrop=0.0,
        embd_pdrop=0.0,
        attn_pdrop=0.0,
        bos_token_id=0,
        eos_token_id=0,
        tie_word_embeddings=False,
        attn_implementation=MEASUREMENT_ATTENTION,
    )
    return build(GPT2LMHeadModel, cfg, scale, seed)


def tiny_llama(scale: float = 8.0, seed: int = 0) -> nn.Module:
    from transformers import LlamaConfig, LlamaForCausalLM

    return build(LlamaForCausalLM, LlamaConfig(**llama_family_kwargs()), scale, seed)


def tiny_mistral(scale: float = 8.0, seed: int = 0) -> nn.Module:
    from transformers import MistralConfig, MistralForCausalLM

    cfg = MistralConfig(**llama_family_kwargs(), sliding_window=None)
    return build(MistralForCausalLM, cfg, scale, seed)


def tiny_qwen2(scale: float = 8.0, seed: int = 0) -> nn.Module:
    from transformers import Qwen2Config, Qwen2ForCausalLM

    cfg = Qwen2Config(**llama_family_kwargs(), use_sliding_window=False)
    return build(Qwen2ForCausalLM, cfg, scale, seed)


def tiny_gemma(scale: float = 8.0, seed: int = 0) -> nn.Module:
    from transformers import GemmaConfig, GemmaForCausalLM

    cfg = GemmaConfig(**llama_family_kwargs(), head_dim=TINY_GEMMA_HEAD_DIM)
    return build(GemmaForCausalLM, cfg, scale, seed)


TINY_BUILDERS: dict[str, Callable[..., nn.Module]] = {
    "gpt2": tiny_gpt2,
    "llama": tiny_llama,
    "mistral": tiny_mistral,
    "qwen2": tiny_qwen2,
    "gemma": tiny_gemma,
}


def tiny_model(family: str, scale: float = 8.0, seed: int = 0) -> nn.Module:
    if family not in TINY_BUILDERS:
        raise KeyError(f"no tiny builder for {family!r}; available: {sorted(TINY_BUILDERS)}")
    return TINY_BUILDERS[family](scale=scale, seed=seed)
