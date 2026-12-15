from __future__ import annotations

import pytest
import torch

from relaycw import PrecisionError, Probe, load_pythia, require_precision, tiny_gpt_neox


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, "bf16", "fp16", torch.float64])
def test_non_fp32_requests_raise(dtype: torch.dtype | str) -> None:
    with pytest.raises(PrecisionError):
        require_precision(dtype, "eager")


@pytest.mark.parametrize("attn", ["sdpa", "flash_attention_2", None])
def test_non_eager_attention_raises(attn: str | None) -> None:
    with pytest.raises(PrecisionError):
        require_precision(torch.float32, attn)


@pytest.mark.parametrize(
    ("dtype", "attn"), [(torch.bfloat16, "eager"), (torch.float16, "eager"), (torch.float32, "sdpa")]
)
def test_load_pythia_refuses_before_loading(dtype: torch.dtype, attn: str) -> None:
    with pytest.raises(PrecisionError):
        load_pythia("EleutherAI/pythia-160m", 143000, "cpu", dtype=dtype, attn=attn)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_probe_refuses_half_precision_models(dtype: torch.dtype) -> None:
    model = tiny_gpt_neox(True).to(dtype)
    with pytest.raises(PrecisionError):
        Probe(model)


def test_probe_refuses_sdpa_models() -> None:
    model = tiny_gpt_neox(True)
    model.set_attn_implementation("sdpa")
    with pytest.raises(PrecisionError):
        Probe(model)


def test_probe_accepts_fp32_eager() -> None:
    with Probe(tiny_gpt_neox(True)) as probe:
        assert probe.n_layers == 4


def test_run_refuses_a_model_changed_after_the_probe_was_built() -> None:
    model = tiny_gpt_neox(True)
    ids = torch.zeros(1, 4, dtype=torch.long)
    with Probe(model) as probe:
        model.set_attn_implementation("sdpa")
        with pytest.raises(PrecisionError):
            probe.run(ids)
        model.set_attn_implementation("eager")
        model.half()
        with pytest.raises(PrecisionError):
            probe.run(ids)
