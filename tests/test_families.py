from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Hashable, Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

import relaycw
from conftest import record_diff
from relaycw import (
    BOOKKEEPING_TOL,
    Enc,
    PrecisionError,
    Probe,
    adapter_for,
    bookkeeping_error,
    bookkeeping_gate,
    build_data,
    mean_z,
    measure,
    select_heads,
    unembed_mean,
)
from relaycw.families import (
    FAMILY_ADAPTERS,
    GemmaRMSNormFreeze,
    RMSNormFreeze,
    register_family_adapters,
    tiny_model,
)
from relaycw.models import ADAPTERS, GPTNeoXAdapter, LayerNormFreeze, register_adapter
from relaycw.tasks import TASKS

FAMILIES = ("gpt2", "llama", "mistral", "qwen2", "gemma")
RMS_FAMILIES = ("llama", "mistral", "qwen2", "gemma")
N_VOCAB = 256
DOSES = (0.03, 1.0)
BATCH_DOSES = (1.0,)
K_HEADS = 4
BATCH_HEADS = 2
BATCH_TOL = 1e-6
PARITY_TOL = 1e-5
RECHUNK = 16
SITE_ARRAYS = ("d", "r", "r_ln", "r_blocks")
CHECKPOINTS = {
    "gpt2": "openai-community/gpt2",
    "llama": "HuggingFaceTB/SmolLM2-135M",
    "mistral": "hf-internal-testing/tiny-random-MistralForCausalLM",
    "qwen2": "Qwen/Qwen2.5-0.5B",
    "gemma": "fxmarty/tiny-random-GemmaForCausalLM",
}
REVISIONS = {"gemma": "ca53c1ebb8b142110b71662d702e4923e5426cb4"}
NORM_FREEZE_TYPES = {
    "gpt2": LayerNormFreeze,
    "llama": RMSNormFreeze,
    "mistral": RMSNormFreeze,
    "qwen2": RMSNormFreeze,
    "gemma": GemmaRMSNormFreeze,
}


def restore_adapters(snapshot: dict[str, type]) -> None:
    ADAPTERS.clear()
    ADAPTERS.update(snapshot)


@pytest.fixture(scope="module", autouse=True)
def registered() -> Iterator[None]:
    snapshot = dict(ADAPTERS)
    register_family_adapters()
    yield
    restore_adapters(snapshot)


@pytest.fixture
def adapters_restored() -> Iterator[None]:
    snapshot = dict(ADAPTERS)
    yield
    restore_adapters(snapshot)


def assert_norm_parity(family: str, frozen: torch.Tensor, live: torch.Tensor) -> None:
    if family in RMS_FAMILIES:
        assert torch.equal(frozen, live)
    else:
        assert float((frozen - live).abs().max()) < PARITY_TOL


@pytest.fixture(scope="module")
def family_data() -> dict[str, Any]:
    return build_data(Enc(None, n_vocab=N_VOCAB, bos=0), (130, 256))


@pytest.fixture(scope="module", params=FAMILIES)
def family_model(request: pytest.FixtureRequest) -> tuple[str, torch.nn.Module]:
    return request.param, tiny_model(request.param)


def d_mlp(cfg: Any) -> int:
    if getattr(cfg, "model_type", None) == "gpt2":
        return int(cfg.n_inner or 4 * cfg.n_embd)
    return int(cfg.intermediate_size)


def rechunk(chunks: list[dict[str, Any]], size: int) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for group in groups_by_key(chunks):
        n = group["ids"].shape[0]
        for i in range(0, n, size):
            out.append({k: (v if k == "key" else v[i : i + size]) for k, v in group.items()})
    return out


def groups_by_key(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    runs: list[list[dict[str, Any]]] = []
    for c in chunks:
        if runs and runs[-1][0]["key"] == c["key"]:
            runs[-1].append(c)
        else:
            runs.append([c])
    return [merge(run) for run in runs]


def merge(run: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {"key": run[0]["key"]}
    for k in run[0]:
        if k == "key":
            continue
        values = [c[k] for c in run]
        out[k] = torch.cat(values) if isinstance(values[0], torch.Tensor) else np.concatenate(values)
    return out


@contextmanager
def single_thread() -> Iterator[None]:
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(threads)


def run_measurement(model: torch.nn.Module, task: str, data: dict[str, Any]) -> dict[str, Any]:
    split = data[task]
    with single_thread(), Probe(model) as probe:
        means: dict[Hashable, Any] = mean_z(probe, split["mu"])
        wmean = unembed_mean(probe.unembed, N_VOCAB)
        heads, e2 = select_heads(probe, task, split["sel"], means, wmean, k=K_HEADS)
        results = measure(probe, task, split["ev"], means, heads, wmean, doses=DOSES)
        rechunked = rechunk(split["ev"], RECHUNK)
        results_rechunked = measure(probe, task, rechunked, means, heads[:BATCH_HEADS], wmean, doses=BATCH_DOSES)
    return dict(
        heads=heads,
        e2=e2,
        results=results,
        results_rechunked=results_rechunked,
        sizes=[c["ids"].shape[0] for c in split["ev"]],
        sizes_rechunked=[c["ids"].shape[0] for c in rechunked],
    )


@pytest.fixture(scope="module")
def family_runs(family_model: tuple[str, torch.nn.Module], family_data: dict[str, Any]) -> dict[str, Any]:
    family, model = family_model
    return {task: run_measurement(model, task, family_data) for task in TASKS}


def test_register_family_adapters_maps_every_model_type() -> None:
    for family in FAMILIES:
        assert type(adapter_for(tiny_model(family))) is FAMILY_ADAPTERS[family]


def test_importing_relaycw_registers_every_family() -> None:
    code = "import relaycw\nfrom relaycw.models import ADAPTERS\nprint('ADAPTERS', *sorted(ADAPTERS))\n"
    env = {**os.environ, "PYTHONPATH": str(Path(relaycw.__file__).parents[1]), "PYTHONDONTWRITEBYTECODE": "1"}
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    lines = [line.split() for line in out.stdout.splitlines() if line.startswith("ADAPTERS ")]
    assert lines == [["ADAPTERS", *sorted([*FAMILIES, "gpt_neox"])]]


def test_unknown_model_type_names_the_registration_functions() -> None:
    model = torch.nn.Linear(2, 2)
    model.config = SimpleNamespace(model_type="not_a_family")
    with pytest.raises(NotImplementedError, match="register_adapter") as info:
        adapter_for(model)
    assert "relaycw.families" in str(info.value)


@pytest.mark.parametrize("family", FAMILIES)
@torch.no_grad()
def test_probe_out_weights_follow_replaced_parameters(family: str) -> None:
    model = tiny_model(family)
    with Probe(model) as probe:
        before = [w.clone() for w in probe.out_weights]
        model._apply(lambda t: t * 2 if t.is_floating_point() else t)
        after = probe.adapter.out_weights
        assert len(probe.out_weights) == len(after) == probe.n_layers
        for old, live, current in zip(before, probe.out_weights, after, strict=True):
            assert live.data_ptr() == current.data_ptr()
            assert torch.equal(live, current)
            assert torch.equal(live, old * 2)


def test_register_family_adapters_keeps_a_user_adapter(adapters_restored: None) -> None:
    register_adapter("llama", GPTNeoXAdapter)
    del ADAPTERS["gemma"]
    assert register_family_adapters() == ["gemma"]
    assert ADAPTERS["llama"] is GPTNeoXAdapter
    for family in FAMILIES:
        if family != "llama":
            assert ADAPTERS[family] is FAMILY_ADAPTERS[family]


def test_register_family_adapters_overwrites_when_asked(adapters_restored: None) -> None:
    register_adapter("llama", GPTNeoXAdapter)
    assert register_family_adapters(overwrite=True) == list(FAMILIES)
    for family in FAMILIES:
        assert ADAPTERS[family] is FAMILY_ADAPTERS[family]
    assert ADAPTERS["gpt_neox"] is GPTNeoXAdapter


@pytest.mark.parametrize("family", FAMILIES)
def test_tiny_model_leaves_the_global_rng_alone(family: str) -> None:
    before = torch.get_rng_state()
    first = tiny_model(family, seed=3)
    assert torch.equal(torch.get_rng_state(), before)
    second = tiny_model(family, seed=3)
    for (name, p), (_, q) in zip(first.named_parameters(), second.named_parameters(), strict=True):
        assert torch.equal(p, q), name


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_probe_refuses_half_precision(family: str, dtype: torch.dtype) -> None:
    model = tiny_model(family).to(dtype)
    with pytest.raises(PrecisionError):
        Probe(model)


@pytest.mark.parametrize("family", FAMILIES)
def test_probe_refuses_sdpa(family: str) -> None:
    model = tiny_model(family)
    model.set_attn_implementation("sdpa")
    with pytest.raises(PrecisionError):
        Probe(model)


def test_neutral_state_leaves_logits_unchanged(family_model: tuple[str, torch.nn.Module]) -> None:
    family, model = family_model
    ids = torch.randint(0, N_VOCAB, (3, 20), generator=torch.Generator().manual_seed(5))
    with torch.no_grad():
        plain = model(input_ids=ids, use_cache=False).logits
        with Probe(model) as probe:
            hooked = model(input_ids=ids, use_cache=False).logits
            resid, _ = probe.run(ids)
            via_live = model.get_output_embeddings()(probe.ln_live(resid))
            via_frozen = model.get_output_embeddings()(probe.ln_frozen(resid, probe.stats(resid)))
        after = model(input_ids=ids, use_cache=False).logits
    assert torch.equal(plain, hooked)
    assert torch.equal(plain, via_live)
    assert torch.equal(plain, after)
    assert_norm_parity(family, via_frozen, plain)


@torch.no_grad()
def test_adapter_layout(family_model: tuple[str, torch.nn.Module]) -> None:
    family, model = family_model
    with Probe(model) as probe:
        a = probe.adapter
        assert isinstance(a.norm_freeze, NORM_FREEZE_TYPES[family])
        assert a.parallel is False
        for layer in range(a.n_layers):
            assert a.out_weights[layer].shape == (a.d_model, a.n_heads * a.d_head)
            assert a.mlp_out_weight(layer).shape == (a.d_model, d_mlp(model.config))
            assert a.mlp_hidden(layer) in list(a.mlp(layer).modules())
            assert a.head_output(layer) in list(a.layer_module(layer).modules())
        ids = torch.randint(0, N_VOCAB, (2, 9), generator=torch.Generator().manual_seed(4))
        _, rec = probe.run(ids, record=True)
        assert rec.z[0].shape == (2, 9, a.n_heads * a.d_head)
        hidden = torch.randn(2, 9, a.mlp_out_weight(0).shape[1], generator=torch.Generator().manual_seed(8))
        expected = hidden @ a.mlp_out_weight(0).T
        got = a.mlp_hidden(0)(hidden) - a.mlp_hidden(0)(torch.zeros_like(hidden))
        assert float((got - expected).abs().max()) < 1e-4
        z = torch.randn(2, 9, a.n_heads * a.d_head, generator=torch.Generator().manual_seed(9))
        got = a.head_output(0)(z) - a.head_output(0)(torch.zeros_like(z))
        assert float((got - z @ a.out_weights[0].T).abs().max()) < 1e-4


def test_gemma_head_dim_differs_from_hidden_over_heads() -> None:
    model = tiny_model("gemma")
    with Probe(model) as probe:
        assert probe.n_heads * probe.d_head != probe.d_model
        assert model.config.num_key_value_heads < model.config.num_attention_heads


@torch.no_grad()
@pytest.mark.parametrize("family", FAMILIES)
def test_frozen_norm_parity_and_linearity(family: str) -> None:
    model = tiny_model(family)
    with Probe(model) as probe:
        gen = torch.Generator().manual_seed(7)
        x = 3.0 * torch.randn(2, 5, probe.d_model, generator=gen)
        y = 3.0 * torch.randn(2, 5, probe.d_model, generator=gen)
        stats = probe.stats(x)
        assert_norm_parity(family, probe.ln_frozen(x, stats), probe.ln_live(x))
        offset = probe.ln_frozen(torch.zeros_like(x), stats)
        combined = probe.ln_frozen(0.7 * x - 1.3 * y, stats) - offset
        separate = 0.7 * (probe.ln_frozen(x, stats) - offset) - 1.3 * (probe.ln_frozen(y, stats) - offset)
        assert float((combined - separate).abs().max()) < PARITY_TOL


@pytest.mark.parametrize("task", TASKS)
def test_bookkeeping_gate(family_runs: dict[str, Any], task: str) -> None:
    run = family_runs[task]
    assert len(run["heads"]) == K_HEADS
    assert float(run["e2"].max()) > 1e-3
    assert bookkeeping_error(run["results"]) < BOOKKEEPING_TOL
    assert bookkeeping_gate(run["results"])
    full = [res.passes[1.0] for res in run["results"]]
    assert max(float(np.abs(p.d).max()) for p in full) > 1e-2
    assert max(float(np.abs(p.r_blocks).max()) for p in full) > 1e-2


@pytest.mark.parametrize("task", TASKS)
def test_head_sites_do_not_depend_on_batch_size(family_runs: dict[str, Any], task: str) -> None:
    run = family_runs[task]
    assert run["sizes"] != run["sizes_rechunked"]
    assert sum(run["sizes"]) == sum(run["sizes_rechunked"])
    assert len(run["results_rechunked"]) == BATCH_HEADS
    worst = 0.0
    for base, other in zip(run["results"][:BATCH_HEADS], run["results_rechunked"], strict=True):
        assert base.head == other.head
        for a in BATCH_DOSES:
            for name in SITE_ARRAYS:
                left, right = getattr(base.passes[a], name), getattr(other.passes[a], name)
                assert left.shape == right.shape
                worst = max(worst, float(np.abs(left - right).max()))
    assert worst <= BATCH_TOL


@pytest.mark.slow
@pytest.mark.parametrize("family", FAMILIES)
def test_smallest_public_checkpoint_neutral_and_parity(family: str) -> None:
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        CHECKPOINTS[family], revision=REVISIONS.get(family), dtype=torch.float32, attn_implementation="eager"
    ).eval()
    n_vocab = int(model.config.vocab_size)
    ids = torch.randint(0, min(n_vocab, 1000), (2, 16), generator=torch.Generator().manual_seed(3))
    with torch.no_grad():
        plain = model(input_ids=ids, use_cache=False).logits
        with Probe(model) as probe:
            hooked = model(input_ids=ids, use_cache=False).logits
            resid, rec = probe.run(ids, record=True)
            via_live = model.get_output_embeddings()(probe.ln_live(resid))
            frozen = probe.ln_frozen(resid, probe.stats(resid))
            live = probe.ln_live(resid)
            parity = float((frozen - live).abs().max())
            scale = max(1.0, float(live.abs().max()))
            assert rec.z[0].shape[-1] == probe.n_heads * probe.d_head
    record_diff(f"checkpoint {family} frozen-norm parity / max(1, max|norm output|)", parity / scale)
    assert torch.equal(plain, hooked)
    assert torch.equal(plain, via_live)
    assert parity < PARITY_TOL * scale
