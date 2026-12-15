from __future__ import annotations

import pytest
import torch

from relaycw import Probe, neutral_state, tiny_gpt_neox


@pytest.mark.parametrize("parallel", [True, False])
def test_clean_pass_with_neutral_state_equals_model_without_hooks(parallel: bool) -> None:
    model = tiny_gpt_neox(parallel)
    ids = torch.randint(0, 256, (3, 20), generator=torch.Generator().manual_seed(5))
    with torch.no_grad():
        plain = model(input_ids=ids, use_cache=False).logits
        with Probe(model) as probe:
            assert probe.state == neutral_state()
            hooked = model(input_ids=ids, use_cache=False).logits
            resid, rec = probe.run(ids)
            assert rec is None
            assert probe.state == neutral_state()
            via_probe = model.get_output_embeddings()(probe.ln_live(resid))
            assert probe.state == neutral_state()
        after = model(input_ids=ids, use_cache=False).logits
    assert torch.equal(plain, hooked)
    assert torch.equal(plain, via_probe)
    assert torch.equal(plain, after)


def test_state_is_neutral_after_a_failed_run() -> None:
    model = tiny_gpt_neox(True)
    with Probe(model) as probe:
        with pytest.raises(ValueError):
            probe.run(torch.zeros(1, 4, dtype=torch.long), replace={0: [0]})
        bad = {0: torch.zeros(1, 1, 3)}
        with pytest.raises(RuntimeError):
            probe.run(torch.zeros(1, 4, dtype=torch.long), clamp_z=bad)
        assert probe.state == neutral_state()


@pytest.mark.parametrize("parallel", [True, False])
def test_adapter_exposes_the_modules_sites_need(parallel: bool) -> None:
    model = tiny_gpt_neox(parallel)
    with Probe(model) as probe:
        a = probe.adapter
        assert a.d_head * a.n_heads == a.d_model
        for layer in range(a.n_layers):
            assert a.mlp_out_weight(layer).shape == (a.d_model, model.config.intermediate_size)
            assert a.mlp_hidden(layer).weight is a.mlp_out_weight(layer)
            assert a.layer_module(layer) is model.gpt_neox.layers[layer]
        x = torch.randn(2, 5, a.d_model, generator=torch.Generator().manual_seed(7))
        with torch.no_grad():
            stats = probe.stats(x)
            gap = float((probe.ln_frozen(x, stats) - probe.final_norm(x)).abs().max())
        assert gap < 1e-5


def test_record_and_clamp_reproduce_the_clean_pass() -> None:
    model = tiny_gpt_neox(False)
    ids = torch.randint(0, 256, (2, 16), generator=torch.Generator().manual_seed(6))
    with Probe(model) as probe:
        clean, rec = probe.run(ids, record=True)
        assert sorted(rec.z) == list(range(probe.n_layers))
        assert sorted(rec.mlp) == list(range(probe.n_layers))
        clamped, _ = probe.run(ids, clamp_z=rec.z, clamp_mlp=rec.mlp)
    assert torch.equal(clean, clamped)
