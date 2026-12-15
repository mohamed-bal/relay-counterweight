from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import torch
from torch import nn

from relaycw import (
    BOOKKEEPING_TOL,
    Enc,
    GPTNeoXAdapter,
    Probe,
    build_data,
    coupling_stats,
    mean_z,
    measure,
    summarize,
    tiny_gpt_neox,
    unembed_mean,
)
from relaycw.gates import CALIBRATION_DOSES, CALIBRATION_TOL
from relaycw.models import NormStats
from relaycw.passes import PARTS
from relaycw.sites import (
    HIDDEN,
    MLP,
    RESID,
    AttentionSite,
    DirectionSite,
    HeadSite,
    MLPSite,
    NeuronSite,
    Site,
    SiteProbe,
    Z,
    head_sites,
    measure_sites,
    neutral_site_state,
    site_means,
)

N_VOCAB = 256
TASKS = ("ioi", "induction_w")
CASES = [(p, t) for p in (True, False) for t in TASKS]
CASE_IDS = [f"{'parallel' if p else 'sequential'}-{t}" for p, t in CASES]
HEADS = [(0, 1), (1, 3), (2, 0), (3, 2)]
TEST_DOSES = (0.0, 0.03, 1.0)
D_MODEL = 64
D_MLP = 256
EV_CHUNKS = 4
CONSTRUCTION_CHUNKS = 2
CONSTRUCTION_NEURON = 5
NEURON_GAIN = 16.0


@pytest.fixture(scope="module")
def data() -> dict[str, Any]:
    return build_data(Enc(None, n_vocab=N_VOCAB, bos=0), (130, 256))


@pytest.fixture(scope="module")
def models() -> dict[bool, nn.Module]:
    return {parallel: tiny_gpt_neox(parallel) for parallel in (True, False)}


def direction(seed: int) -> torch.Tensor:
    return torch.randn(D_MODEL, generator=torch.Generator().manual_seed(seed))


def new_sites() -> list[Site]:
    return [
        NeuronSite(1, 7),
        NeuronSite(3, 200),
        MLPSite(1),
        MLPSite(3),
        AttentionSite(1),
        AttentionSite(3),
        DirectionSite(1, direction(11)),
        DirectionSite(2, direction(12), positions=(-1, -2, 3)),
    ]


@pytest.mark.parametrize(("parallel", "task"), CASES, ids=CASE_IDS)
def test_head_site_reproduces_measure_bit_for_bit(
    parallel: bool, task: str, models: dict[bool, nn.Module], data: dict[str, Any]
) -> None:
    model = models[parallel]
    split = data[task]
    with Probe(model) as probe:
        means = mean_z(probe, split["mu"])
        wmean = unembed_mean(probe.unembed, N_VOCAB)
        expected = measure(probe, task, split["ev"][:EV_CHUNKS], means, HEADS, wmean, doses=TEST_DOSES)
    sites = head_sites(HEADS)
    with SiteProbe(model) as probe:
        smeans = site_means(probe, split["mu"], sites)
        got = measure_sites(probe, task, split["ev"][:EV_CHUNKS], smeans, sites, wmean, doses=TEST_DOSES)
    assert sorted(smeans) == sorted(means)
    for key, per_layer in means.items():
        for layer, _ in HEADS:
            assert torch.equal(smeans[key][(Z, layer)], per_layer[layer])
    assert len(got) == len(expected)
    for res, ref in zip(got, expected, strict=True):
        assert (res.site.layer, res.site.head) == ref.head
        assert sorted(res.passes) == sorted(ref.passes)
        for a in TEST_DOSES:
            for part in PARTS:
                assert np.array_equal(getattr(res.passes[a], part), getattr(ref.passes[a], part)), (ref.head, a, part)
        assert res.bookkeeping == ref.bookkeeping
        assert res.zero_noise == ref.zero_noise
        assert res.linearity == ref.linearity


@pytest.mark.parametrize(("parallel", "task"), CASES, ids=CASE_IDS)
def test_new_sites_pass_bookkeeping_and_have_no_zero_dose_noise(
    parallel: bool, task: str, models: dict[bool, nn.Module], data: dict[str, Any]
) -> None:
    split = data[task]
    sites = new_sites()
    with SiteProbe(models[parallel]) as probe:
        wmean = unembed_mean(probe.unembed, N_VOCAB)
        means = site_means(probe, split["mu"], sites)
        results = measure_sites(probe, task, split["ev"][:EV_CHUNKS], means, sites, wmean, doses=TEST_DOSES)
    for res in results:
        assert sorted(res.bookkeeping) == [0.03, 1.0]
        for a, err in res.bookkeeping.items():
            assert err < BOOKKEEPING_TOL, (res.site, a, err)
        assert res.zero_noise == 0.0, res.site
        assert float(np.abs(res.passes[1.0].d).max()) > 1e-3, res.site
        assert float(np.abs(res.passes[0.0].d).max()) <= BOOKKEEPING_TOL, res.site


class ShortClamps:
    z_skip = 0
    mlp_skip = 0

    def clamp_from(self, parallel: bool) -> tuple[int, int]:
        z0, m0 = super().clamp_from(parallel)
        return z0 + self.z_skip, m0 + self.mlp_skip


def short_clamped(base: type, z_skip: int, mlp_skip: int, *args: Any) -> Site:
    cls = type(f"Short{base.__name__}", (ShortClamps, base), {"z_skip": z_skip, "mlp_skip": mlp_skip})
    return cls(*args)


@pytest.mark.parametrize(("z_skip", "mlp_skip"), [(1, 1), (1, 0), (0, 1)])
@pytest.mark.parametrize("parallel", [True, False])
def test_bookkeeping_catches_shortened_clamp_sets_of_mlp_neuron_and_direction_sites(
    parallel: bool, z_skip: int, mlp_skip: int, models: dict[bool, nn.Module], data: dict[str, Any]
) -> None:
    split = data["ioi"]
    u = direction(11)
    sites = [
        short_clamped(MLPSite, z_skip, mlp_skip, 1),
        short_clamped(NeuronSite, z_skip, mlp_skip, 1, 7),
        short_clamped(DirectionSite, z_skip, mlp_skip, 1, u),
    ]
    assert [s.clamp_from(parallel) for s in sites] == [(2 + z_skip, 2 + mlp_skip)] * 3
    with SiteProbe(models[parallel]) as probe:
        wmean = unembed_mean(probe.unembed, N_VOCAB)
        means = site_means(probe, split["mu"], sites)
        results = measure_sites(probe, "ioi", split["ev"][:2], means, sites, wmean)
    for res in results:
        assert res.bookkeeping[1.0] > 1e3 * BOOKKEEPING_TOL, (type(res.site).__name__, res.bookkeeping)


class SameLayerMLPUnclamped(AttentionSite):
    def clamp_from(self, parallel: bool) -> tuple[int, int]:
        return self.layer + 1, self.layer + 1


def test_bookkeeping_catches_a_missing_same_layer_mlp_clamp_in_sequential_blocks(
    models: dict[bool, nn.Module], data: dict[str, Any]
) -> None:
    split = data["ioi"]
    sites: list[Site] = [AttentionSite(1), SameLayerMLPUnclamped(1)]
    with SiteProbe(models[False]) as probe:
        wmean = unembed_mean(probe.unembed, N_VOCAB)
        means = site_means(probe, split["mu"], sites)
        right, wrong = measure_sites(probe, "ioi", split["ev"][:2], means, sites, wmean)
    assert right.bookkeeping[1.0] < BOOKKEEPING_TOL
    assert wrong.bookkeeping[1.0] > 1e3 * BOOKKEEPING_TOL


@pytest.mark.parametrize("parallel", [True, False])
def test_clamp_sets_per_site_type(parallel: bool) -> None:
    own_mlp = 2 if parallel else 1
    assert HeadSite(1, 0).clamp_from(parallel) == (2, own_mlp)
    assert AttentionSite(1).clamp_from(parallel) == (2, own_mlp)
    assert MLPSite(1).clamp_from(parallel) == (2, 2)
    assert NeuronSite(1, 0).clamp_from(parallel) == (2, 2)
    assert DirectionSite(1, direction(1)).clamp_from(parallel) == (2, 2)


@pytest.mark.parametrize("parallel", [True, False])
def test_idle_site_probe_leaves_logits_unchanged(parallel: bool) -> None:
    model = tiny_gpt_neox(parallel)
    ids = torch.randint(0, N_VOCAB, (3, 20), generator=torch.Generator().manual_seed(5))
    site = DirectionSite(1, direction(3))
    with torch.no_grad():
        plain = model(input_ids=ids, use_cache=False).logits
        with SiteProbe(model) as probe:
            assert probe.site_state == neutral_site_state()
            idle = model(input_ids=ids, use_cache=False).logits
            _, _, x = probe.run_sites(ids, capture=[(HIDDEN, 1), (RESID, 1), (MLP, 1), (Z, 1)])
            assert sorted(x) == sorted([(HIDDEN, 1), (RESID, 1), (MLP, 1), (Z, 1)])
            probe.run_sites(ids, edit=(site.stream, site.edit(probe, x[(RESID, 1)].mean(0), 1.0)))
            assert probe.site_state == neutral_site_state()
            after_edit = model(input_ids=ids, use_cache=False).logits
        after_close = model(input_ids=ids, use_cache=False).logits
    assert torch.equal(plain, idle)
    assert torch.equal(plain, after_edit)
    assert torch.equal(plain, after_close)


def test_site_state_is_neutral_after_a_failed_edit() -> None:
    model = tiny_gpt_neox(True)
    ids = torch.zeros(1, 4, dtype=torch.long)

    def boom(x: torch.Tensor) -> torch.Tensor:
        raise RuntimeError("edit failed")

    with SiteProbe(model) as probe:
        with pytest.raises(RuntimeError, match="edit failed"):
            probe.run_sites(ids, capture=[(HIDDEN, 0)], edit=((MLP, 0), boom))
        assert probe.site_state == neutral_site_state()


def test_site_validation() -> None:
    with pytest.raises(ValueError):
        DirectionSite(0, torch.zeros(D_MODEL))
    with SiteProbe(tiny_gpt_neox(True)) as probe:
        ids = torch.zeros(2, 5, dtype=torch.long)
        x = torch.randn(2, 5, D_MODEL)
        with pytest.raises(ValueError):
            DirectionSite(0, torch.ones(D_MODEL), positions=(1, -4)).write(probe, x, x.mean(0))
        with pytest.raises(IndexError):
            DirectionSite(0, torch.ones(D_MODEL), positions=(5,)).write(probe, x, x.mean(0))
        with pytest.raises(ValueError):
            site_means(probe, [dict(key=0, ids=ids)], [NeuronSite(0, D_MLP)])
        with pytest.raises(ValueError):
            site_means(probe, [dict(key=0, ids=ids)], [DirectionSite(0, torch.ones(3))])
        with pytest.raises(ValueError):
            site_means(probe, [dict(key=0, ids=ids)], [MLPSite(4)])
        with pytest.raises(ValueError):
            probe.run_sites(ids, capture=[("bogus", 0)])
    with Probe(tiny_gpt_neox(True)) as plain, pytest.raises(TypeError):
        site_means(plain, [dict(key=0, ids=torch.zeros(1, 4, dtype=torch.long))], [MLPSite(0)])


def test_direction_site_rejects_malformed_or_mismatched_means() -> None:
    site = DirectionSite(0, direction(5), positions=(-1,))
    x = torch.randn(2, 5, D_MODEL, generator=torch.Generator().manual_seed(2))
    with SiteProbe(tiny_gpt_neox(True)) as probe:
        for xs, xbar in [
            (x, torch.randn(7, D_MODEL)),
            (x, torch.randn(3, D_MODEL)),
            (x, torch.randn(5, D_MODEL - 1)),
            (x[0], x.mean(0)),
            (x.unsqueeze(0), x.mean(0)),
            (x, x),
            (x, x.mean(0).mean(0)),
        ]:
            with pytest.raises(ValueError):
                site.write(probe, xs, xbar)
            with pytest.raises(ValueError):
                site.edit(probe, xbar, 1.0)(xs)


def test_direction_site_refuses_means_from_sequences_of_another_length(
    models: dict[bool, nn.Module], data: dict[str, Any]
) -> None:
    chunk = data["ioi"]["ev"][0]
    short = dict(key=chunk["key"], ids=chunk["ids"][:, :-1])
    site = DirectionSite(1, direction(6), positions=(-1,))
    with SiteProbe(models[True]) as probe:
        wmean = unembed_mean(probe.unembed, N_VOCAB)
        means = site_means(probe, [short], [site])
        with pytest.raises(ValueError, match="same length"):
            measure_sites(probe, "ioi", [chunk], means, [site], wmean)
        assert probe.site_state == neutral_site_state()


def test_run_sites_rejects_bad_stream_layers_and_kinds() -> None:
    ids = torch.zeros(1, 4, dtype=torch.long)
    with SiteProbe(tiny_gpt_neox(False)) as probe:
        for stream in [(RESID, 4), (HIDDEN, -1), (Z, 4), (MLP, 7), (RESID, 1.0), (RESID, True)]:
            with pytest.raises(ValueError):
                probe.run_sites(ids, capture=[stream])
        for stream in [(RESID, 4), (MLP, -1), (HIDDEN, 9), (Z, 1), ("bogus", 1)]:
            with pytest.raises(ValueError):
                probe.run_sites(ids, edit=(stream, torch.neg))
        assert probe.site_state == neutral_site_state()
        _, _, x = probe.run_sites(ids, capture=[(RESID, np.int64(3))])
        assert (RESID, 3) in x


def test_direction_site_quantity_and_replacement() -> None:
    u = direction(4)
    site = DirectionSite(2, u * 3.0, positions=(0, -1))
    unit_u = u / u.norm()
    assert torch.allclose(site.u, unit_u.float())
    x = torch.randn(3, 6, D_MODEL, generator=torch.Generator().manual_seed(9))
    xbar = x.mean(0)
    with SiteProbe(tiny_gpt_neox(True)) as probe:
        q = site.quantity(probe, x)
        qbar = site.mean(probe, {site.stream: xbar})
        moved = site.edit(probe, xbar, 0.25)(x)
        q_moved = site.quantity(probe, moved)
    assert q.shape == (3, 2)
    assert torch.allclose(q_moved, q + 0.25 * (qbar - q), atol=1e-5)
    assert torch.equal(moved[:, 1:5], x[:, 1:5])


class IdentityFreeze:
    def __init__(self, module: nn.Module) -> None:
        self.module = module

    def stats(self, x: torch.Tensor) -> NormStats:
        return ()

    def frozen(self, x: torch.Tensor, stats: NormStats) -> torch.Tensor:
        return x


def identity_norm_model(parallel: bool) -> nn.Module:
    model = tiny_gpt_neox(parallel)
    model.gpt_neox.final_layer_norm = nn.Identity()
    return model


def identity_norm_probe(model: nn.Module) -> SiteProbe:
    adapter = GPTNeoXAdapter(model)
    adapter.norm_freeze = IdentityFreeze(adapter.final_norm)
    return SiteProbe(adapter)


@torch.no_grad()
def mute_attention(block: nn.Module) -> None:
    block.attention.dense.weight.zero_()
    block.attention.dense.bias.zero_()


@torch.no_grad()
def mute_mlp(block: nn.Module) -> None:
    block.mlp.dense_4h_to_h.weight.zero_()
    block.mlp.dense_4h_to_h.bias.zero_()


@torch.no_grad()
def linear_mlp(block: nn.Module, k: float) -> None:
    block.post_attention_layernorm = nn.Identity()
    block.mlp.act = nn.Identity()
    w_in = block.mlp.dense_h_to_4h
    w_out = block.mlp.dense_4h_to_h
    w_in.weight.zero_()
    w_in.weight[:D_MODEL, :D_MODEL] = torch.eye(D_MODEL)
    w_in.bias.zero_()
    w_out.weight.zero_()
    w_out.weight[:, :D_MODEL] = k * torch.eye(D_MODEL)
    w_out.bias.zero_()


@torch.no_grad()
def amplify_neuron(block: nn.Module, neuron: int, gain: float) -> None:
    block.mlp.dense_4h_to_h.weight[:, neuron] *= gain


def reader(block: nn.Module, k: float) -> None:
    mute_attention(block)
    if k == 0.0:
        mute_mlp(block)
    else:
        linear_mlp(block, k)


def construction_sites() -> list[Site]:
    return [
        HeadSite(2, 1),
        AttentionSite(2),
        MLPSite(2),
        NeuronSite(2, CONSTRUCTION_NEURON),
        DirectionSite(2, direction(21)),
        DirectionSite(2, direction(22), positions=(-1, -2)),
    ]


def run_construction(model: nn.Module, task: str, data: dict[str, Any], sites: list[Site]) -> list[Any]:
    split = data[task]
    with identity_norm_probe(model) as probe:
        wmean = unembed_mean(probe.unembed, N_VOCAB)
        means = site_means(probe, split["mu"], sites)
        return measure_sites(
            probe, task, split["ev"][:CONSTRUCTION_CHUNKS], means, sites, wmean, doses=CALIBRATION_DOSES
        )


def assert_proportional(res: Any, k: float) -> None:
    for a in CALIBRATION_DOSES:
        p = res.passes[a]
        assert float(np.abs(p.d).max()) > 1e-3, (res.site, a)
        assert np.all(p.r_ln == 0.0), (res.site, a)
        stats = summarize(p)
        assert abs(stats["rho"] - np.sign(k)) <= CALIBRATION_TOL, (res.site, a, stats["rho"])
        assert abs(coupling_stats(p.d, p.r)["rho"] - np.sign(k)) <= CALIBRATION_TOL, (res.site, a)
        assert abs(stats["c_dr"] - k) <= CALIBRATION_TOL, (res.site, a, stats["c_dr"])
        assert res.bookkeeping[a] < BOOKKEEPING_TOL, (res.site, a, res.bookkeeping[a])


def assert_null(res: Any) -> None:
    for a in CALIBRATION_DOSES:
        p = res.passes[a]
        assert float(np.abs(p.d).max()) > 1e-3, (res.site, a)
        assert np.all(p.r_ln == 0.0), (res.site, a)
        stats = coupling_stats(p.d, p.r)
        assert stats["rho"] == 0.0, (res.site, a, stats)
        assert abs(stats["c_dr"]) <= CALIBRATION_TOL, (res.site, a, stats["c_dr"])
        assert float(np.abs(p.r).max()) < BOOKKEEPING_TOL, (res.site, a, float(np.abs(p.r).max()))
        assert res.bookkeeping[a] < BOOKKEEPING_TOL, (res.site, a, res.bookkeeping[a])


@pytest.mark.parametrize("k", [0.5, -0.5, 0.0], ids=["relay", "counterweight", "null"])
@pytest.mark.parametrize(("parallel", "task"), CASES, ids=CASE_IDS)
def test_constructed_downstream_reader_gives_known_rho(
    parallel: bool, task: str, k: float, data: dict[str, Any]
) -> None:
    model = identity_norm_model(parallel)
    reader(model.gpt_neox.layers[3], k)
    amplify_neuron(model.gpt_neox.layers[2], CONSTRUCTION_NEURON, NEURON_GAIN)
    head_model = identity_norm_model(parallel)
    reader(head_model.gpt_neox.layers[3], k)
    mute_mlp(head_model.gpt_neox.layers[2])
    sites = construction_sites()
    head_results = run_construction(head_model, task, data, sites[:2])
    other_results = run_construction(model, task, data, sites[2:])
    for res in head_results + other_results:
        if k == 0.0:
            assert_null(res)
        else:
            assert_proportional(res, k)


@pytest.mark.parametrize(("parallel", "task"), CASES, ids=CASE_IDS)
def test_same_layer_mlp_reads_attention_only_in_sequential_blocks(
    parallel: bool, task: str, data: dict[str, Any]
) -> None:
    model = identity_norm_model(parallel)
    linear_mlp(model.gpt_neox.layers[3], 0.5)
    for res in run_construction(model, task, data, [HeadSite(3, 2), AttentionSite(3)]):
        if parallel:
            assert_null(res)
        else:
            assert_proportional(res, 0.5)


@pytest.mark.parametrize(("parallel", "task"), CASES, ids=CASE_IDS)
def test_sites_in_the_last_layer_see_no_downstream_response(parallel: bool, task: str, data: dict[str, Any]) -> None:
    model = identity_norm_model(parallel)
    sites: list[Site] = [MLPSite(3), NeuronSite(3, 9), DirectionSite(3, direction(31))]
    results = run_construction(model, task, data, sites)
    for res in results:
        assert_null(res)
    exact = results[-1]
    for a in CALIBRATION_DOSES:
        assert np.all(exact.passes[a].r == 0.0)
        assert summarize(exact.passes[a])["rho"] == 0.0
