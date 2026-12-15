from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import numpy as np
import pytest
import torch

import relaycw.attribution as attribution_module
from conftest import N_VOCAB, record_diff
from relaycw import (
    BOOKKEEPING_TOL,
    GPTNeoXAdapter,
    Probe,
    Record,
    mean_z,
    measure,
    readout,
    tiny_gpt_neox,
    unembed_mean,
)
from relaycw.attribution import (
    ATTN,
    LEVELS,
    MLP,
    Attribution,
    AttributionError,
    AttributionProbe,
    Component,
    PassContext,
    attribute,
    build_clamps,
    chunk_parts,
    downstream_components,
    layer_totals,
    ln_split,
)
from relaycw.passes import to_numpy

LAYER_HEADS = ((0, 1), (1, 2), (2, 0), (3, 3))
LAYER_DOSES = (1.0, 0.3)
HEAD_HEADS = ((0, 1), (3, 3))
HEAD_DOSES = (1.0,)
SPLIT_HEADS = ((0, 1), (2, 3))
SUM_TOL = 1e-5
EXACT_TOL = 1e-6


def max_abs(a: np.ndarray) -> float:
    return float(np.max(np.abs(a), initial=0.0))


@pytest.fixture(scope="module")
def attributed(case: tuple[bool, str], tiny_models: dict, tiny_data: dict[str, Any]) -> dict[str, Any]:
    parallel, task = case
    split = tiny_data[task]
    chunks = split["ev"][:1]
    model = tiny_models[parallel]
    with AttributionProbe(model) as probe:
        means = mean_z(probe, split["mu"])
        wmean = unembed_mean(probe.unembed, N_VOCAB)
        layer = attribute(probe, task, chunks, means, LAYER_HEADS, wmean, LAYER_DOSES, "layer")
        head = attribute(probe, task, chunks, means, HEAD_HEADS, wmean, HEAD_DOSES, "head")
        passes = measure(probe, task, chunks, means, LAYER_HEADS, wmean, doses=LAYER_DOSES)
    return dict(
        layer=layer,
        head=head,
        measure=passes,
        parallel=parallel,
        task=task,
        model=model,
        chunks=chunks,
        means=means,
        wmean=wmean,
    )


def entries(run: dict[str, Any], level: str) -> Iterator[tuple[tuple[int, int], float, Attribution]]:
    for res in run[level]:
        for alpha, attr in res.doses.items():
            yield res.head, alpha, attr


def layer_entry(run: dict[str, Any], head: tuple[int, int], alpha: float) -> Attribution:
    return run["layer"][LAYER_HEADS.index(head)].doses[alpha]


def measured_r_blocks(run: dict[str, Any], head: tuple[int, int], alpha: float) -> np.ndarray:
    return run["measure"][LAYER_HEADS.index(head)].passes[alpha].r_blocks


def test_components_follow_block_structure(tiny_models: dict) -> None:
    for parallel, model in tiny_models.items():
        with Probe(model) as probe:
            n = probe.n_layers
            rec = Record(z={lj: torch.zeros(1) for lj in range(n)}, mlp={lj: torch.zeros(1) for lj in range(n)})
            for layer in range(n):
                comps = downstream_components(probe, layer)
                clamp_z, clamp_mlp = probe.downstream_clamps(rec, layer)
                expected = {(ATTN, lj) for lj in clamp_z} | {(MLP, lj) for lj in clamp_mlp}
                assert {(c.kind, c.layer) for c in comps} == expected
                assert len(comps) == len(expected)
                order = [(c.layer, 0 if c.kind == ATTN else 1) for c in comps]
                assert order == sorted(order)
                assert parallel or comps[0] == Component(MLP, layer)
                heads = downstream_components(probe, layer, "head")
                keys, _ = layer_totals(heads, np.zeros((len(heads), 1)))
                assert keys == comps
                assert sum(c.kind == ATTN for c in heads) == probe.n_heads * (n - layer - 1)


@pytest.mark.parametrize("level", LEVELS)
def test_telescoping_sums_to_r_blocks(attributed: dict[str, Any], level: str) -> None:
    checked = 0
    for head, alpha, attr in entries(attributed, level):
        if not attr.components:
            continue
        total = attr.telescoping.sum(0)
        assert attr.telescoping.shape == (len(attr.components), attr.r_blocks.shape[0])
        assert max_abs(attr.r_blocks) > SUM_TOL, (head, alpha, max_abs(attr.r_blocks))
        own = record_diff(f"attribution telescoping-sum vs r_blocks ({level})", max_abs(total - attr.r_blocks))
        lib = record_diff(
            f"attribution telescoping-sum vs measure r_blocks ({level})",
            max_abs(total - measured_r_blocks(attributed, head, alpha)),
        )
        assert own <= SUM_TOL, (head, alpha, own)
        assert lib <= SUM_TOL, (head, alpha, lib)
        checked += 1
    assert checked >= 1


@pytest.mark.parametrize("level", LEVELS)
def test_parts_are_not_vacuous(attributed: dict[str, Any], level: str) -> None:
    middle = [attr for _, _, attr in entries(attributed, level) if len(attr.components) >= 3]
    assert middle
    assert max(max_abs(a.telescoping[1:-1]) for a in middle) > SUM_TOL
    assert max(max_abs(a.single_release[1:-1]) for a in middle) > SUM_TOL
    assert max(max_abs(a.single_clamp[1:-1]) for a in middle) > SUM_TOL


@pytest.mark.parametrize("level", LEVELS)
def test_final_pass_is_y_full_and_first_pass_is_y_ln(attributed: dict[str, Any], level: str) -> None:
    for head, alpha, attr in entries(attributed, level):
        final = record_diff(f"attribution final pass vs y_full ({level})", attr.final_gap)
        first = record_diff(f"attribution all-clamped pass vs y_ln ({level})", attr.clamped_gap)
        assert final <= EXACT_TOL, (head, alpha, final)
        assert first <= SUM_TOL, (head, alpha, first)
        assert attr.clamped_gap == max_abs(attr.clamped_offset)


def test_head_parts_sum_to_layer_parts(attributed: dict[str, Any]) -> None:
    for head, alpha, by_head in entries(attributed, "head"):
        by_layer = layer_entry(attributed, head, alpha)
        keys, totals = layer_totals(by_head.components, by_head.telescoping)
        assert keys == by_layer.components
        err = record_diff("attribution head parts vs layer parts", max_abs(totals - by_layer.telescoping))
        assert err <= EXACT_TOL, (head, alpha, err)
        assert np.array_equal(by_head.r_blocks, by_layer.r_blocks)
        assert np.array_equal(by_head.clamped_offset, by_layer.clamped_offset)


@pytest.mark.parametrize("level", LEVELS)
def test_interaction_remainders(attributed: dict[str, Any], level: str) -> None:
    for head, alpha, attr in entries(attributed, level):
        n = attr.r_blocks.shape[0]
        assert attr.single_release.shape == attr.single_clamp.shape == (len(attr.components), n)
        assert np.array_equal(attr.release_interaction, attr.r_blocks - attr.single_release.sum(0))
        assert np.array_equal(attr.clamp_interaction, attr.r_blocks - attr.single_clamp.sum(0))
        if not attr.components:
            continue
        first = record_diff(
            f"attribution first telescoping part - first single release - clamped offset ({level})",
            max_abs(attr.telescoping[0] - attr.single_release[0] - attr.clamped_offset),
        )
        assert first <= EXACT_TOL, (head, alpha, first)
        last = record_diff(
            f"attribution last telescoping part vs single clamp ({level})",
            max_abs(attr.telescoping[-1] - attr.single_clamp[-1]),
        )
        if len(attr.components) > 1:
            assert np.array_equal(attr.telescoping[-1], attr.single_clamp[-1]), (head, alpha, last)
        else:
            assert abs(last - attr.clamped_gap) <= EXACT_TOL, (head, alpha, last, attr.clamped_gap)


def test_head_without_downstream_components(attributed: dict[str, Any]) -> None:
    for level in LEVELS:
        for alpha, attr in attributed[level][-1].doses.items():
            assert attributed[level][-1].head == (3, 3)
            if attributed["parallel"]:
                assert attr.components == ()
                assert attr.telescoping.shape == (0, attr.r_blocks.shape[0])
                assert np.array_equal(attr.release_interaction, attr.r_blocks)
                assert np.array_equal(attr.clamp_interaction, attr.r_blocks)
                assert max_abs(attr.r_blocks) <= SUM_TOL, (alpha, max_abs(attr.r_blocks))
            else:
                assert attr.components == (Component(MLP, 3),)
                assert max_abs(attr.single_release[0] - attr.single_clamp[0]) <= EXACT_TOL
                assert max_abs(attr.release_interaction - attr.clamped_offset) <= EXACT_TOL
                assert max_abs(attr.clamp_interaction - attr.clamped_offset) <= EXACT_TOL


def without(clamps: dict[int, torch.Tensor], layer: int) -> dict[int, torch.Tensor]:
    return {k: v for k, v in clamps.items() if k != layer}


@torch.no_grad()
def test_middle_single_parts_match_independent_passes(attributed: dict[str, Any]) -> None:
    run = attributed
    head = (0, 1)
    layer, h = head
    c = run["chunks"][0]
    ids = c["ids"]
    m = run["means"][c["key"]]
    with Probe(run["model"]) as probe:

        def y(alpha: float, clamp_z: dict | None, clamp_mlp: dict | None) -> np.ndarray:
            out, _ = probe.run(ids, replace={layer: [h]}, mean_z=m, alpha=alpha, clamp_z=clamp_z, clamp_mlp=clamp_mlp)
            return to_numpy(readout(run["task"], c, probe.ln_live(out), probe.unembed, run["wmean"]))

        _, rec = probe.run(ids, record=True)
        clamp_z, clamp_mlp = probe.downstream_clamps(rec, layer)
        comps = downstream_components(probe, layer)
        for k in (len(comps) // 2, len(comps) // 2 + 1):
            u = comps[k]
            for alpha in LAYER_DOSES:
                attr = layer_entry(run, head, alpha)
                assert attr.components == comps
                base = y(alpha, clamp_z, clamp_mlp)
                if u.kind == ATTN:
                    released = y(alpha, without(clamp_z, u.layer), clamp_mlp)
                    clamped = y(alpha, {u.layer: clamp_z[u.layer]}, None)
                else:
                    released = y(alpha, clamp_z, without(clamp_mlp, u.layer))
                    clamped = y(alpha, None, {u.layer: clamp_mlp[u.layer]})
                full = y(alpha, None, None)
                rel = record_diff(
                    "attribution middle single release vs independent Probe.run",
                    max_abs(attr.single_release[k] - (released - base)),
                )
                cla = record_diff(
                    "attribution middle single clamp vs independent Probe.run",
                    max_abs(attr.single_clamp[k] - (full - clamped)),
                )
                assert rel <= EXACT_TOL and cla <= EXACT_TOL, (u, alpha, rel, cla)
                assert max_abs(released - base) > SUM_TOL or max_abs(full - clamped) > SUM_TOL


def pass_context(probe: AttributionProbe, task: str, c: dict, means: dict, head: tuple[int, int]) -> PassContext:
    wmean = unembed_mean(probe.unembed, N_VOCAB)
    ids = c["ids"]
    _, rec = probe.run(ids, record=True)
    return PassContext(probe, task, c, ids, rec, head, means[c["key"]], 1.0, wmean)


def y_ln_of(ctx: PassContext) -> np.ndarray:
    resid, _ = ctx.probe.run(ctx.ids)
    return ctx.readout(resid + ctx.alpha * ctx.probe.head_write(ctx.rec, ctx.mean, ctx.head))


def count_runs(probe: Probe, monkeypatch: pytest.MonkeyPatch) -> list[int]:
    calls: list[int] = []
    original = probe.run

    def counted(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(probe, "run", counted)
    return calls


@torch.no_grad()
def test_reused_rows_equal_extra_passes_and_cost_is_3k(
    tiny_models: dict, tiny_data: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    c = tiny_data["ioi"]["ev"][0]
    with AttributionProbe(tiny_models[False]) as probe:
        means = mean_z(probe, tiny_data["ioi"]["mu"])
        for head in ((1, 2), (3, 0)):
            ctx = pass_context(probe, "ioi", c, means, head)
            comps = downstream_components(probe, head[0])
            y_ln = y_ln_of(ctx)
            calls = count_runs(probe, monkeypatch)
            parts = chunk_parts(ctx, comps, y_ln)
            monkeypatch.undo()
            assert len(calls) == 3 * len(comps)
            only_first_released = ctx.y(comps[1:]) - ctx.y(comps)
            only_last_clamped = ctx.y_full() - ctx.y([comps[-1]])
            assert np.array_equal(parts.single_release[0], only_first_released)
            assert np.array_equal(parts.single_clamp[-1], only_last_clamped)


def test_fails_closed_when_the_clamp_set_is_incomplete(
    tiny_models: dict, tiny_data: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    chunks = tiny_data["ioi"]["ev"][:1]
    original = attribution_module.downstream_components

    def missing_first(probe: Probe, layer: int, level: str = "layer") -> tuple[Component, ...]:
        return original(probe, layer, level)[1:]

    with AttributionProbe(tiny_models[False]) as probe:
        means = mean_z(probe, tiny_data["ioi"]["mu"])
        wmean = unembed_mean(probe.unembed, N_VOCAB)
        attribute(probe, "ioi", chunks, means, [(1, 2)], wmean)
        monkeypatch.setattr(attribution_module, "downstream_components", missing_first)
        with pytest.raises(AttributionError, match="clamp set is incomplete"):
            attribute(probe, "ioi", chunks, means, [(1, 2)], wmean)


def test_constructed_non_interacting_path_remainders(tiny_data: dict[str, Any]) -> None:
    model = tiny_gpt_neox(False)
    with torch.no_grad():
        for blk in model.gpt_neox.layers[2:]:
            for p in blk.attention.dense.parameters():
                p.zero_()
        for blk in model.gpt_neox.layers[1:3]:
            for p in blk.mlp.dense_4h_to_h.parameters():
                p.zero_()
    chunks = tiny_data["ioi"]["ev"][:1]
    with AttributionProbe(model) as probe:
        means = mean_z(probe, tiny_data["ioi"]["mu"])
        wmean = unembed_mean(probe.unembed, N_VOCAB)
        res = attribute(probe, "ioi", chunks, means, [(1, 0)], wmean, LAYER_DOSES)[0]
    for alpha, attr in res.doses.items():
        assert attr.components[-1] == Component(MLP, 3) and len(attr.components) == 5
        assert np.all(attr.single_release[:-1] == 0) and np.all(attr.single_clamp[:-1] == 0)
        assert np.array_equal(attr.telescoping[0], attr.clamped_offset)
        assert np.all(attr.telescoping[1:-1] == 0)
        assert max_abs(attr.single_release[-1]) > SUM_TOL
        assert attr.clamped_gap <= BOOKKEEPING_TOL
        rel = record_diff(
            "attribution non-interacting release remainder - clamped offset",
            max_abs(attr.release_interaction - attr.clamped_offset),
        )
        cla = record_diff(
            "attribution non-interacting clamp remainder - clamped offset",
            max_abs(attr.clamp_interaction - attr.clamped_offset),
        )
        assert rel <= EXACT_TOL and cla <= EXACT_TOL, (alpha, rel, cla)


def test_zero_dose_gives_zero_parts(tiny_models: dict, tiny_data: dict[str, Any]) -> None:
    chunks = tiny_data["ioi"]["ev"][:1]
    for model in tiny_models.values():
        with AttributionProbe(model) as probe:
            means = mean_z(probe, tiny_data["ioi"]["mu"])
            wmean = unembed_mean(probe.unembed, N_VOCAB)
            attr = attribute(probe, "ioi", chunks, means, [(1, 2)], wmean, (0.0,))[0].doses[0.0]
        arrays = (attr.r_blocks, attr.telescoping, attr.single_release, attr.single_clamp, attr.clamped_offset)
        assert max(max_abs(a) for a in arrays) <= EXACT_TOL


def test_run_sliced_rejects_layers_that_replace_or_add_touch(tiny_models: dict, tiny_data: dict[str, Any]) -> None:
    c = tiny_data["ioi"]["ev"][0]
    with AttributionProbe(tiny_models[False]) as probe:
        means = mean_z(probe, tiny_data["ioi"]["mu"])
        ids = c["ids"]
        _, rec = probe.run(ids, record=True)
        slices = {2: {0: rec.z[2][..., probe.head_slice(0)]}}
        with pytest.raises(ValueError, match="replace"):
            probe.run_sliced(ids, slices, replace={2: [1]}, mean_z=means[c["key"]])
        with pytest.raises(ValueError, match="add"):
            probe.run_sliced(ids, slices, add={2: torch.zeros_like(rec.z[2])})
        assert probe.slice_clamps == {}
        probe.run_sliced(ids, slices, replace={1: [1]}, mean_z=means[c["key"]], add={3: torch.zeros_like(rec.z[3])})


def test_slice_clamps_of_every_head_equal_layer_clamp(tiny_models: dict, tiny_data: dict[str, Any]) -> None:
    c = tiny_data["ioi"]["ev"][0]
    with AttributionProbe(tiny_models[False]) as probe:
        means = mean_z(probe, tiny_data["ioi"]["mu"])
        ids = c["ids"]
        _, rec = probe.run(ids, record=True)
        heads = [Component(ATTN, 2, h) for h in range(probe.n_heads)]
        clamps = build_clamps(probe, rec, heads)
        assert set(clamps.z) == {2} and clamps.slices == {}
        partial = build_clamps(probe, rec, heads[:2])
        assert partial.z == {} and set(partial.slices[2]) == {0, 1}
        kw: dict[str, Any] = dict(replace={0: [1]}, mean_z=means[c["key"]], alpha=1.0)
        every = {2: {h: rec.z[2][..., probe.head_slice(h)] for h in range(probe.n_heads)}}
        sliced, _ = probe.run_sliced(ids, every, **kw)
        whole, _ = probe.run(ids, clamp_z={2: rec.z[2]}, **kw)
        free, _ = probe.run(ids, **kw)
        some, _ = probe.run_sliced(ids, partial.slices, **kw)
    assert torch.equal(sliced, whole)
    assert probe.slice_clamps == {}
    assert float((free - whole).abs().max()) > 0
    assert float((some - whole).abs().max()) > 0 and float((some - free).abs().max()) > 0


def test_ln_split_matches_round17(
    source: Any, case: tuple[bool, str], tiny_models: dict, tiny_data: dict[str, Any]
) -> None:
    parallel, task = case
    model = tiny_models[parallel]
    split = tiny_data[task]
    dev = torch.device("cpu")
    with torch.no_grad():
        src = source.R.Probe(model)
        try:
            wm = src.WU[:N_VOCAB].mean(0)
            mz = source.R.mean_z_by_key(src, split["mu"], dev)
            xs, _, _ = source.R.measure(task, src, split["ev"], mz, dev, src.WU, wm, [[h] for h in SPLIT_HEADS])
        finally:
            src.close()
    with Probe(model) as probe:
        splits, reason = ln_split(
            probe, task, split["ev"], mz, SPLIT_HEADS, unembed_mean(probe.unembed, N_VOCAB), LAYER_DOSES
        )
    assert reason is None and splits is not None
    for res, x in zip(splits, xs, strict=True):
        one = res.doses[1.0]
        mu = record_diff("attribution r_ln_mu vs round17 rmu", max_abs(one.r_ln_mu - x["rmu"]))
        sg = record_diff("attribution r_ln_sigma vs round17 rsg", max_abs(one.r_ln_sigma - x["rsg"]))
        ln = record_diff("attribution r_ln vs round17 rln", max_abs(one.r_ln - x["rln"]))
        assert max(mu, sg, ln) <= EXACT_TOL, (res.head, mu, sg, ln)
        for alpha, part in res.doses.items():
            total = record_diff(
                "attribution r_ln_mu + r_ln_sigma vs r_ln", max_abs(part.r_ln_mu + part.r_ln_sigma - part.r_ln)
            )
            assert total <= EXACT_TOL, (res.head, alpha, total)
        assert max_abs(one.r_ln_mu) > 0 and max_abs(one.r_ln_sigma) > 0


class RmsFreeze:
    def __init__(self, module: torch.nn.Module) -> None:
        self.module = module

    def stats(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return (torch.sqrt(x.pow(2).mean(-1, keepdim=True) + self.module.eps),)

    def frozen(self, x: torch.Tensor, stats: tuple[torch.Tensor, ...]) -> torch.Tensor:
        return x / stats[0] * self.module.weight


def test_ln_split_without_mean_statistic(tiny_models: dict, tiny_data: dict[str, Any]) -> None:
    adapter = GPTNeoXAdapter(tiny_models[True])
    adapter.norm_freeze = RmsFreeze(adapter.final_norm)
    with Probe(adapter) as probe:
        wmean = unembed_mean(probe.unembed, N_VOCAB)
        splits, reason = ln_split(probe, "ioi", tiny_data["ioi"]["ev"], {}, [(0, 0)], wmean)
        with pytest.raises(ValueError, match="doses"):
            ln_split(probe, "ioi", tiny_data["ioi"]["ev"], {}, [(0, 0)], wmean, doses=())
    assert splits is None
    assert reason is not None and "no mean statistic" in reason


def test_rejects_bad_level_and_doses(tiny_models: dict, tiny_data: dict[str, Any]) -> None:
    chunks = tiny_data["ioi"]["ev"][:1]
    with AttributionProbe(tiny_models[True]) as probe:
        wmean = unembed_mean(probe.unembed, N_VOCAB)
        means = mean_z(probe, chunks)
        with pytest.raises(ValueError, match="level"):
            attribute(probe, "ioi", chunks, means, [(0, 0)], wmean, level="block")
        with pytest.raises(ValueError, match="doses"):
            attribute(probe, "ioi", chunks, means, [(0, 0)], wmean, doses=(-1.0,))
        with pytest.raises(ValueError, match="doses"):
            ln_split(probe, "ioi", chunks, means, [(0, 0)], wmean, doses=())
