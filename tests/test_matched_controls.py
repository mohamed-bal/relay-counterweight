from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from torch import nn

from relaycw import Probe, matched_controls, mean_z, measure, measure_controls, summarize, tiny_gpt_neox, unembed_mean
from relaycw.matched_controls import (
    D_CEILING,
    LAMBDA,
    MATCHED,
    UNIT_ROUNDOFF,
    apply_z,
    chunk_state,
    cond_limit,
    d_ceiling,
    direct_matched_z,
    distinct_repairs,
    example_blocks,
    key_strata,
    matched_specificity,
    measure_matched,
    perturbation_rows,
    readout_direction,
    repair_plan,
    repair_rows,
    rho_shuffle_null,
    row_labels,
    shuffled_passes,
    specificity_null,
    write_basis,
)
from relaycw.passes import Passes
from relaycw.readout import specificity
from relaycw.tasks import IND_POS, readout

BOOK_TOL = 1e-5
EQUIV_TOL = 1e-6
DOUBLE_EPS = 2.0**-53
D = 8
N_HEADS = 2
D_HEAD = 4
N_TOY = 512
TOY_CHUNK = 64
IO, S = 2, 1
TINY_HEADS = [(0, 0), (1, 2), (2, 3)]
TINY_CASES = [(True, "ioi"), (True, "induction_w"), (False, "ioi"), (False, "induction_w")]
ISOMETRY = "isometry"


def basis(i: int) -> torch.Tensor:
    v = torch.zeros(D)
    v[i] = 1.0
    return v


def head_columns(kind: str) -> torch.Tensor:
    if kind == ISOMETRY:
        cols = [(basis(0) + basis(1)) / math.sqrt(2), (basis(0) - basis(1)) / math.sqrt(2), basis(2), basis(3)]
    else:
        cols = [basis(0) + basis(1), basis(0) + (1 + 1e-4) * basis(1), basis(2), basis(3)]
    return torch.stack(cols, 1)


class Readback(nn.Module):
    def __init__(
        self,
        read: torch.Tensor,
        write: torch.Tensor,
        c: float,
        gate: torch.Tensor | None = None,
        previous: bool = False,
    ) -> None:
        super().__init__()
        self.register_buffer("read", read.clone())
        self.register_buffer("write", write.clone())
        self.register_buffer("gate", (gate if gate is not None else torch.zeros(D)).clone())
        self.gated = gate is not None
        self.previous = previous
        self.c = c

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = x @ self.read
        if self.gated:
            s = s * (x @ self.gate)
        if self.previous:
            s = torch.cat([torch.zeros_like(s[:, :1]), s[:, :-1]], 1)
        return -self.c * s.unsqueeze(-1) * self.write


class Silent(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(x)


class Passthrough(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class ToyLayer(nn.Module):
    def __init__(self, mlp: nn.Module) -> None:
        super().__init__()
        self.core = nn.Linear(D, N_HEADS * D_HEAD, bias=False)
        self.dense = nn.Linear(N_HEADS * D_HEAD, D, bias=False)
        self.mlp = mlp
        with torch.no_grad():
            self.core.weight.zero_()
            self.dense.weight.zero_()


class ToyModel(nn.Module):
    def __init__(
        self, embed: torch.Tensor, unembed: torch.Tensor, downstream: nn.Module, parallel: bool, columns: str
    ) -> None:
        super().__init__()
        self.config = SimpleNamespace(_attn_implementation="eager", model_type="toy")
        self.embed = nn.Embedding.from_pretrained(embed, freeze=True)
        self.layers = nn.ModuleList([ToyLayer(Silent()), ToyLayer(downstream)])
        self.final_norm = Passthrough()
        self.unembed = nn.Parameter(unembed, requires_grad=False)
        self.parallel = parallel
        with torch.no_grad():
            self.layers[0].core.weight[0, 4] = 1.0
            self.layers[0].dense.weight[:, :D_HEAD] = head_columns(columns)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.embed(ids)
        for layer in self.layers:
            attn = layer.dense(layer.core(x))
            if self.parallel:
                x = x + attn + layer.mlp(x)
            else:
                x = x + attn
                x = x + layer.mlp(x)
        return self.final_norm(x)


class IdentityFreeze:
    def __init__(self, module: nn.Module) -> None:
        self.module = module

    def stats(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return ()

    def frozen(self, x: torch.Tensor, stats: tuple[torch.Tensor, ...]) -> torch.Tensor:
        return x


class ToyAdapter:
    def __init__(self, model: ToyModel) -> None:
        self.model = model
        self.n_layers = len(model.layers)
        self.n_heads = N_HEADS
        self.d_head = D_HEAD
        self.d_model = D
        self.parallel = model.parallel
        self.final_norm = model.final_norm
        self.norm_freeze = IdentityFreeze(model.final_norm)
        self.unembed = model.unembed
        self.out_weights = [layer.dense.weight for layer in model.layers]

    def head_output(self, layer: int) -> nn.Module:
        return self.model.layers[layer].dense

    def mlp(self, layer: int) -> nn.Module:
        return self.model.layers[layer].mlp

    def mlp_hidden(self, layer: int) -> nn.Module:
        return self.model.layers[layer].mlp

    def mlp_out_weight(self, layer: int) -> torch.Tensor:
        return torch.zeros(D, D)

    def layer_module(self, layer: int) -> nn.Module:
        return self.model.layers[layer]

    def forward(self, ids: torch.Tensor) -> None:
        self.model(ids)


def toy_values(kind: str, seed: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    if kind == "gate":
        g = (rng.random(n) < 0.5).astype(np.float64)
        tau = np.where(g > 0, rng.normal(0, 2.0, n), rng.normal(0, 0.1, n))
        return tau, g
    return rng.normal(0, 1.0, n), np.zeros(n)


def toy_downstream(kind: str) -> nn.Module:
    if kind == "generic":
        return Readback(basis(0), basis(0), 0.5)
    if kind == "gate":
        return Readback(basis(1), basis(0), 0.5, gate=basis(5))
    if kind == "previous":
        return Readback(basis(1), basis(0), 0.5, previous=True)
    return Readback(basis(1), basis(0), 0.5)


def toy_setup(
    kind: str,
    parallel: bool = False,
    seed: int = 5,
    n: int = N_TOY,
    n_keys: int = 1,
    columns: str = ISOMETRY,
) -> dict[str, Any]:
    tau, gate = toy_values(kind, seed, n)
    vocab = n + 3
    embed = torch.zeros(vocab, D)
    embed[0] = basis(6)
    embed[1] = basis(7)
    embed[3:, 4] = torch.as_tensor(tau, dtype=torch.float32)
    embed[3:, 5] = torch.as_tensor(gate, dtype=torch.float32)
    unembed = torch.zeros(vocab, D)
    unembed[IO] = 2.0 * basis(0)
    model = ToyModel(embed, unembed, toy_downstream(kind), parallel, columns).float().eval()
    middle = (lambda i: 3 + i) if kind == "previous" else (lambda i: 1)
    ids = torch.stack([torch.tensor([0, middle(i), 3 + i]) for i in range(n)])
    chunk = min(TOY_CHUNK, n)
    chunks = [
        dict(
            key=(i // chunk) % n_keys,
            ids=ids[i : i + chunk],
            io=torch.full((min(chunk, n - i),), IO),
            s=torch.full((min(chunk, n - i),), S),
        )
        for i in range(0, n, chunk)
    ]
    return dict(adapter=ToyAdapter(model), chunks=chunks, gate=gate, tau=tau, wmean=torch.zeros(D))


def toy_run(setup: dict[str, Any], naive: bool = True, **kw: Any) -> tuple[list, list]:
    with Probe(setup["adapter"]) as probe:
        means = mean_z(probe, setup["chunks"])
        matched = measure_matched(probe, "ioi", setup["chunks"], means, [(0, 0)], setup["wmean"], **kw)
        controls = (
            measure_controls(probe, "ioi", setup["chunks"], means, [(0, 0)], setup["wmean"], kinds=("gauss_n",))
            if naive
            else []
        )
    return matched, controls


def control_rho(passes: list[Passes], key: str = "rho_blocks") -> float:
    return float(np.mean([summarize(p)[key] for p in passes]))


@pytest.mark.parametrize("parallel", [False, True], ids=["sequential", "parallel"])
def test_geometry_counterweight_naive_control_passes_and_repair_fails(parallel: bool) -> None:
    matched, naive = toy_run(toy_setup("geometry", parallel))
    res = matched[0]
    head = summarize(res.natural)
    assert head["rho_blocks"] == pytest.approx(-1.0, abs=1e-6)
    assert head["c_dr_blocks"] == pytest.approx(-0.5, abs=1e-5)
    s_naive = specificity(head, {"gauss_n": [summarize(p) for p in naive[0].controls["gauss_n"]]})["gauss_n"]
    s = matched_specificity(res)
    assert abs(control_rho(naive[0].controls["gauss_n"])) < 0.15
    assert s_naive < -0.85
    assert control_rho(res.controls["repair"]) == pytest.approx(-1.0, abs=1e-6)
    assert abs(s["repair"]) < 1e-6
    assert abs(control_rho(res.controls["de_match"])) < 0.15
    assert s["de_match"] < -0.85
    assert max(res.bookkeeping.values()) < BOOK_TOL
    assert res.n_distinct == 3
    assert max(res.match_ratio, res.d_ratio, res.norm_ratio) <= 1


def test_generic_counterweight_every_control_agrees_and_de_match_reproduces_r() -> None:
    matched, naive = toy_run(toy_setup("generic"))
    res = matched[0]
    head = summarize(res.natural)
    assert head["rho_blocks"] == pytest.approx(-1.0, abs=1e-6)
    assert control_rho(naive[0].controls["gauss_n"]) == pytest.approx(-1.0, abs=1e-6)
    s = matched_specificity(res)
    assert abs(s["repair"]) < 1e-6
    assert abs(s["de_match"]) < 1e-6
    scale = 1.0 + float(np.abs(res.natural.r).max())
    for p in res.controls["de_match"]:
        np.testing.assert_allclose(p.d, res.natural.d, rtol=0, atol=1e-6 * scale)
        np.testing.assert_allclose(p.r, res.natural.r, rtol=0, atol=1e-6 * scale)


def test_gated_counterweight_repair_detects_pairing_and_strata_preserve_it() -> None:
    setup = toy_setup("gate")
    pooled, _ = toy_run(setup, naive=False, kinds=("repair",))
    stratified, _ = toy_run(setup, naive=False, kinds=("repair",), strata=[int(g) for g in setup["gate"]])
    head = summarize(pooled[0].natural)
    assert head["rho_blocks"] < -0.99
    s_pooled = matched_specificity(pooled[0])["repair"]
    s_strat = matched_specificity(stratified[0])["repair"]
    assert -0.45 < s_pooled < -0.15
    assert abs(s_strat) < 0.05
    np.testing.assert_array_equal(stratified[0].natural.d, pooled[0].natural.d)


def test_scopes_differ_when_the_head_writes_at_unread_positions() -> None:
    setup = toy_setup("previous")
    readout_scope, _ = toy_run(setup, naive=False, kinds=("de_match",), scope="readout")
    all_scope, _ = toy_run(setup, naive=False, kinds=("de_match",), scope="all")
    nat = readout_scope[0].natural
    assert summarize(nat)["rho_blocks"] == pytest.approx(-1.0, abs=1e-6)
    s_read = matched_specificity(readout_scope[0])["de_match"]
    s_all = matched_specificity(all_scope[0])["de_match"]
    assert abs(s_read) < 1e-6
    assert s_all < -0.85
    scale = 1.0 + float(np.abs(nat.r).max())
    for p in readout_scope[0].controls["de_match"]:
        np.testing.assert_allclose(p.r, nat.r, rtol=0, atol=1e-6 * scale)
    for res in (readout_scope[0], all_scope[0]):
        assert max(res.match_ratio, res.d_ratio, res.norm_ratio) <= 1
        assert max(res.bookkeeping.values()) < BOOK_TOL


def test_toy_readout_direction_is_the_unembed_difference_at_the_last_position() -> None:
    setup = toy_setup("geometry")
    c = setup["chunks"][0]
    with Probe(setup["adapter"]) as probe:
        resid, _ = probe.run(c["ids"], record=True)
        a = readout_direction(probe, "ioi", c, resid, probe.stats(resid), setup["wmean"])
    expected = torch.zeros_like(a)
    expected[:, -1] = 2.0 * basis(0)
    assert torch.equal(a, expected)


@pytest.mark.parametrize("task", ["ioi", "induction_w"])
def test_readout_direction_matches_frozen_layernorm_formula(task: str, tiny_data: dict[str, Any]) -> None:
    model = tiny_gpt_neox(True)
    c = tiny_data[task]["ev"][0]
    with Probe(model) as probe, torch.no_grad():
        wmean = unembed_mean(probe.unembed, 256)
        resid, _ = probe.run(c["ids"], record=True)
        stats = probe.stats(resid)
        a = readout_direction(probe, task, c, resid, stats, wmean)
        gamma = probe.final_norm.weight
        _, sd = stats
        expected = torch.zeros_like(resid)
        if task == "ioi":
            v = probe.unembed[c["io"]] - probe.unembed[c["s"]]
            expected[:, -1] = gamma * v / sd[:, -1]
        else:
            pos = torch.as_tensor(IND_POS)
            v = probe.unembed[c["ids"][:, pos + 1]] - wmean
            expected[:, pos] = gamma * v / sd[:, pos]
        torch.testing.assert_close(a, expected, rtol=1e-5, atol=1e-7)
        write = torch.randn(resid.shape, generator=torch.Generator().manual_seed(3))
        y0 = readout(task, c, probe.ln_frozen(resid, stats), probe.unembed, wmean)
        y1 = readout(task, c, probe.ln_frozen(resid + write, stats), probe.unembed, wmean)
        linear = (write * a).sum(-1)
        rows = linear[:, -1] if task == "ioi" else linear[:, torch.as_tensor(IND_POS)].reshape(-1)
        scale = 1.0 + float(y0.abs().max())
        assert float((y1 - y0 - rows).abs().max()) < 1e-5 * scale


@pytest.fixture(
    scope="module", params=TINY_CASES, ids=[f"{'parallel' if p else 'sequential'}-{t}" for p, t in TINY_CASES]
)
def tiny_matched(request: pytest.FixtureRequest, tiny_data: dict[str, Any]) -> dict[str, Any]:
    parallel, task = request.param
    model = tiny_gpt_neox(parallel)
    split = tiny_data[task]
    chunks = split["ev"][:4]
    with Probe(model) as probe:
        means = mean_z(probe, split["mu"])
        wmean = unembed_mean(probe.unembed, 256)
        matched = measure_matched(probe, task, chunks, means, TINY_HEADS, wmean, draws=2)
        half = measure_matched(probe, task, chunks, means, TINY_HEADS, wmean, draws=1, alpha=0.5)
        reference = measure(probe, task, chunks, means, TINY_HEADS, wmean, doses=(0.5, 1.0))
    return dict(task=task, matched=matched, half=half, reference=reference, chunks=chunks)


def test_bookkeeping_holds_for_every_matched_control(tiny_matched: dict[str, Any]) -> None:
    for res in tiny_matched["matched"] + tiny_matched["half"]:
        assert set(res.bookkeeping) == {"natural", *MATCHED}
        assert max(res.bookkeeping.values()) < BOOK_TOL, res.bookkeeping


def test_natural_passes_equal_mean_ablation_at_both_doses(tiny_matched: dict[str, Any]) -> None:
    for key, alpha in (("matched", 1.0), ("half", 0.5)):
        for res, ref in zip(tiny_matched[key], tiny_matched["reference"], strict=True):
            p, q = res.natural, ref.passes[alpha]
            for name in ("d", "r", "r_ln", "r_blocks", "y_clean"):
                np.testing.assert_array_equal(getattr(p, name), getattr(q, name))


def test_de_match_reproduces_d_within_its_fp32_tolerance_and_changes_the_rest(tiny_matched: dict[str, Any]) -> None:
    for res in tiny_matched["matched"] + tiny_matched["half"]:
        assert 0 < res.match_ratio <= 1
        assert 0 < res.d_ratio <= 1
        assert 0 < res.norm_ratio <= 1
        assert res.cond <= cond_limit(64)
        scale = 1.0 + float(np.abs(res.natural.y_clean).max())
        ceiling = D_CEILING * scale
        assert res.d_error <= ceiling
        for p in res.controls["de_match"]:
            assert float(np.abs(p.d - res.natural.d).max()) <= ceiling
            assert float(np.abs(p.r - res.natural.r).max()) > 1e-2 * scale


def test_measured_d_tolerance_is_capped_by_the_old_bound(
    monkeypatch: pytest.MonkeyPatch, tiny_data: dict[str, Any]
) -> None:
    assert d_ceiling(torch.tensor([4.0, -6.0])) == pytest.approx(D_CEILING * 7.0)
    model = tiny_gpt_neox(True)
    split = tiny_data["ioi"]
    monkeypatch.setattr(matched_controls, "D_CEILING", 1e-30)
    with Probe(model) as probe:
        means = mean_z(probe, split["mu"])
        wmean = unembed_mean(probe.unembed, 256)
        with pytest.raises(matched_controls.MatchError, match=r"head \(1, 2\): d check failed: ratio"):
            measure_matched(probe, "ioi", split["ev"][:1], means, [(1, 2)], wmean, kinds=("de_match",), draws=1)


def test_de_match_fails_closed_when_its_tolerance_is_exceeded(
    monkeypatch: pytest.MonkeyPatch, tiny_data: dict[str, Any]
) -> None:
    model = tiny_gpt_neox(True)
    split = tiny_data["ioi"]
    monkeypatch.setattr(matched_controls, "UNIT_ROUNDOFF", 1e-30)
    with Probe(model) as probe:
        means = mean_z(probe, split["mu"])
        wmean = unembed_mean(probe.unembed, 256)
        with pytest.raises(matched_controls.MatchError, match=r"head \(1, 2\): write check failed: ratio"):
            measure_matched(probe, "ioi", split["ev"][:1], means, [(1, 2)], wmean, kinds=("de_match",), draws=1)


def test_direct_matched_z_keeps_readout_part_and_redraws_orthogonal_part(tiny_data: dict[str, Any]) -> None:
    model = tiny_gpt_neox(False)
    c = tiny_data["induction_w"]["ev"][0]
    layer, h = 1, 2
    with Probe(model) as probe, torch.no_grad():
        means = mean_z(probe, tiny_data["induction_w"]["mu"])
        wmean = unembed_mean(probe.unembed, 256)
        resid, rec = probe.run(c["ids"], record=True)
        a = readout_direction(probe, "induction_w", c, resid, probe.stats(resid), wmean).double()
        s = probe.head_slice(h)
        w = probe.out_weights[layer][:, s].detach()
        e = means[c["key"]][layer][..., s] - rec.z[layer][..., s]
        wb = write_basis(w)
        u = direct_matched_z(e, wb, a, torch.Generator().manual_seed(11), scope="all")
        u_readout = direct_matched_z(e, wb, a, torch.Generator().manual_seed(11), scope="readout")
    wd = w.double()
    old, new, kept = e.double() @ wd.T, u.double() @ wd.T, u_readout.double() @ wd.T
    q, _ = torch.linalg.qr(wd)
    a_w = a @ q @ q.T
    unit = a_w / a_w.norm(dim=-1, keepdim=True).clamp_min(1e-300)
    reads = a.norm(dim=-1) > 0

    def orthogonal(x: torch.Tensor) -> torch.Tensor:
        return x - (x * unit).sum(-1, keepdim=True) * unit

    bound = (wb.cond * UNIT_ROUNDOFF + D_HEAD * 16 * DOUBLE_EPS) * old.norm(dim=-1)
    for x in (new, kept):
        assert bool(((((x - old) * a).sum(-1)).abs() <= bound * a.norm(dim=-1)).all())
        assert bool(((x.norm(dim=-1) - old.norm(dim=-1)).abs() <= bound).all())
        assert bool(((x - x @ q @ q.T).norm(dim=-1) <= bound).all())
    o_old, o_new = orthogonal(old), orthogonal(new)
    cos = (o_old * o_new).sum(-1) / (o_old.norm(dim=-1) * o_new.norm(dim=-1)).clamp_min(1e-300)
    assert float(cos[reads].abs().mean()) < 0.3
    assert float(cos[~reads].abs().mean()) < 0.3
    assert bool(((kept[~reads] - old[~reads]).norm(dim=-1) <= bound[~reads]).all())
    assert float((kept[reads] - new[reads]).abs().max()) == 0.0


def test_write_basis_rejects_ill_conditioned_and_wide_heads() -> None:
    assert write_basis(head_columns(ISOMETRY)).cond == pytest.approx(1.0, abs=4 * UNIT_ROUNDOFF)
    exact = torch.linalg.qr(torch.randn(D, D_HEAD, dtype=torch.float64, generator=torch.Generator().manual_seed(0)))[0]
    assert write_basis(exact).cond == pytest.approx(1.0, abs=64 * DOUBLE_EPS)
    with pytest.raises(ValueError, match="condition number"):
        write_basis(head_columns("ill"))
    with pytest.raises(ValueError, match="condition number"):
        write_basis(torch.cat([head_columns(ISOMETRY)[:, :3], torch.zeros(D, 1)], 1))
    with pytest.raises(ValueError, match="exceeds d_model"):
        write_basis(torch.randn(4, 6))
    assert cond_limit(D) == pytest.approx(LAMBDA * math.sqrt(D + 4))
    setup = toy_setup("geometry", n=64, columns="ill")
    with pytest.raises(ValueError, match="condition number"):
        toy_run(setup, naive=False, kinds=("de_match",))
    matched, _ = toy_run(setup, naive=False, kinds=("repair",))
    assert matched[0].n_distinct == 3


def test_one_bad_head_is_named_with_a_remedy() -> None:
    setup = toy_setup("geometry", n=64)
    with Probe(setup["adapter"]) as probe:
        means = mean_z(probe, setup["chunks"])
        args = (probe, "ioi", setup["chunks"], means, [(0, 0), (0, 1)], setup["wmean"])
        with pytest.raises(ValueError, match=r"^head \(0, 1\): .*condition number.*kinds=\('repair',\)"):
            measure_matched(*args, kinds=("de_match",))
        matched = measure_matched(*args, kinds=("repair",), draws=1)
    assert [r.head for r in matched] == [(0, 0), (0, 1)]


def test_rejection_path_stops_at_the_number_of_distinct_repairs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(matched_controls, "ENUMERATE_LIMIT", 0)
    for strata, expected in (([0, 0, 0], 2), ([0, 0, 1, 1], 1), ([0, 0, 0, 1, 1, 1], 4)):
        plans = repair_plan(strata, draws=10, seed=2)
        assert len(plans) == expected
        assert len({p.tobytes() for p in plans}) == expected


def test_repair_keeps_the_multiset_of_rows_in_each_stratum(tiny_data: dict[str, Any]) -> None:
    model = tiny_gpt_neox(True)
    chunks = tiny_data["ioi"]["ev"]
    with Probe(model) as probe:
        means = mean_z(probe, tiny_data["ioi"]["mu"])
        rows = perturbation_rows(probe, chunks, means, [(1, 2)])[0]
    keys = key_strata(chunks)
    strata = [(k, i % 3) for i, k in enumerate(keys)]
    flat_before = [r for t in rows for r in t]
    plans = repair_plan(strata, draws=3, seed=99)
    assert len({p.tobytes() for p in plans}) == 3
    for source in plans:
        after = repair_rows(rows, strata, source)
        flat_after = [r for t in after for r in t]
        assert [t.shape for t in after] == [t.shape for t in rows]
        assert np.all(source != np.arange(len(strata)))
        for label in set(strata):
            members = [i for i, s in enumerate(strata) if s == label]
            assert all(strata[source[i]] == label for i in members)
            before = sorted(flat_before[i].numpy().tobytes() for i in members)
            got = sorted(flat_after[i].numpy().tobytes() for i in members)
            assert before == got
        moved = sum(not torch.equal(flat_after[i], flat_before[i]) for i in range(len(strata)))
        assert moved == len(strata)


def test_repair_draws_are_distinct_and_capped_by_the_number_of_derangements() -> None:
    pairs = [i // 2 for i in range(8)]
    triples = [i // 3 for i in range(3)]
    mixed = [0, 0, 0, 1, 1]
    two_triples = [i // 3 for i in range(6)]
    assert distinct_repairs(pairs) == 1
    assert distinct_repairs(triples) == 2
    assert distinct_repairs(mixed) == 2
    assert distinct_repairs(two_triples) == 4
    for strata, draws, expected in ((pairs, 3, 1), (triples, 3, 2), (mixed, 5, 2), (two_triples, 3, 3)):
        plans = repair_plan(strata, draws=draws, seed=1)
        assert len(plans) == expected
        assert len({p.tobytes() for p in plans}) == expected
        for p in plans:
            assert np.all(p != np.arange(len(strata)))
            assert sorted(p.tolist()) == list(range(len(strata)))
    assert len(repair_plan(two_triples, draws=10, seed=1)) == 4


def test_measure_matched_uses_only_distinct_repairs() -> None:
    for strata, expected in (([i // 2 for i in range(12)], 1), ([i // 3 for i in range(12)], 3)):
        setup = toy_setup("geometry", n=12)
        matched, _ = toy_run(setup, naive=False, kinds=("repair",), strata=strata)
        res = matched[0]
        assert res.n_distinct == expected
        assert len(res.controls["repair"]) == expected
        assert len(res.sources) == expected
        keys = {p.d.tobytes() for p in res.controls["repair"]}
        assert len(keys) == expected


def test_singleton_strata_fail_closed() -> None:
    with pytest.raises(ValueError, match=r"strata \[1\].*merge"):
        repair_plan([0, 0, 1, 2, 2, 2])
    setup = toy_setup("geometry", n=12)
    with pytest.raises(ValueError, match="merge"):
        toy_run(setup, naive=False, kinds=("repair",), strata=[0] * 11 + [1])


def test_repair_strata_can_span_chunk_keys() -> None:
    setup = toy_setup("geometry", n=256, n_keys=2)
    keys = key_strata(setup["chunks"])
    assert len(set(keys)) == 2
    with Probe(setup["adapter"]) as probe:
        means = mean_z(probe, setup["chunks"])
        rows = perturbation_rows(probe, setup["chunks"], means, [(0, 0)])[0]
    strata = [0] * len(keys)
    source = repair_plan(strata, draws=1, seed=3)[0]
    assert any(keys[source[i]] != keys[i] for i in range(len(keys)))
    after = repair_rows(rows, strata, source)
    flat_before = sorted(r.numpy().tobytes() for t in rows for r in t)
    flat_after = sorted(r.numpy().tobytes() for t in after for r in t)
    assert flat_before == flat_after
    matched, _ = toy_run(setup, naive=False, kinds=("repair",), strata=strata, draws=2)
    assert matched[0].n_distinct == 2
    assert max(matched[0].bookkeeping.values()) < BOOK_TOL
    assert control_rho(matched[0].controls["repair"]) == pytest.approx(-1.0, abs=1e-6)


def test_repair_rows_match_an_independent_single_example_run(tiny_data: dict[str, Any]) -> None:
    model = tiny_gpt_neox(False)
    task = "ioi"
    split = tiny_data[task]
    chunks = split["ev"][:2]
    head = (1, 2)
    alpha = 0.5
    with Probe(model) as probe, torch.no_grad():
        means = mean_z(probe, split["mu"])
        wmean = unembed_mean(probe.unembed, 256)
        res = measure_matched(probe, task, chunks, means, [head], wmean, kinds=("repair",), draws=1, alpha=alpha)[0]
        where = [(ci, b) for ci, c in enumerate(chunks) for b in range(c["ids"].shape[0])]
        p = res.controls["repair"][0]
        for i in (0, 5, len(where) - 1):
            src_ci, src_b = where[int(res.sources[0][i])]
            src = chunks[src_ci]
            _, rec = probe.run(src["ids"][src_b : src_b + 1], record=True)
            s = probe.head_slice(head[1])
            e_src = means[src["key"]][head[0]][..., s] - rec.z[head[0]][..., s]
            ci, b = where[i]
            one = {k: (v[b : b + 1] if k in ("ids", "io", "s") else v) for k, v in chunks[ci].items()}
            state = chunk_state(probe, task, one, wmean)
            out = apply_z(state, head, alpha * e_src)
            y_clean = float(state.y_clean[0])
            assert abs(float(out.y_frozen[0]) - y_clean - p.d[i]) <= EQUIV_TOL
            assert abs(float(out.y_full[0] - out.y_frozen[0]) - p.r[i]) <= EQUIV_TOL
            assert abs(float(out.y_full[0] - out.y_ln[0]) - p.r_blocks[i]) <= EQUIV_TOL


def test_alpha_scales_toy_controls_linearly() -> None:
    setup = toy_setup("geometry", n=128)
    full, _ = toy_run(setup, naive=False, draws=2)
    half, _ = toy_run(setup, naive=False, draws=2, alpha=0.5)
    for kind in MATCHED:
        for a, b in zip(full[0].controls[kind], half[0].controls[kind], strict=True):
            scale = 1e-6 * (1.0 + float(np.abs(a.d).max()))
            np.testing.assert_allclose(0.5 * a.d, b.d, rtol=0, atol=scale)
            np.testing.assert_allclose(0.5 * a.r, b.r, rtol=0, atol=scale)


def independent_passes(n: int, seed: int, coupling_to_d: float = 0.0, labels: np.ndarray | None = None) -> Passes:
    rng = np.random.default_rng(seed)
    shift = np.zeros(n) if labels is None else 3.0 * labels.astype(np.float64)
    d = rng.normal(size=n) + shift
    r = rng.normal(size=n) + coupling_to_d * d + shift
    return Passes(d=d, r=r, r_ln=0.25 * r, r_blocks=0.75 * r, y_clean=rng.normal(size=n))


def binomial_interval(n: int, p: float, level: float = 0.999) -> tuple[int, int]:
    pmf = [math.comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(n + 1)]
    tail = (1 - level) / 2
    lo = next(k for k in range(n + 1) if sum(pmf[: k + 1]) > tail)
    hi = next(k for k in range(n, -1, -1) if sum(pmf[k:]) > tail)
    return lo, hi


def test_rho_null_of_an_independent_pair_centres_on_zero() -> None:
    p = independent_passes(2000, 1)
    strata = np.arange(2000) % 4
    out = rho_shuffle_null(p, strata, blocks=None, n_perm=500, seed=2)
    assert out.null.shape == (500,)
    assert abs(out.centre) < 0.005
    assert 0.015 < float(out.null.std()) < 0.030
    assert out.specificity == pytest.approx(out.rho - out.centre)


def test_rho_null_rejection_rate_is_nominal_over_many_data_seeds() -> None:
    n_seeds, n_perm = 400, 99
    rejections = 0
    for seed in range(n_seeds):
        p = independent_passes(100, 1000 + seed)
        out = rho_shuffle_null(p, np.arange(100) % 2, blocks=None, n_perm=n_perm, seed=seed)
        rejections += out.p_value <= 0.05
    lo, hi = binomial_interval(n_seeds, 0.05)
    assert lo <= rejections <= hi, (rejections, lo, hi)


def block_correlated_passes(n_blocks: int, size: int, seed: int) -> Passes:
    rng = np.random.default_rng(seed)
    d = np.repeat(rng.normal(size=n_blocks), size) + 0.3 * rng.normal(size=n_blocks * size)
    r = np.repeat(rng.normal(size=n_blocks), size) + 0.3 * rng.normal(size=n_blocks * size)
    return Passes(d=d, r=r, r_ln=0 * r, r_blocks=r, y_clean=np.zeros_like(d))


def block_rejection_rates(n_seeds: int, n_perm: int) -> tuple[int, int]:
    n_blocks, size = 30, 8
    blocks = np.repeat(np.arange(n_blocks), size)
    strata = np.zeros(n_blocks * size)
    blocked = rows = 0
    for seed in range(n_seeds):
        p = block_correlated_passes(n_blocks, size, 7000 + seed)
        blocked += rho_shuffle_null(p, strata, blocks=blocks, n_perm=n_perm, seed=seed).p_value <= 0.05
        rows += rho_shuffle_null(p, strata, blocks=None, n_perm=n_perm, seed=seed).p_value <= 0.05
    return blocked, rows


def test_rho_null_with_blocks_keeps_its_level_under_within_block_correlation() -> None:
    n_seeds = 300
    blocked, _ = block_rejection_rates(n_seeds, 99)
    lo, hi = binomial_interval(n_seeds, 0.05)
    assert lo <= blocked <= hi, (blocked, lo, hi)


def test_rho_null_flags_a_real_coupling() -> None:
    p = independent_passes(2000, 3, coupling_to_d=-2.0)
    out = rho_shuffle_null(p, np.zeros(2000), blocks=None, n_perm=200, seed=2)
    assert out.rho < -0.85
    assert abs(out.centre) < 0.01
    assert out.p_value == pytest.approx(1 / 201)


def test_within_stratum_rho_null_absorbs_a_between_stratum_confound() -> None:
    labels = np.arange(3000) % 3
    p = independent_passes(3000, 7, labels=labels)
    within = rho_shuffle_null(p, labels, blocks=None, n_perm=300, seed=5)
    pooled = rho_shuffle_null(p, np.zeros(3000), blocks=None, n_perm=300, seed=5)
    assert within.rho > 0.8
    assert abs(within.specificity) < 0.02
    assert abs(pooled.centre) < 0.01
    assert pooled.specificity > 0.8


def test_blocks_is_a_required_keyword() -> None:
    p = independent_passes(10, 0)
    with pytest.raises(TypeError):
        rho_shuffle_null(p, np.zeros(10))
    with pytest.raises(TypeError):
        shuffled_passes(p, np.zeros(10))
    with pytest.raises(TypeError):
        specificity_null(p, [p])


def test_shuffled_passes_permute_responses_within_strata_and_keep_blocks() -> None:
    task = "induction_w"
    n_examples = 12
    labels = row_labels(task, [i % 2 for i in range(n_examples)])
    blocks = example_blocks(task, n_examples)
    n = len(labels)
    p = independent_passes(n, 9)
    for q in shuffled_passes(p, labels, blocks=blocks, draws=3, seed=1):
        np.testing.assert_array_equal(q.d, p.d)
        np.testing.assert_array_equal(q.y_clean, p.y_clean)
        np.testing.assert_allclose(q.r_ln + q.r_blocks, q.r, rtol=0, atol=1e-12)
        for label in (0, 1):
            m = labels == label
            np.testing.assert_array_equal(np.sort(q.r[m]), np.sort(p.r[m]))
        for b in range(n_examples):
            rows = np.flatnonzero(blocks == b)
            src = [int(np.flatnonzero(p.r == v)[0]) for v in q.r[rows]]
            assert len({blocks[k] for k in src}) == 1
            assert np.all(np.diff(src) == 1)
    with pytest.raises(ValueError, match="different sizes"):
        shuffled_passes(p, np.zeros(n), blocks=np.r_[np.zeros(5), np.ones(n - 5)])
    with pytest.raises(ValueError, match="spans"):
        shuffled_passes(p, labels, blocks=np.zeros(n))


def exchangeable_set(n: int, k: int, seed: int, head_coupling: float = -0.5) -> tuple[Passes, list[Passes]]:
    rng = np.random.default_rng(seed)
    y = rng.normal(size=n)

    def one(c: float) -> Passes:
        d = rng.normal(size=n)
        r = c * d + rng.normal(size=n)
        return Passes(d=d, r=r, r_ln=0 * r, r_blocks=r, y_clean=y)

    return one(head_coupling), [one(-0.5) for _ in range(k)]


def test_specificity_null_rejection_rate_is_nominal_under_exchangeability() -> None:
    n_seeds, n_perm = 300, 99
    rejections = 0
    for seed in range(n_seeds):
        head, controls = exchangeable_set(100, 3, 5000 + seed)
        out = specificity_null(head, controls, blocks=None, n_perm=n_perm, seed=seed)
        rejections += out.p_value <= 0.05
    lo, hi = binomial_interval(n_seeds, 0.05)
    assert lo <= rejections <= hi, (rejections, lo, hi)


def test_specificity_null_detects_a_specific_head_and_swaps_whole_blocks() -> None:
    head, controls = exchangeable_set(400, 3, 1, head_coupling=-5.0)
    out = specificity_null(head, controls, blocks=None, n_perm=200, seed=4)
    assert out.s < -0.4
    assert out.p_value == pytest.approx(1 / 201)
    assert abs(float(out.null.mean())) < 0.05
    blocks = np.repeat(np.arange(100), 4)
    blocked = specificity_null(head, controls, blocks=blocks, n_perm=200, seed=4)
    assert blocked.s == out.s
    assert blocked.p_value == pytest.approx(1 / 201)
    res_like = SimpleNamespace(natural=head, controls={"x": controls})
    assert matched_specificity(res_like)["x"] == pytest.approx(out.s, abs=1e-12)
    with pytest.raises(ValueError, match="same rows"):
        specificity_null(
            head,
            [
                Passes(
                    d=head.d[:-1],
                    r=head.r[:-1],
                    r_ln=head.r_ln[:-1],
                    r_blocks=head.r_blocks[:-1],
                    y_clean=head.y_clean[:-1],
                )
            ],
            blocks=None,
        )
    with pytest.raises(ValueError, match="at least one"):
        specificity_null(head, [], blocks=None)


def test_seeded_determinism() -> None:
    setup = toy_setup("geometry", n=128)
    first, _ = toy_run(setup, naive=False, draws=2)
    second, _ = toy_run(setup, naive=False, draws=2)
    other, _ = toy_run(setup, naive=False, draws=2, seed=77)
    for kind in MATCHED:
        for a, b, c in zip(first[0].controls[kind], second[0].controls[kind], other[0].controls[kind], strict=True):
            np.testing.assert_array_equal(a.d, b.d)
            np.testing.assert_array_equal(a.r, b.r)
            assert not np.array_equal(a.r, c.r)
    p = independent_passes(500, 4)
    z = np.zeros(500)
    np.testing.assert_array_equal(
        rho_shuffle_null(p, z, blocks=None, n_perm=50, seed=8).null,
        rho_shuffle_null(p, z, blocks=None, n_perm=50, seed=8).null,
    )
    assert not np.array_equal(
        rho_shuffle_null(p, z, blocks=None, n_perm=50, seed=8).null,
        rho_shuffle_null(p, z, blocks=None, n_perm=50, seed=9).null,
    )
    head, controls = exchangeable_set(100, 2, 3)
    np.testing.assert_array_equal(
        specificity_null(head, controls, blocks=None, n_perm=20, seed=1).null,
        specificity_null(head, controls, blocks=None, n_perm=20, seed=1).null,
    )


def test_invalid_arguments_are_rejected() -> None:
    setup = toy_setup("geometry", n=64)
    with Probe(setup["adapter"]) as probe:
        means = mean_z(probe, setup["chunks"])
        args = (probe, "ioi", setup["chunks"], means, [(0, 0)], setup["wmean"])
        with pytest.raises(ValueError, match="unknown matched"):
            measure_matched(*args, kinds=("rot_n",))
        with pytest.raises(ValueError, match="scope"):
            measure_matched(*args, scope="everywhere")
        with pytest.raises(ValueError, match="labels"):
            measure_matched(*args, kinds=("repair",), strata=[0, 1])
        with pytest.raises(ValueError, match="only applies"):
            measure_matched(*args, kinds=("de_match",), strata=[0] * 64)
    p = independent_passes(10, 0)
    with pytest.raises(ValueError, match="unknown key"):
        rho_shuffle_null(p, np.zeros(10), blocks=None, key="d")
    with pytest.raises(ValueError, match="labels"):
        rho_shuffle_null(p, np.zeros(9), blocks=None)
