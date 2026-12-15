from __future__ import annotations

import math
from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import torch

from relaycw.controls import K_DRAWS, SEED, generator, natural_perturbation
from relaycw.models import NormStats
from relaycw.passes import Passes, append_parts, collect, empty_parts
from relaycw.probe import Head, MeanZ, Probe, Record
from relaycw.readout import corr
from relaycw.tasks import IND_POS, Chunk, readout

MATCHED = ("repair", "de_match")
SCOPES = ("readout", "all")
RESPONSE_OF = {"rho": "r", "rho_ln": "r_ln", "rho_blocks": "r_blocks"}
REPAIR_TAG = 7
DE_TAG = 8
NULL_TAG = 9
SWAP_TAG = 10
CENTRE_TAG = 11
N_PERM = 1000
ENUMERATE_LIMIT = 100_000
UNIT_ROUNDOFF = 2.0**-24
LAMBDA = 6.0
D_CEILING = 1e-5


class MatchError(RuntimeError):
    pass


@dataclass(frozen=True)
class MatchedResult:
    head: Head
    natural: Passes
    controls: dict[str, list[Passes]]
    bookkeeping: dict[str, float]
    match_error: float
    match_ratio: float
    d_error: float
    d_ratio: float
    norm_error: float
    norm_ratio: float
    cond: float
    n_distinct: int
    sources: tuple[np.ndarray, ...]


@dataclass(frozen=True)
class RhoNull:
    rho: float
    null: np.ndarray
    centre: float
    p_value: float
    specificity: float


@dataclass(frozen=True)
class SpecificityNull:
    s: float
    null: np.ndarray
    p_value: float


@dataclass(frozen=True)
class WriteBasis:
    q: torch.Tensor
    r: torch.Tensor
    cond: float


@dataclass(frozen=True)
class ChunkState:
    probe: Probe
    task: str
    chunk: Chunk
    ids: torch.Tensor
    resid: torch.Tensor
    rec: Record
    stats: NormStats
    y_clean: torch.Tensor
    wmean: torch.Tensor


@dataclass(frozen=True)
class Outcome:
    y_frozen: torch.Tensor
    y_ln: torch.Tensor
    y_full: torch.Tensor
    write: torch.Tensor
    bookkeeping: float


def rng_for(seed: int, *key: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([int(seed)] + [int(k) for k in key]))


def example_index(chunks: Sequence[Chunk]) -> list[tuple[int, int]]:
    return [(ci, b) for ci, c in enumerate(chunks) for b in range(c["ids"].shape[0])]


def chunk_starts(chunks: Sequence[Chunk]) -> list[int]:
    sizes = [int(c["ids"].shape[0]) for c in chunks]
    return [int(s) for s in np.concatenate([[0], np.cumsum(sizes)[:-1]])] if sizes else []


def key_strata(chunks: Sequence[Chunk]) -> list[Hashable]:
    return [c["key"] for c in chunks for _ in range(c["ids"].shape[0])]


def rows_per_example(task: str) -> int:
    return len(IND_POS) if task.startswith("induction") else 1


def row_labels(task: str, labels: Sequence[Hashable]) -> np.ndarray:
    out = np.empty(len(labels), dtype=object)
    out[:] = list(labels)
    return np.repeat(out, rows_per_example(task))


def example_blocks(task: str, n_examples: int) -> np.ndarray:
    return np.repeat(np.arange(n_examples), rows_per_example(task))


def read_positions(t: torch.Tensor) -> torch.Tensor:
    return torch.as_tensor(IND_POS, device=t.device)


def read_rows(task: str, t: torch.Tensor) -> torch.Tensor:
    if task.startswith("induction"):
        return t[:, read_positions(t)].reshape(-1)
    return t[:, -1]


def group_members(labels: Iterable[Hashable]) -> dict[Hashable, list[int]]:
    groups: dict[Hashable, list[int]] = {}
    for idx, label in enumerate(labels):
        groups.setdefault(label, []).append(idx)
    return groups


def check_strata(rows: Sequence[torch.Tensor], strata: Sequence[Hashable]) -> None:
    where = [(ci, b) for ci, t in enumerate(rows) for b in range(t.shape[0])]
    if len(strata) != len(where):
        raise ValueError(f"strata has {len(strata)} labels for {len(where)} examples")
    for label, members in group_members(strata).items():
        shapes = {tuple(rows[where[m][0]].shape[1:]) for m in members}
        if len(shapes) > 1:
            raise ValueError(f"stratum {label!r} mixes perturbation rows of shapes {sorted(shapes)}")


def require_pairs(groups: Mapping[Hashable, list[int]]) -> None:
    lonely = [label for label, members in groups.items() if len(members) < 2]
    if lonely:
        raise ValueError(
            f"strata {lonely!r} hold a single example, which can only be paired with its own perturbation; "
            "merge them into larger strata"
        )


def lehmer(items: Sequence[int], index: int) -> list[int]:
    pool = list(items)
    out = []
    for k in range(len(pool), 0, -1):
        q, index = divmod(index, math.factorial(k - 1))
        out.append(pool.pop(q))
    return out


def cycle_order(members: Sequence[int], index: int) -> list[int]:
    return [members[0]] + lehmer(members[1:], index)


def assign_cycle(source: np.ndarray, order: Sequence[int]) -> None:
    source[np.asarray(order)] = np.roll(np.asarray(order), -1)


def indexed_plan(groups: Mapping[Hashable, list[int]], counts: Sequence[int], index: int, n: int) -> np.ndarray:
    source = np.arange(n)
    for members, count in zip(groups.values(), counts, strict=True):
        index, digit = divmod(index, count)
        assign_cycle(source, cycle_order(members, digit))
    return source


def random_plan(groups: Mapping[Hashable, list[int]], n: int, rng: np.random.Generator) -> np.ndarray:
    source = np.arange(n)
    for members in groups.values():
        assign_cycle(source, [members[q] for q in rng.permutation(len(members))])
    return source


def distinct_repairs(strata: Sequence[Hashable]) -> int:
    return math.prod(math.factorial(len(m) - 1) for m in group_members(strata).values())


def repair_plan(strata: Sequence[Hashable], draws: int = K_DRAWS, seed: int = SEED) -> list[np.ndarray]:
    if draws < 1:
        raise ValueError(f"draws must be >= 1, got {draws}")
    groups = group_members(strata)
    require_pairs(groups)
    counts = [math.factorial(len(m) - 1) for m in groups.values()]
    total = math.prod(counts)
    rng = rng_for(seed, REPAIR_TAG)
    n = len(strata)
    if total <= ENUMERATE_LIMIT:
        picks = range(total) if total <= draws else rng.permutation(total)[:draws]
        return [indexed_plan(groups, counts, int(k), n) for k in picks]
    plans: list[np.ndarray] = []
    seen: set[bytes] = set()
    while len(plans) < min(draws, total):
        plan = random_plan(groups, n, rng)
        if plan.tobytes() not in seen:
            seen.add(plan.tobytes())
            plans.append(plan)
    return plans


def gather_rows(
    rows: Sequence[torch.Tensor], where: Sequence[tuple[int, int]], source: np.ndarray, start: int, size: int
) -> torch.Tensor:
    picks = [where[int(source[g])] for g in range(start, start + size)]
    return torch.stack([rows[ci][b] for ci, b in picks])


def repair_rows(rows: Sequence[torch.Tensor], strata: Sequence[Hashable], source: np.ndarray) -> list[torch.Tensor]:
    check_strata(rows, strata)
    where = [(ci, b) for ci, t in enumerate(rows) for b in range(t.shape[0])]
    starts = np.concatenate([[0], np.cumsum([t.shape[0] for t in rows])[:-1]])
    return [gather_rows(rows, where, source, int(s), t.shape[0]) for s, t in zip(starts, rows, strict=True)]


def readout_direction(
    probe: Probe, task: str, chunk: Chunk, resid: torch.Tensor, stats: NormStats, wmean: torch.Tensor
) -> torch.Tensor:
    with torch.enable_grad():
        x = resid.detach().clone().requires_grad_(True)
        y = readout(task, chunk, probe.ln_frozen(x, stats), probe.unembed, wmean)
        (grad,) = torch.autograd.grad(y.sum(), x)
    return grad.detach()


def readout_magnitude(
    task: str, chunk: Chunk, h: torch.Tensor, unembed: torch.Tensor, wmean: torch.Tensor
) -> torch.Tensor:
    h = h.detach().double().abs()
    u = unembed.detach().double().abs()
    if task.startswith("induction"):
        pos = read_positions(h)
        x = h[:, pos]
        tgt = chunk["ids"][:, pos.cpu() + 1].to(h.device)
        return ((x * u[tgt]).sum(-1) + x @ wmean.detach().double().abs()).reshape(-1)
    x = h[:, -1]
    return (x * (u[chunk["io"].to(h.device)] + u[chunk["s"].to(h.device)])).sum(-1)


def cond_limit(d_model: int) -> float:
    return LAMBDA * math.sqrt(d_model + 4)


def write_basis(w: torch.Tensor, head: Head | None = None) -> WriteBasis:
    d_model, d_head = w.shape
    name = "the head" if head is None else f"head {tuple(head)}"
    remedy = "drop this head or use kinds=('repair',)"
    if d_head > d_model:
        raise ValueError(f"{name}: d_head = {d_head} exceeds d_model = {d_model}, so z cannot be recovered; {remedy}")
    q, r = torch.linalg.qr(w.detach().double())
    sv = torch.linalg.svdvals(r)
    cond = float(sv.max() / sv.min()) if float(sv.min()) > 0 else math.inf
    if not cond <= cond_limit(d_model):
        raise ValueError(
            f"{name}: output weights have condition number {cond:.3g} > {cond_limit(d_model):.3g} "
            f"(LAMBDA * sqrt(d_model + 4), a limit chosen to keep the match tolerance small); {remedy}"
        )
    return WriteBasis(q=q, r=r, cond=cond)


def project_onto(c: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
    b2 = (beta * beta).sum(-1, keepdim=True)
    coef = torch.where(b2 > 0, (c * beta).sum(-1, keepdim=True) / b2.clamp_min(1e-300), torch.zeros_like(b2))
    return coef * beta


def random_orthogonal(beta: torch.Tensor, g: torch.Generator) -> torch.Tensor:
    noise = torch.randn(beta.shape, generator=g, dtype=torch.float64).to(beta.device)
    noise = noise - project_onto(noise, beta)
    n = noise.norm(dim=-1, keepdim=True)
    return torch.where(n > 0, noise / n.clamp_min(1e-300), torch.zeros_like(noise))


def check_scope(scope: str) -> None:
    if scope not in SCOPES:
        raise ValueError(f"unknown scope {scope!r}; choose from {SCOPES}")


def direct_matched_z(
    e: torch.Tensor, basis: WriteBasis, direction: torch.Tensor, g: torch.Generator, scope: str = "readout"
) -> torch.Tensor:
    check_scope(scope)
    coords = e.detach().double() @ basis.r.T
    beta = direction.detach().double() @ basis.q
    parallel = project_onto(coords, beta)
    orthogonal = coords - parallel
    fresh = orthogonal.norm(dim=-1, keepdim=True) * random_orthogonal(beta, g)
    if scope == "readout":
        reads = direction.norm(dim=-1, keepdim=True) > 0
        fresh = torch.where(reads, fresh, orthogonal)
    new = (parallel + fresh).unsqueeze(-1)
    u = torch.linalg.solve_triangular(basis.r, new, upper=True).squeeze(-1)
    return u.to(e.dtype)


def head_weights(probe: Probe, head: Head) -> tuple[slice, torch.Tensor]:
    layer, h = head
    s = probe.head_slice(h)
    return s, probe.out_weights[layer][:, s]


def chunk_state(probe: Probe, task: str, chunk: Chunk, wmean: torch.Tensor) -> ChunkState:
    ids = chunk["ids"].to(probe.device)
    resid, rec = probe.run(ids, record=True)
    y_clean = readout(task, chunk, probe.ln_live(resid), probe.unembed, wmean)
    return ChunkState(probe, task, chunk, ids, resid, rec, probe.stats(resid), y_clean, wmean)


def read(state: ChunkState, h: torch.Tensor) -> torch.Tensor:
    return readout(state.task, state.chunk, h, state.probe.unembed, state.wmean)


def apply_z(state: ChunkState, head: Head, u: torch.Tensor) -> Outcome:
    probe, rec = state.probe, state.rec
    layer = head[0]
    s, w = head_weights(probe, head)
    write = u @ w.T
    add = torch.zeros_like(rec.z[layer])
    add[..., s] = u
    y_frozen = read(state, probe.ln_frozen(state.resid + write, state.stats))
    y_ln = read(state, probe.ln_live(state.resid + write))
    full, _ = probe.run(state.ids, add={layer: add})
    clamp_z, clamp_mlp = probe.downstream_clamps(rec, layer)
    clamped, _ = probe.run(state.ids, add={layer: add}, clamp_z=clamp_z, clamp_mlp=clamp_mlp)
    gap = float((read(state, probe.ln_live(clamped)) - y_ln).abs().max())
    return Outcome(y_frozen, y_ln, read(state, probe.ln_live(full)), write, gap)


def record_outcome(parts: dict[str, list[np.ndarray]], state: ChunkState, out: Outcome) -> None:
    append_parts(parts, state.y_clean, out.y_frozen, out.y_ln, out.y_full)


def perturbation_rows(
    probe: Probe, chunks: Sequence[Chunk], means: Mapping[Hashable, MeanZ], heads: Sequence[Head]
) -> list[list[torch.Tensor]]:
    rows: list[list[torch.Tensor]] = [[] for _ in heads]
    for c in chunks:
        _, rec = probe.run(c["ids"].to(probe.device), record=True)
        for i, head in enumerate(heads):
            rows[i].append(natural_perturbation(probe, rec.z, means[c["key"]], head))
    return rows


def check_kinds(kinds: Sequence[str], scope: str, draws: int, strata: Sequence[Hashable] | None) -> tuple[str, ...]:
    kinds = tuple(kinds)
    unknown = [k for k in kinds if k not in MATCHED]
    if unknown:
        raise ValueError(f"unknown matched control kinds {unknown}; choose from {MATCHED}")
    check_scope(scope)
    if draws < 1:
        raise ValueError(f"draws must be >= 1, got {draws}")
    if strata is not None and "repair" not in kinds:
        raise ValueError("strata only applies to the 'repair' control, which is not in kinds")
    return kinds


def evaluation_scale(state: ChunkState, x: torch.Tensor, direction: torch.Tensor) -> torch.Tensor:
    probe = state.probe
    h = probe.ln_frozen(x, state.stats)
    offset = probe.ln_frozen(torch.zeros_like(x), state.stats)
    through = read_rows(state.task, (x.double().abs() * direction.double().abs()).sum(-1))
    out = readout_magnitude(state.task, state.chunk, h, probe.unembed, state.wmean)
    base = readout_magnitude(state.task, state.chunk, offset, probe.unembed, state.wmean)
    return through + out + base


def product_scale(u: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return u.double().abs() @ w.detach().double().abs().T


def d_ceiling(y_clean: torch.Tensor) -> float:
    return D_CEILING * (1.0 + float(y_clean.double().abs().max()))


def gamma(n: int) -> float:
    return n * UNIT_ROUNDOFF / (1 - n * UNIT_ROUNDOFF)


def write_match_tolerance(
    task: str,
    direction: torch.Tensor,
    w: torch.Tensor,
    basis: WriteBasis,
    pair: tuple[torch.Tensor, torch.Tensor],
    natural_write: torch.Tensor,
) -> torch.Tensor:
    a = direction.double()
    products = sum((product_scale(u, w) * a.abs()).sum(-1) for u in pair)
    cast = natural_write.double().norm(dim=-1) * a.norm(dim=-1)
    return read_rows(task, gamma(w.shape[1]) * products + basis.cond * UNIT_ROUNDOFF * cast)


def evaluation_tolerance(state: ChunkState, write: torch.Tensor, direction: torch.Tensor) -> torch.Tensor:
    d_model = state.resid.shape[-1]
    return LAMBDA * math.sqrt(d_model + 4) * UNIT_ROUNDOFF * evaluation_scale(state, state.resid + write, direction)


def norm_tolerance(
    w: torch.Tensor, basis: WriteBasis, pair: tuple[torch.Tensor, torch.Tensor], natural_write: torch.Tensor
) -> torch.Tensor:
    products = sum(product_scale(u, w).norm(dim=-1) for u in pair)
    return gamma(w.shape[1]) * products + basis.cond * UNIT_ROUNDOFF * natural_write.double().norm(dim=-1)


def ratio(error: torch.Tensor, tol: torch.Tensor) -> float:
    r = torch.where(tol > 0, error.double() / tol.clamp_min(1e-300), torch.where(error > 0, math.inf, 0.0))
    return float(r.max()) if r.numel() else 0.0


@dataclass
class Accumulator:
    natural: dict[str, list[np.ndarray]]
    parts: dict[str, list[dict[str, list[np.ndarray]]]]
    book: dict[str, float]
    match_error: float = 0.0
    match_ratio: float = 0.0
    d_error: float = 0.0
    d_ratio: float = 0.0
    norm_error: float = 0.0
    norm_ratio: float = 0.0


def run_de_match(
    state: ChunkState,
    head: Head,
    basis: WriteBasis,
    e: torch.Tensor,
    nat: Outcome,
    direction: torch.Tensor,
    g: torch.Generator,
    scope: str,
    acc: Accumulator,
) -> Outcome:
    w = head_weights(state.probe, head)[1]
    u = direct_matched_z(e, basis, direction, g, scope)
    out = apply_z(state, head, u)
    delta = out.write.double() - nat.write.double()
    gap_match = read_rows(state.task, (delta * direction.double()).sum(-1)).abs()
    tol_match = write_match_tolerance(state.task, direction, w, basis, (e, u), nat.write)
    gap_d = (out.y_frozen.double() - nat.y_frozen.double()).abs()
    tol_model = (
        tol_match
        + evaluation_tolerance(state, nat.write, direction)
        + evaluation_tolerance(state, out.write, direction)
    )
    tol_d = torch.clamp(tol_model, max=d_ceiling(state.y_clean))
    gap_n = (out.write.double().norm(dim=-1) - nat.write.double().norm(dim=-1)).abs()
    tol_n = norm_tolerance(w, basis, (e, u), nat.write)
    acc.match_error = max(acc.match_error, float(gap_match.max()))
    acc.match_ratio = max(acc.match_ratio, ratio(gap_match, tol_match))
    acc.d_error = max(acc.d_error, float(gap_d.max()))
    acc.d_ratio = max(acc.d_ratio, ratio(gap_d, tol_d))
    acc.norm_error = max(acc.norm_error, float(gap_n.max()))
    acc.norm_ratio = max(acc.norm_ratio, ratio(gap_n, tol_n))
    checks = {"write": acc.match_ratio, "d": acc.d_ratio, "norm": acc.norm_ratio}
    failed = [f"{name} check failed: ratio {value:.3g} > 1" for name, value in checks.items() if value > 1]
    if failed:
        raise MatchError(f"head {head}: " + "; ".join(failed))
    return out


@torch.no_grad()
def measure_matched(
    probe: Probe,
    task: str,
    chunks: Sequence[Chunk],
    means: Mapping[Hashable, MeanZ],
    heads: Sequence[Head],
    wmean: torch.Tensor,
    kinds: Sequence[str] = MATCHED,
    draws: int = K_DRAWS,
    seed: int = SEED,
    strata: Sequence[Hashable] | None = None,
    scope: str = "readout",
    alpha: float = 1.0,
) -> list[MatchedResult]:
    chunks = list(chunks)
    kinds = check_kinds(kinds, scope, draws, strata)
    heads = [tuple(h) for h in heads]
    bases = [write_basis(head_weights(probe, head)[1], head) for head in heads] if "de_match" in kinds else []
    where = example_index(chunks)
    starts = chunk_starts(chunks)
    sources: list[np.ndarray] = []
    rows: list[list[torch.Tensor]] = []
    if "repair" in kinds:
        strata = key_strata(chunks) if strata is None else list(strata)
        rows = perturbation_rows(probe, chunks, means, heads)
        for head_rows in rows:
            check_strata(head_rows, strata)
        sources = repair_plan(strata, draws, seed)
    n_draws = {"repair": len(sources), "de_match": draws}
    accs = [
        Accumulator(
            natural=empty_parts(),
            parts={k: [empty_parts() for _ in range(n_draws[k])] for k in kinds},
            book=dict.fromkeys(("natural",) + kinds, 0.0),
        )
        for _ in heads
    ]
    for ci, c in enumerate(chunks):
        state = chunk_state(probe, task, c, wmean)
        direction = readout_direction(probe, task, c, state.resid, state.stats, wmean) if "de_match" in kinds else None
        size = int(c["ids"].shape[0])
        for i, head in enumerate(heads):
            acc = accs[i]
            e = alpha * natural_perturbation(probe, state.rec.z, means[c["key"]], head)
            nat = apply_z(state, head, e)
            record_outcome(acc.natural, state, nat)
            acc.book["natural"] = max(acc.book["natural"], nat.bookkeeping)
            for j, source in enumerate(sources):
                out = apply_z(state, head, alpha * gather_rows(rows[i], where, source, starts[ci], size))
                record_outcome(acc.parts["repair"][j], state, out)
                acc.book["repair"] = max(acc.book["repair"], out.bookkeeping)
            for j in range(n_draws["de_match"] if "de_match" in kinds else 0):
                g = generator(seed, DE_TAG, ci, head[0], head[1], j)
                out = run_de_match(state, head, bases[i], e, nat, direction, g, scope, acc)
                record_outcome(acc.parts["de_match"][j], state, out)
                acc.book["de_match"] = max(acc.book["de_match"], out.bookkeeping)
    return [
        MatchedResult(
            head=head,
            natural=collect(accs[i].natural),
            controls={k: [collect(p) for p in accs[i].parts[k]] for k in kinds},
            bookkeeping=accs[i].book,
            match_error=accs[i].match_error,
            match_ratio=accs[i].match_ratio,
            d_error=accs[i].d_error,
            d_ratio=accs[i].d_ratio,
            norm_error=accs[i].norm_error,
            norm_ratio=accs[i].norm_ratio,
            cond=bases[i].cond if bases else math.nan,
            n_distinct=len(sources),
            sources=tuple(sources),
        )
        for i, head in enumerate(heads)
    ]


def response_field(key: str) -> str:
    if key not in RESPONSE_OF:
        raise ValueError(f"unknown key {key!r}; choose from {tuple(RESPONSE_OF)}")
    return RESPONSE_OF[key]


def rho_of(p: Passes, key: str) -> float:
    return corr(p.d, getattr(p, response_field(key)))


def matched_specificity(result: MatchedResult, key: str = "rho_blocks") -> dict[str, float]:
    head = rho_of(result.natural, key)
    return {kind: head - float(np.mean([rho_of(p, key) for p in ps])) for kind, ps in result.controls.items()}


def block_codes(blocks: Sequence[Hashable] | None, n: int) -> np.ndarray:
    if blocks is None:
        return np.arange(n)
    if len(blocks) != n:
        raise ValueError(f"blocks has {len(blocks)} labels for {n} rows")
    codes = np.empty(n, dtype=np.int64)
    for code, members in enumerate(group_members(blocks).values()):
        codes[members] = code
    return codes


def stratum_units(strata: Sequence[Hashable], blocks: Sequence[Hashable] | None) -> list[np.ndarray]:
    labels = list(strata)
    if blocks is None:
        return [np.asarray(m)[:, None] for m in group_members(labels).values()]
    grouped: dict[Hashable, list[list[int]]] = {}
    for block, members in group_members(list(blocks)).items():
        owners = {labels[m] for m in members}
        if len(owners) != 1:
            raise ValueError(f"block {block!r} spans several strata")
        grouped.setdefault(owners.pop(), []).append(members)
    for label, members in grouped.items():
        sizes = {len(m) for m in members}
        if len(sizes) != 1:
            raise ValueError(f"stratum {label!r} holds blocks of different sizes {sorted(sizes)}")
    return [np.asarray(members) for members in grouped.values()]


def permute_units(units: Sequence[np.ndarray], n: int, rng: np.random.Generator) -> np.ndarray:
    take = np.arange(n)
    for arr in units:
        take[arr] = arr[rng.permutation(len(arr))]
    return take


def check_rows(passes: Passes, strata: Sequence[Hashable], blocks: Sequence[Hashable] | None) -> None:
    n = passes.d.shape[0]
    if len(strata) != n:
        raise ValueError(f"strata has {len(strata)} labels for {n} rows")
    if blocks is not None and len(blocks) != n:
        raise ValueError(f"blocks has {len(blocks)} labels for {n} rows")


def reorder_responses(passes: Passes, take: np.ndarray) -> Passes:
    return Passes(
        d=passes.d, r=passes.r[take], r_ln=passes.r_ln[take], r_blocks=passes.r_blocks[take], y_clean=passes.y_clean
    )


def shuffled_passes(
    passes: Passes,
    strata: Sequence[Hashable],
    *,
    blocks: Sequence[Hashable] | None,
    draws: int = K_DRAWS,
    seed: int = SEED,
) -> list[Passes]:
    check_rows(passes, strata, blocks)
    units = stratum_units(strata, blocks)
    rng = rng_for(seed, NULL_TAG)
    return [reorder_responses(passes, permute_units(units, passes.d.shape[0], rng)) for _ in range(draws)]


def check_perm(n_perm: int) -> None:
    if n_perm < 1:
        raise ValueError(f"n_perm must be >= 1, got {n_perm}")


def rho_shuffle_null(
    passes: Passes,
    strata: Sequence[Hashable],
    *,
    blocks: Sequence[Hashable] | None,
    n_perm: int = N_PERM,
    seed: int = SEED,
    key: str = "rho_blocks",
) -> RhoNull:
    v = getattr(passes, response_field(key))
    check_perm(n_perm)
    check_rows(passes, strata, blocks)
    d = passes.d
    rho = corr(d, v)
    units = stratum_units(strata, blocks)
    rng = rng_for(seed, NULL_TAG)
    null = np.array([corr(d, v[permute_units(units, d.shape[0], rng)]) for _ in range(n_perm)])
    centring = rng_for(seed, CENTRE_TAG)
    centre = float(np.mean([corr(d, v[permute_units(units, d.shape[0], centring)]) for _ in range(n_perm)]))
    p_value = float((1 + np.sum(np.abs(null - centre) >= abs(rho - centre))) / (1 + n_perm))
    return RhoNull(rho=rho, null=null, centre=centre, p_value=p_value, specificity=rho - centre)


def s_statistic(d: np.ndarray, v: np.ndarray) -> float:
    return corr(d[0], v[0]) - float(np.mean([corr(d[m], v[m]) for m in range(1, d.shape[0])]))


def specificity_null(
    head: Passes,
    controls: Sequence[Passes],
    *,
    blocks: Sequence[Hashable] | None,
    n_perm: int = N_PERM,
    seed: int = SEED,
    key: str = "rho_blocks",
) -> SpecificityNull:
    field = response_field(key)
    check_perm(n_perm)
    stack = [head, *controls]
    if len(stack) < 2:
        raise ValueError("specificity_null needs at least one control draw")
    n = head.d.shape[0]
    if any(p.d.shape[0] != n for p in stack):
        raise ValueError("head and control passes must have the same rows")
    d = np.stack([p.d for p in stack])
    v = np.stack([getattr(p, field) for p in stack])
    codes = block_codes(blocks, n)
    s = s_statistic(d, v)
    rng = rng_for(seed, SWAP_TAG)
    cols = np.arange(n)
    n_blocks = int(codes.max()) + 1 if n else 0
    null = np.empty(n_perm)
    for j in range(n_perm):
        slots = np.argsort(rng.random((n_blocks, len(stack))), axis=1)[codes].T
        null[j] = s_statistic(d[slots, cols], v[slots, cols])
    p_value = float((1 + np.sum(np.abs(null) >= abs(s))) / (1 + n_perm))
    return SpecificityNull(s=s, null=null, p_value=p_value)
