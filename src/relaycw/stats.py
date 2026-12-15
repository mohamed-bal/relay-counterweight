from __future__ import annotations

import json
import math
from collections.abc import Callable, Hashable, Iterable, Mapping
from dataclasses import dataclass, fields, is_dataclass
from typing import Any

import numpy as np

from relaycw.passes import Passes
from relaycw.readout import corr, coupling, dose_ratio, slope
from relaycw.tasks import Chunk, clusters

REL_TOL = 1e-6
CORR_FLOOR = 1e-7
RESOLUTION_FACTOR = 64.0
FLOAT_EPS = float(np.finfo(np.float64).eps)
FEW_GROUPS = "fewer than 2 groups"
TOP_SHARE = 0.01
N_RESAMPLES = 2000
LEVEL = 0.95
RESPONSES = ("r", "r_ln", "r_blocks")
SUFFIXES = {"r": "", "r_ln": "_ln", "r_blocks": "_blocks"}

Columns = tuple[np.ndarray, ...]


@dataclass(frozen=True)
class Guarded:
    value: float | None
    reason: str | None = None

    def __post_init__(self) -> None:
        if (self.value is None) == (self.reason is None):
            raise ValueError("Guarded needs exactly one of value and reason")

    @property
    def defined(self) -> bool:
        return self.value is not None


@dataclass(frozen=True)
class BootstrapConfig:
    n_resamples: int = N_RESAMPLES
    level: float = LEVEL
    seed: int = 0
    rel_tol: float = REL_TOL
    top: float = TOP_SHARE
    max_undefined_share: float = 0.0

    def __post_init__(self) -> None:
        if not is_count(self.n_resamples) or self.n_resamples < 1:
            raise ValueError(f"n_resamples must be an integer >= 1, got {self.n_resamples!r}")
        if not is_count(self.seed) or self.seed < 0:
            raise ValueError(f"seed must be an integer >= 0, got {self.seed!r}")
        if not 0.0 < self.level < 1.0:
            raise ValueError(f"level must lie in (0, 1), got {self.level!r}")
        if not (math.isfinite(self.rel_tol) and self.rel_tol >= 0.0):
            raise ValueError(f"rel_tol must be finite and >= 0, got {self.rel_tol!r}")
        if not 0.0 < self.top <= 1.0:
            raise ValueError(f"top must lie in (0, 1], got {self.top!r}")
        if not 0.0 <= self.max_undefined_share < 1.0:
            raise ValueError(f"max_undefined_share must lie in [0, 1), got {self.max_undefined_share!r}")


@dataclass(frozen=True)
class Interval:
    low: float | None
    high: float | None
    n_defined: int
    n_undefined: int
    reason: str | None = None


@dataclass(frozen=True)
class LeaveOneOut:
    low: float | None
    high: float | None
    low_group: Hashable | None
    high_group: Hashable | None
    n_undefined: int
    reason: str | None = None


@dataclass(frozen=True)
class TopShare:
    top: float
    k: int
    share: Guarded
    abs_share: Guarded


@dataclass(frozen=True)
class Estimate:
    point: Guarded
    interval: Interval
    leave_one_group_out: LeaveOneOut
    top_share: TopShare | None


@dataclass(frozen=True)
class StatsReport:
    n_examples: int
    n_groups: int
    config: BootstrapConfig
    estimates: dict[str, Estimate]


@dataclass(frozen=True)
class Spec:
    name: str
    columns: Columns
    compute: Callable[[Columns, float], Guarded]
    contributions: Callable[[Columns], np.ndarray] | None


@dataclass(frozen=True)
class Layout:
    labels: np.ndarray
    inverse: np.ndarray
    order: np.ndarray
    starts: np.ndarray
    counts: np.ndarray

    @property
    def n_groups(self) -> int:
        return int(self.labels.shape[0])


def is_count(x: object) -> bool:
    return isinstance(x, (int, np.integer)) and not isinstance(x, (bool, np.bool_))


def defined(value: float, label: str) -> Guarded:
    v = float(value)
    return Guarded(v) if math.isfinite(v) else Guarded(None, f"{label} is not finite")


def undefined(reason: str) -> Guarded:
    return Guarded(None, reason)


def as_float(x: Any) -> np.ndarray:
    return np.asarray(x, dtype=np.float64)


def rms(x: np.ndarray) -> float:
    return math.sqrt(float(np.mean(x * x)))


def input_reason(arrays: Mapping[str, np.ndarray]) -> str | None:
    for name, x in arrays.items():
        if x.size == 0:
            return "no examples"
        if not bool(np.all(np.isfinite(x))):
            return f"{name} has non-finite values"
    return None


def constant_reason(x: np.ndarray, name: str) -> str | None:
    peak = float(np.max(np.abs(x)))
    if peak == 0.0:
        return f"{name} is identically zero"
    if float(np.std(x)) <= RESOLUTION_FACTOR * FLOAT_EPS * peak:
        return f"std({name}) <= 64 * eps * max|{name}|: {name} is constant to float64 resolution"
    return None


def corr_floor_reason(d: np.ndarray, v: np.ndarray, v_name: str) -> str | None:
    if np.std(v) <= CORR_FLOOR * max(np.std(d), 1e-12):
        return f"std({v_name}) <= 1e-7 * std(d): readout.corr returns its fallback 0"
    return None


def guarded_ratio(
    num: float, den: float, scale: float, rel_tol: float = REL_TOL, label: str = "denominator"
) -> Guarded:
    if not (math.isfinite(num) and math.isfinite(den) and math.isfinite(scale)):
        return undefined(f"non-finite input to the ratio over {label}")
    if scale < 0.0:
        raise ValueError(f"scale must be >= 0, got {scale!r}")
    if abs(den) <= rel_tol * scale:
        return undefined(f"|{label}| = {abs(den):.3e} <= rel_tol * scale = {rel_tol:.1e} * {scale:.3e}")
    return defined(num / den, "ratio")


def guarded_rho(d: np.ndarray, v: np.ndarray, rel_tol: float = REL_TOL, v_name: str = "r") -> Guarded:
    d, v = as_float(d), as_float(v)
    reason = (
        input_reason({"d": d, v_name: v})
        or constant_reason(d, "d")
        or constant_reason(v, v_name)
        or corr_floor_reason(d, v, v_name)
    )
    return undefined(reason) if reason else defined(corr(d, v), "rho")


def guarded_coupling(d: np.ndarray, v: np.ndarray, rel_tol: float = REL_TOL, v_name: str = "r") -> Guarded:
    d, v = as_float(d), as_float(v)
    reason = input_reason({"d": d, v_name: v})
    if reason is None:
        rms_d = rms(d)
        if rms_d == 0.0:
            reason = "d is identically zero"
        elif rms_d <= rel_tol * rms(v):
            reason = f"rms(d) <= rel_tol * rms({v_name}): E[d^2] is near zero"
    return undefined(reason) if reason else defined(coupling(d, v), "c_dr")


def guarded_slope(d: np.ndarray, v: np.ndarray, rel_tol: float = REL_TOL, v_name: str = "r") -> Guarded:
    d, v = as_float(d), as_float(v)
    reason = input_reason({"d": d, v_name: v}) or constant_reason(d, "d")
    if reason is None and float(np.std(d)) <= rel_tol * float(np.std(v)):
        reason = f"std(d) <= rel_tol * std({v_name}): var(d) is near zero"
    return undefined(reason) if reason else defined(slope(d, v), "b")


def guarded_dose_ratio(
    d_small: np.ndarray,
    v_small: np.ndarray,
    d_full: np.ndarray,
    v_full: np.ndarray,
    rel_tol: float = REL_TOL,
    v_name: str = "r",
) -> Guarded:
    d_full, v_full = as_float(d_full), as_float(v_full)
    b_small = guarded_slope(d_small, v_small, rel_tol, v_name)
    if b_small.value is None:
        return undefined(f"b(small) undefined: {b_small.reason}")
    b_full = guarded_slope(d_full, v_full, rel_tol, v_name)
    if b_full.value is None:
        return undefined(f"b(full) undefined: {b_full.reason}")
    scale = float(np.std(v_full)) / float(np.std(d_full))
    check = guarded_ratio(b_small.value, b_full.value, scale, rel_tol, f"b(full) for {v_name}")
    if check.value is None:
        return check
    value = dose_ratio(b_small.value, b_full.value)
    return undefined("readout.dose_ratio returned None") if value is None else defined(value, "Lambda")


def products(columns: Columns) -> np.ndarray:
    d, v = columns[0], columns[1]
    return d * v


def centered_products(columns: Columns) -> np.ndarray:
    d, v = columns[0], columns[1]
    return (d - d.mean()) * (v - v.mean())


def pair(
    fn: Callable[[np.ndarray, np.ndarray, float, str], Guarded], v_name: str
) -> Callable[[Columns, float], Guarded]:
    def compute(columns: Columns, rel_tol: float) -> Guarded:
        return fn(columns[0], columns[1], rel_tol, v_name)

    return compute


def quad(v_name: str) -> Callable[[Columns, float], Guarded]:
    def compute(columns: Columns, rel_tol: float) -> Guarded:
        return guarded_dose_ratio(columns[0], columns[1], columns[2], columns[3], rel_tol, v_name)

    return compute


def groups_for(task: str, chunks: Iterable[Chunk]) -> np.ndarray:
    parts = [np.asarray(clusters(task, c)) for c in chunks]
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.int64)


def check_columns(columns: Mapping[str, np.ndarray]) -> int:
    lengths = set()
    for name, x in columns.items():
        if np.ndim(x) != 1:
            raise ValueError(f"{name} must be 1-D, got shape {np.shape(x)}")
        lengths.add(int(np.shape(x)[0]))
    if len(lengths) != 1:
        raise ValueError(f"all arrays must have the same length, got {sorted(lengths)}")
    return lengths.pop()


def passes_columns(p: Passes, prefix: str = "") -> dict[str, np.ndarray]:
    return {f"{prefix}{name}": as_float(getattr(p, name)) for name in ("d", *RESPONSES)}


def layout_for(groups: np.ndarray | None, n: int) -> Layout:
    g = np.arange(n) if groups is None else np.asarray(groups)
    if g.ndim != 1 or g.shape[0] != n:
        raise ValueError(f"groups must be 1-D with one entry per example ({n}), got shape {g.shape}")
    if n == 0:
        raise ValueError("no examples")
    labels, inverse = np.unique(g, return_inverse=True)
    inverse = inverse.reshape(-1)
    counts = np.bincount(inverse, minlength=labels.shape[0])
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    return Layout(labels, inverse, np.argsort(inverse, kind="stable"), starts, counts)


def resample_index(layout: Layout, draw: np.ndarray) -> np.ndarray:
    lengths = layout.counts[draw]
    offsets = np.cumsum(lengths) - lengths
    within = np.arange(int(lengths.sum())) - np.repeat(offsets, lengths)
    return layout.order[np.repeat(layout.starts[draw], lengths) + within]


def label_of(layout: Layout, g: int) -> Hashable:
    label = layout.labels[g]
    return label.item() if isinstance(label, np.generic) else label


def take(columns: Columns, idx: np.ndarray) -> Columns:
    return tuple(c[idx] for c in columns)


def percentile_interval(values: list[float], reasons: list[str], config: BootstrapConfig) -> Interval:
    n_undefined = len(reasons)
    if n_undefined > config.max_undefined_share * config.n_resamples:
        reason = f"{n_undefined} of {config.n_resamples} resamples undefined; first: {reasons[0]}"
        return Interval(None, None, len(values), n_undefined, reason)
    alpha = 1.0 - config.level
    low, high = np.quantile(np.asarray(values), [alpha / 2.0, 1.0 - alpha / 2.0])
    return Interval(float(low), float(high), len(values), n_undefined)


def bootstrap(specs: list[Spec], layout: Layout, config: BootstrapConfig) -> dict[str, Interval]:
    if layout.n_groups < 2:
        return {s.name: Interval(None, None, 0, 0, FEW_GROUPS) for s in specs}
    rng = np.random.default_rng(config.seed)
    values: dict[str, list[float]] = {s.name: [] for s in specs}
    reasons: dict[str, list[str]] = {s.name: [] for s in specs}
    for _ in range(config.n_resamples):
        idx = resample_index(layout, rng.integers(0, layout.n_groups, size=layout.n_groups))
        for s in specs:
            g = s.compute(take(s.columns, idx), config.rel_tol)
            if g.value is None:
                reasons[s.name].append(str(g.reason))
            else:
                values[s.name].append(g.value)
    return {s.name: percentile_interval(values[s.name], reasons[s.name], config) for s in specs}


def leave_one_group_out(spec: Spec, layout: Layout, point: Guarded, rel_tol: float) -> LeaveOneOut:
    if point.value is None:
        return LeaveOneOut(None, None, None, None, 0, point.reason)
    if layout.n_groups < 2:
        return LeaveOneOut(None, None, None, None, 0, FEW_GROUPS)
    results = [
        spec.compute(take(spec.columns, np.flatnonzero(layout.inverse != g)), rel_tol) for g in range(layout.n_groups)
    ]
    found = [(r.value, g) for g, r in enumerate(results) if r.value is not None]
    n_undefined = len(results) - len(found)
    if not found:
        return LeaveOneOut(
            None, None, None, None, n_undefined, f"every leave-one-out value undefined; {results[0].reason}"
        )
    low = min(found, key=lambda item: item[0])
    high = max(found, key=lambda item: item[0])
    return LeaveOneOut(low[0], high[0], label_of(layout, low[1]), label_of(layout, high[1]), n_undefined)


def top_count(n: int, top: float) -> int:
    return min(n, max(1, math.ceil(round(top * n, 9))))


def top_share(spec: Spec, top: float, rel_tol: float) -> TopShare | None:
    if spec.contributions is None:
        return None
    n = int(spec.columns[0].shape[0])
    k = top_count(n, top)
    reason = input_reason({f"column {i}": c for i, c in enumerate(spec.columns)})
    if reason:
        return TopShare(top, k, undefined(reason), undefined(reason))
    t = spec.contributions(spec.columns)
    magnitude = np.abs(t)
    chosen = np.argsort(-magnitude, kind="stable")[:k]
    total_abs = float(magnitude.sum())
    if total_abs == 0.0:
        zero = undefined("every contribution is zero")
        return TopShare(top, k, zero, zero)
    abs_share = defined(float(magnitude[chosen].sum()) / total_abs, "abs_share")
    share = guarded_ratio(float(t[chosen].sum()), float(t.sum()), total_abs, rel_tol, "sum of contributions")
    return TopShare(top, k, share, abs_share)


def report(specs: list[Spec], groups: np.ndarray | None, n: int, config: BootstrapConfig | None) -> StatsReport:
    cfg = BootstrapConfig() if config is None else config
    layout = layout_for(groups, n)
    intervals = bootstrap(specs, layout, cfg)
    estimates = {s.name: estimate(s, layout, intervals[s.name], cfg) for s in specs}
    return StatsReport(n_examples=n, n_groups=layout.n_groups, config=cfg, estimates=estimates)


def estimate(spec: Spec, layout: Layout, interval: Interval, config: BootstrapConfig) -> Estimate:
    point = spec.compute(spec.columns, config.rel_tol)
    if point.value is None:
        interval = Interval(None, None, interval.n_defined, interval.n_undefined, point.reason)
    return Estimate(
        point=point,
        interval=interval,
        leave_one_group_out=leave_one_group_out(spec, layout, point, config.rel_tol),
        top_share=top_share(spec, config.top, config.rel_tol),
    )


def passes_specs(p: Passes) -> list[Spec]:
    d = as_float(p.d)
    kinds = (
        ("rho", guarded_rho, centered_products),
        ("c_dr", guarded_coupling, products),
        ("b", guarded_slope, centered_products),
    )
    return [
        Spec(name + SUFFIXES[field], (d, as_float(getattr(p, field))), pair(fn, field), contrib)
        for name, fn, contrib in kinds
        for field in RESPONSES
    ]


def dose_ratio_specs(small: Passes, full: Passes) -> list[Spec]:
    return [
        Spec(
            "lambda" + SUFFIXES[field],
            tuple(as_float(x) for x in (small.d, getattr(small, field), full.d, getattr(full, field))),
            quad(field),
            None,
        )
        for field in RESPONSES
    ]


def bootstrap_passes(p: Passes, *, groups: np.ndarray | None, config: BootstrapConfig | None = None) -> StatsReport:
    n = check_columns(passes_columns(p))
    return report(passes_specs(p), groups, n, config)


def bootstrap_dose_ratio(
    small: Passes, full: Passes, *, groups: np.ndarray | None, config: BootstrapConfig | None = None
) -> StatsReport:
    n = check_columns({**passes_columns(small, "small."), **passes_columns(full, "full.")})
    return report(dose_ratio_specs(small, full), groups, n, config)


def json_key(key: Any) -> str:
    if isinstance(key, str):
        return str(key)
    if key is None:
        return "null"
    if isinstance(key, (bool, np.bool_)):
        return "true" if key else "false"
    if isinstance(key, (int, np.integer)):
        return str(int(key))
    if isinstance(key, (float, np.floating)):
        v = float(key)
        if not math.isfinite(v):
            raise ValueError(f"non-finite dict key {v!r} has no JSON form")
        return repr(v)
    if isinstance(key, tuple):
        return json.dumps(to_jsonable(list(key)), allow_nan=False)
    raise TypeError(f"cannot use {type(key).__name__} as a JSON key")


def json_dict(obj: Mapping[Any, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in obj.items():
        name = json_key(key)
        if name in out:
            raise ValueError(f"dict keys collide after conversion to JSON: {name!r}")
        out[name] = to_jsonable(value)
    return out


def to_jsonable(obj: Any) -> Any:
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, str):
        return str(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: to_jsonable(getattr(obj, f.name)) for f in fields(obj)}
    if isinstance(obj, Mapping):
        return json_dict(obj)
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(x) for x in obj]
    if isinstance(obj, np.generic):
        return to_jsonable(obj.item())
    raise TypeError(f"cannot convert {type(obj).__name__} to JSON")


def dumps(obj: Any, indent: int | None = None, sort_keys: bool = False) -> str:
    return json.dumps(to_jsonable(obj), allow_nan=False, indent=indent, sort_keys=sort_keys)
