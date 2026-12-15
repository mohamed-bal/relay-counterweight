# Statistics and uncertainty (`relaycw.stats`)

This module adds confidence intervals, guarded ratios, influence diagnostics and strict JSON output to the point estimates in `relaycw.readout`. The computations use numpy. Importing the module also imports `relaycw.passes` and `relaycw.tasks`, and through them torch.

All inputs are converted to float64 on entry with `np.asarray(x, dtype=np.float64)`. Integer arrays therefore cannot overflow in `d · r` or `d²`. A float64 array passes through unchanged, so point estimates stay bit-identical to `readout.py`.

## Independent groups

Examples are not independent. For `induction_w`, each prompt contributes 23 readout positions. For `ioi`, each prompt contributes one example. The unit of independence is the prompt, called a *group* below.

`groups_for(task, chunks) -> np.ndarray` concatenates `tasks.clusters(task, chunk)` over the chunks, in order. `measure` concatenates its per-chunk readouts in the same order. For induction, `readout` reshapes `(batch, 23)` row-major, and `clusters` repeats each prompt id 23 times. Entry `i` of the result is therefore the prompt id of entry `i` of every `Passes` array measured on those chunks:

```python
groups = rc_stats.groups_for(task, data[task]["ev"])
report = rc_stats.bootstrap_passes(result.passes[1.0], groups=groups)
```

`groups` is a required keyword argument of `bootstrap_passes` and `bootstrap_dose_ratio`, and it has no default. Passing `groups=None` explicitly means one group per example, which gives an example-level bootstrap. **This is wrong for `induction_w`.** Its 23 rows per prompt are correlated, so an example-level bootstrap treats 23 dependent rows as 23 independent draws and gives intervals that are too narrow. Use `groups=None` only when every row really is an independent unit, for example `ioi`, where `groups_for` gives one group per row anyway. Group labels can be any values `np.unique` can sort. They are mapped to `0..G-1` internally and reported with their original value.

## Statistics

The point estimates are the `readout.py` functions applied to the full arrays. They are the same calls, so a defined point value is bit-for-bit equal to `summarize(p)[name]` and to `summarize_doses(...)["dose_ratio"][key]`.

| name | definition | readout function |
|---|---|---|
| `rho`, `rho_ln`, `rho_blocks` | `corr(d, v)` with `v` = `r`, `r_ln`, `r_blocks` | `corr` |
| `c_dr`, `c_dr_ln`, `c_dr_blocks` | `E[d v] / E[d²]` | `coupling` |
| `b`, `b_ln`, `b_blocks` | `cov(d, v) / var(d)` (population moments) | `slope` |
| `lambda`, `lambda_ln`, `lambda_blocks` | `b(small) / b(full)` for the matching slope | `slope`, `dose_ratio` |

`bootstrap_passes(p, *, groups, config=None)` returns a `StatsReport` with the nine pass statistics. `bootstrap_dose_ratio(small, full, *, groups, config=None)` returns the three `Λ` statistics. `small` and `full` must be two `Passes` measured on the same examples, for example `result.passes[0.03]` and `result.passes[1.0]`. All ten arrays must have the same length. The function cannot check that the rows match. That is the caller's responsibility.

When a guard (below) fires, the point value is `None` with a reason. In the same situation `readout.py` returns its fallback value (`0.0` for `corr`, `coupling` and `slope`, and `None` for `dose_ratio` only when `b(full) == 0`). This is the only place where the two differ.

## Result types

- `Guarded(value, reason)`: exactly one of the two is `None`. `value` is a finite Python float.
- `Interval(low, high, n_defined, n_undefined, reason)`: the bootstrap percentile interval.
- `LeaveOneOut(low, high, low_group, high_group, n_undefined, reason)`.
- `TopShare(top, k, share, abs_share)`: `share` and `abs_share` are `Guarded`.
- `Estimate(point, interval, leave_one_group_out, top_share)`: `top_share` is `None` for `Λ`.
- `StatsReport(n_examples, n_groups, config, estimates)`: `estimates` maps names to `Estimate`.
- `BootstrapConfig(n_resamples=2000, level=0.95, seed=0, rel_tol=1e-6, top=0.01, max_undefined_share=0.0)`. Invalid values raise `ValueError`.

## Bootstrap procedure

0. If there are fewer than 2 groups, every interval is `None` with reason `"fewer than 2 groups"`, and no replicates are drawn (`n_defined = n_undefined = 0`). A single group cannot measure between-group variation. Resampling it would return the point estimate every time, a zero-width interval that would be misleading.
1. Map the group labels to `0..G-1` with `np.unique`. The examples of group `g` keep their original order.
2. Create `rng = np.random.default_rng(config.seed)`. Each call creates its own generator, so the result depends only on the data, the groups and the config. The same seed gives identical intervals.
3. For each of `B = n_resamples` replicates, draw `G` group indices uniformly with replacement (`rng.integers(0, G, size=G)`). Concatenate the examples of the drawn groups in draw order. Groups can have different sizes, so a replicate can have a different number of examples from the original.
4. Compute every statistic on the same replicate, with the same guards as the point estimate. All statistics of a report share the same replicates. For `Λ`, the small-dose and full-dose arrays use the same example indices.
5. Count replicates whose statistic is undefined (`n_undefined`). If `n_undefined > max_undefined_share · B`, the interval is `None` and the reason quotes the count and the first undefined reason. The default `max_undefined_share = 0` makes any undefined replicate suppress the interval, because a percentile interval over the defined replicates alone is conditional on the guard and can be biased. With a larger value, the interval is computed over the defined replicates only, and `n_defined` and `n_undefined` are reported.
6. Percentile interval: `low, high = np.quantile(values, [α/2, 1 − α/2])` with `α = 1 − level` and numpy's default linear interpolation.
7. If the full-sample point estimate is undefined, the interval is replaced by `None` with the point's reason. The counts from step 5 are kept. Replicates that happen to avoid the offending rows do not produce an interval for a statistic that is undefined on the data.

Group labels do not need to be contiguous or sorted. Rows of one group can be interleaved with other groups. Permuting the rows and the labels together leaves the intervals unchanged up to floating-point summation order, and the tests check this.

With one group per example (`groups=None`), this is the ordinary example-level bootstrap. With prompt groups, the bootstrap respects the 23-fold dependence of induction positions. Its intervals are wider when examples within a prompt are correlated. The tests construct such a case and check that the group interval is more than twice as wide.

## Guard rule (near-zero denominators)

Every division whose denominator can vanish goes through a guard. A guarded value is `Guarded(None, reason)` instead of a number. Neither check below uses an absolute threshold.

Two checks are used:

- **Resolution check** (cancellation): an array `x` is *identically zero* when `max|x| = 0`. It is *constant to float64 resolution* when `std(x) ≤ C · eps · max|x|`, with `C = 64` (`RESOLUTION_FACTOR`) and `eps = 2.22e-16` (float64 machine epsilon). At that level the computed spread is no larger than the rounding error of the centred values `x − mean(x)`, so a variance computed from it is noise. The check does not use `rel_tol`. It trips only at the resolution of the stored values, so it is shift-invariant in practice. For example, `d + 1e7` with `std(d) = 1` has a threshold of `64 · eps · 1e7 ≈ 1.4e-7` and stays defined, and `rho` and `b` agree with `readout.corr` and `readout.slope`. `C = 64` leaves room for the rounding of the mean and of the centred values across a few thousand rows, and stays far below any genuine spread.
- **Magnitude check** (ratio bound): the denominator is negligible relative to the scale set by the numerator's inputs. By Cauchy–Schwarz, this is the case where the bound on the ratio exceeds `1 / rel_tol`. `rel_tol` (default `1e-6`) compares quantities in the same units.

Before either check, any empty array (`"no examples"`) or non-finite value (`"<name> has non-finite values"`) makes the statistic undefined.

| statistic | undefined when |
|---|---|
| `rho` | `d` or `v` identically zero or constant to float64 resolution; or `std(v) ≤ 1e-7 · max(std(d), 1e-12)`, the condition under which `readout.corr` returns its fallback `0` |
| `c_dr` | `rms(d) = 0`; or `rms(d) ≤ rel_tol · rms(v)` (bound: `|c_dr| ≤ rms(v)/rms(d)`) |
| `b` | `d` identically zero or constant to float64 resolution; or `std(d) ≤ rel_tol · std(v)` (bound: `|b| ≤ std(v)/std(d)`) |
| `Λ` | `b(small)` or `b(full)` undefined; or `|b(full)| ≤ rel_tol · std(v_full)/std(d_full)`, which is the same as `|corr(d_full, v_full)| ≤ rel_tol` |
| top-1% `share` | `|Σ t| ≤ rel_tol · Σ |t|` (the contributions cancel) |
| top-1% `abs_share` | `Σ |t| = 0` |

`guarded_ratio(num, den, scale, rel_tol=1e-6, label="denominator")` is the general form: it returns `None` when any input is non-finite or when `|den| ≤ rel_tol · scale`, and `num / den` otherwise. With `scale = 0` it is undefined only when `den = 0`. `guarded_rho`, `guarded_coupling`, `guarded_slope` and `guarded_dose_ratio` are the per-statistic guards. A defined value is always the `readout.py` result.

## Influence diagnostics

### Leave-one-group-out

For each group `g`, the statistic is recomputed (with its guards) on all examples except those of `g`, in their original order. `low` and `high` are the minimum and maximum over groups, and `low_group` and `high_group` are the labels where they occur (the first such group on ties). `n_undefined` counts groups whose removal makes the statistic undefined. If the full-sample point estimate is undefined (for example because one row is NaN), `low`, `high`, `low_group` and `high_group` are all `None` and `reason` is the point's reason. Folds that drop the offending group are not reported. With fewer than 2 groups the result is `None` with reason `"fewer than 2 groups"`. The cost is `G` evaluations over about `n` examples each. That is cheap for prompt groups but quadratic with one group per example.

### Top 1% share

Let `n` be the number of examples and `k = max(1, ceil(top · n))`, capped at `n` (`top = 0.01` by default). Each statistic has a per-example contribution `t_i` whose sum is the statistic's numerator:

| statistic | `t_i` | numerator |
|---|---|---|
| `c_dr*` | `d_i v_i` | `Σ d v = n E[d v]` |
| `rho*`, `b*` | `(d_i − mean d)(v_i − mean v)`, with the full-sample means | `n cov(d, v)` |
| `Λ*` | not defined (`top_share = None`) | ratio of two slopes |

The top set is the `k` examples with the largest `|t_i|`, ties broken by original order (stable sort). Then:

- `share = Σ_top t_i / Σ_all t_i` is the fraction of the signed numerator carried by the top set. It can be above 1 or negative when the remaining contributions partly cancel. It is guarded as in the table above.
- `abs_share = Σ_top |t_i| / Σ_all |t_i|`, in `[k/n, 1]` up to ties, is the fraction of the absolute mass.

For `rho` the denominator `sqrt(var d · var v)` is not decomposed. The share describes the covariance only, and is the same for `rho` and `b` of the same response.

## Strict JSON

`to_jsonable(obj)` returns plain Python data that `json.dumps(..., allow_nan=False)` accepts:

- `None`, `bool`, `str`, `int` stay as they are. numpy integers and booleans become `int` and `bool`.
- Floats (Python and numpy): finite values become `float`. NaN, `+inf` and `−inf` become `None`.
- `np.ndarray` becomes nested lists, converted element by element.
- Dataclass instances become a dict of their fields, in field order.
- Lists and tuples become lists.
- Mappings become dicts with string keys: `str` keys stay the same; `None` becomes `"null"`; bools become `"true"`/`"false"`; integers become `str(int)`; finite floats become `repr(float)` (as `json.dumps` would write them, for example `0.03` becomes `"0.03"`); tuples (for example a `(layer, head)` pair) become their JSON array text (`"[3, 5]"`). A non-finite float key raises `ValueError`. So do two keys that map to the same string (for example `1` and `"1"`).
- Any other type (sets, complex numbers, tensors, …) raises `TypeError`.

`dumps(obj, indent=None, sort_keys=False)` is `json.dumps(to_jsonable(obj), allow_nan=False, ...)`. The output never contains `NaN`, `Infinity` or `-Infinity`.

## Edge cases

- A single group: the point estimate is reported. The interval and leave-one-group-out are `None` with reason `"fewer than 2 groups"`.
- A NaN or infinite row: the point estimate, the interval and leave-one-group-out are all undefined, with the same reason.
- Integer inputs: converted to float64 first, so there is no integer overflow.
- Large offsets (for example `d + 1e7`): `rho` and `b` stay defined (see the resolution check).
- Perfectly linear data (`r = c · d`): `rho = ±1`, `c_dr = b = c`, and every interval collapses to the point (to within rounding).
- `r ≡ 0`: `rho` is undefined (`r` identically zero). `c_dr = b = 0`, the top shares are undefined (every contribution is zero), and `Λ` is undefined because `b(full)` sits on its scale `0`.
- Non-finite inputs make every statistic computed from them undefined. They never yield NaN values.
- Example-level versus group-level: pass `groups=groups_for(task, chunks)` for group-level, or `groups=None` explicitly for example-level. Example-level intervals are wrong for induction (23 correlated rows per prompt). Always report the group-level interval for `induction_w`.
