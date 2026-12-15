# Matched controls

`relaycw.matched_controls` adds controls next to the existing random controls (`rot_n`, `gauss_n`, `rot_d`, `gauss_d` in `relaycw.controls`, which are unchanged). Each answers a narrower question than "does a random perturbation of this head give the same `rho`?".

| control | function | what it keeps | what it breaks | question it answers |
|---|---|---|---|---|
| `repair` (re-pairing) | `measure_matched(..., kinds=("repair",))` | the exact multiset of whole perturbation rows `e = α(z̄ − z)` in each stratum: directions, norms, joint pattern over positions | which context each perturbation is applied to | does the response depend on the *pairing* of a perturbation with its own context, or only on what the perturbations look like? |
| `de_match` (direct-effect matched) | `measure_matched(..., kinds=("de_match",))` | `d` of every example (to a derived fp32 tolerance) and the write norm at every position | the part of the write at the read positions that the frozen readout does not see (and, with `scope="all"`, the whole write elsewhere) | is the response a function of the direct effect alone? |
| null for `rho` | `rho_shuffle_null`, `shuffled_passes` | `d`, the multiset of responses in each stratum | which response goes with which `d` inside a stratum | how large is `rho` when `d` and `r` are unrelated, with the same marginals and strata? |
| null for `S` | `specificity_null` | every row of the head and of the control draws | which of them is labelled "head" for each example | is `S = rho(head) − rho(control)` larger than when head and control perturbations are exchangeable? |

`measure_matched` returns `Passes` in the same structure as `measure` and `measure_controls` (`d`, `r`, `r_ln`, `r_blocks`, `y_clean`). The specificity is `S = rho(head) − mean over draws of rho(control)` (`matched_specificity(result, key="rho_blocks")`, with `rho` computed by `relaycw.corr` as in `summarize`).

## Notation

For a head `(L, h)` with head input slice `z` (shape `[B, T, d_head]`) and output weights `W = W_O[:, slice(h)]` (shape `[d_model, d_head]`):

- natural perturbation `e = α (z̄ − z)`, natural write `w = e Wᵀ`
- a control replaces `e` by `u` of the same shape, applied exactly like the existing controls: the frozen and LN passes use `resid + u Wᵀ` (the fp32 product), and the full pass uses `Probe.run(add={L: u})`
- bookkeeping (`|y_clamped − y_ln| < 1e-5`) is checked for the natural perturbation and on every draw of every control

## Re-pairing (`repair`)

Example `i` receives the whole perturbation row (all positions) of another example of its stratum: `u_i = e_{π(i)}`, where `π` restricted to each stratum is a single cycle. A single cycle is a derangement, so no example keeps its own perturbation.

### Strata

By default the strata are the chunk keys (the IOI template, or the single induction key). Any per-example labels can be given (`strata=`, one label per example in chunk order). A stratum may span several chunk keys, provided all of its rows have the same shape. Different sequence lengths raise `ValueError`. Giving `strata` without `"repair"` in `kinds` raises `ValueError`.

**Singleton strata fail closed.** A stratum with one example can only be paired with itself. That control would equal the natural perturbation and pull `S` toward 0. `repair_plan` and `measure_matched` raise `ValueError` naming such strata. Merge them into larger strata.

### Distinct draws

A stratum of `n` examples has `(n − 1)!` single cycles. The number of distinct re-pairings is `N = Π (n_s − 1)!`. Strata of size 2 have exactly one re-pairing (the swap). Strata of size 3 have two. Draws are always distinct:

- if `N ≤ 100000`, the re-pairings are enumerated by a mixed-radix index (a Lehmer code per stratum), and `min(draws, N)` distinct indices are drawn without replacement
- otherwise each draw is a uniform random cycle per stratum, and a draw equal to an earlier one is rejected and redrawn. The loop stops at `min(draws, N)`, so it terminates even when `draws > N`.

If `N < draws`, only the `N` distinct re-pairings are used. `MatchedResult.n_distinct` records how many, and `controls["repair"]` has that many entries, so `matched_specificity` never averages a duplicate. `MatchedResult.sources[j][i]` is the global index of the example whose perturbation example `i` received in draw `j`. The same re-pairings are used for every head. Seed: `numpy.random.SeedSequence([seed, 7])`.

The rows are re-indexed, never recomputed, so the multiset of rows in each stratum is preserved bit for bit (`repair_rows`).

**What it keeps and breaks.** It keeps the direction distribution, the norms and the positional structure of the natural perturbation. It breaks the link between a perturbation and its context: under mean ablation every example lands on `z̄`, while under re-pairing example `i` lands on `z_i + z̄ − z_{π(i)}`.

## Direct-effect-matched control (`de_match`)

### Readout direction

The frozen readout of example `b` at readout row `p` (position `t_p`) is `y_p(x) = ⟨ N_frozen(x_{b,t_p}), v_p ⟩`, where

- IOI: `t_p` is the last position and `v_p = W_U[io] − W_U[s]`
- induction: `t_p` runs over the 23 positions `IND_POS`, and `v_p = W_U[target] − mean(W_U)`

With its statistics frozen at the clean values, the final norm is an elementwise affine map: `N_frozen(x)_k = A_k x_k + b_k`, with `A` and `b` fixed per position. Therefore

    y_p(x + δ) − y_p(x) = ⟨ δ_{b,t_p}, a_p ⟩,   a_p = A_{b,t_p} ⊙ v_p

exactly, not only to first order. For the frozen norms in the library:

| norm | frozen form | `A` |
|---|---|---|
| LayerNorm | `(x − μ) / σ ⊙ γ + β`, with `μ` and `σ` frozen | `γ / σ` (no centring term, because `μ` is frozen) |
| RMSNorm | `weight ⊙ x · s` | `weight · s` |
| Gemma RMSNorm | `(x · s) ⊙ (1 + weight)` | `(1 + weight) · s` |

At positions that are not read, `a = 0`. `readout_direction` computes `a` at every position as the gradient of `Σ_p y_p` with respect to the residual, through `probe.ln_frozen` and `relaycw.readout`. Because the frozen readout is affine and each readout row reads a distinct position, the gradient is exactly the stack of the `a_p`, for any adapter whose frozen norm is elementwise affine. A test checks it against `γ ⊙ v / σ` for LayerNorm.

### Construction

The control is built in the head's write space `col(W)`. With the thin QR `W = Q R` in float64:

1. `c = R e` (so `w = Q c`), and `β = Qᵀ a` (so `Qβ` is `a` projected onto `col(W)`)
2. per position, `c_∥ = (c·β / |β|²) β` and `c_⊥ = c − c_∥`
3. draw a Gaussian `g`, remove its `β` component, normalise it, and set `c'_⊥ = |c_⊥| ĝ`
4. `c' = c_∥ + c'_⊥` and `u = R⁻¹ c'`, cast to fp32

Then in exact arithmetic `⟨u Wᵀ, a⟩ = c'·β = c·β = ⟨w, a⟩`, `|u Wᵀ| = |c'| = |c| = |w|`, and the orthogonal part is a fresh uniform direction in `col(W) ∩ a^⊥` at the same radius. Seed: `relaycw.controls.generator(seed, 8, chunk_index, layer, head, draw)`, keyed on the head itself, not its position in `heads`.

### Scope

- `scope="readout"` (default): at read positions the readout component is kept and the orthogonal part is redrawn. At every other position the natural perturbation is kept unchanged. This is the specification: same readout-direction component, rest redrawn.
- `scope="all"`: also redraws the write at positions that are not read. There `a = 0`, so the *whole* write is redrawn at its own norm. At those positions this is close to a random (`gauss_n`-like, but isotropic in `col(W)`) control. When the head writes at unread positions that later positions read, the two scopes give different answers. The test toy with a previous-token readback has `S = 0` for `"readout"` and `S ≈ −1` for `"all"`.

### Why head space and not a residual write

The control is an added `z` in the head's input space:

- it stays a perturbation of the same head through the same output projection. In sequential blocks it reaches that layer's MLP exactly as the natural perturbation does.
- it uses `Probe.run(add=...)`, so the bookkeeping identity is the same as for `measure` and `measure_controls`, and no change to the shared core is needed
- directions outside `col(W)` are directions this head can never write. Redrawing into them would test generic residual sensitivity, not this head.

The cost: the redraw has `d_head − 1` degrees of freedom at read positions, and `W` must be well conditioned (below).

### Conditioning (a policy limit)

Let `u = 2⁻²⁴` be the fp32 unit roundoff and `κ = cond(R) = cond(W)`. Rounding the float64 solution `u'` to fp32 perturbs it by `|δu| ≤ u |u'|`, so the write changes by at most

    |W δu| ≤ σ_max u |u'| ≤ σ_max u |c'| / σ_min = κ u |w|,

and the direct effect by at most `κ u |w| |a|`. This term is already part of the match tolerance (`tol_match` below), so the match stays correctly checked for any finite `κ`. The limit `κ ≤ λ √(d_model + 4)` (20.8 for `d_model = 8`, 49.5 for 64, 167 for 768) is therefore **a policy, not a derivation**. It is chosen to keep the match tolerance small: with it, the cast term is no larger than the order of the fp32 evaluation noise of `d` itself (`λ √(d_model + 4) u |w| |a|`). A head above the limit raises `ValueError` naming the head `(layer, head)`, its condition number and the limit, and telling the caller to drop that head or to use `kinds=("repair",)`, which does not invert `W`. A head with `d_head > d_model` raises the same kind of named error before any factorisation. A rank-deficient `W` has `κ = ∞` and is rejected by the same check. With several heads, the first head that fails is the one named. The tiny GPT-NeoX heads used in the tests have `κ` between 2.3 and 3.2.

### Tolerances (derived from fp32), enforced inside `measure_matched`

A failure raises `MatchError` with the head and the check that failed, for example `head (1, 2): d check failed: ratio 3.2 > 1`. The checks are named `write`, `d` and `norm`.

The measurement runs in fp32 with TF32 off (`relaycw.setup_torch`). If TF32 were enabled on a GPU, matrix products would round to about 10 mantissa bits. The write and d checks are then expected to exceed their fp32 tolerances and raise `MatchError`: the control fails closed instead of reporting a match it cannot guarantee. This is reasoned from the tolerances, not tested (no GPU in the test setup).

Three identities are checked on every chunk, head and draw. `MatchError` (a `RuntimeError`) is raised if any ratio `observed / tolerance` exceeds 1. The maxima are stored in the result. All error quantities are computed in float64 from the fp32 tensors actually used.

1. **Write-level d-match** (`match_error`, `match_ratio`): `|⟨w'_applied − w_applied, a_p⟩|`, where the applied writes are the fp32 products `u Wᵀ` and `e Wᵀ`. Rigorous deterministic bound: the cast (above) plus the fp32 matrix product, whose entries satisfy `|fl(u Wᵀ) − u Wᵀ| ≤ γ_{d_head} (|u| |W|ᵀ)` with `γ_n = n u / (1 − n u)`:

       tol_match,p = γ_{d_head} Σ_k |a_k| ((|e||W|ᵀ)_k + (|u'||W|ᵀ)_k) + κ u |w_p| |a_p|

   This is the d-match itself: `d` is affine in the write, so the two writes give the same direct effect up to `tol_match`.

2. **Measured fp32 d** (`d_error`, `d_ratio`): `|d_control − d_natural| = |y_frozen' − y_frozen|` as the instrument measures them. It is bounded by `tol_match` plus the fp32 evaluation error of each frozen readout. For the evaluation, the Higham–Mary probabilistic model (independent mean-zero rounding errors, valid for any summation order) gives, except with a failure probability of order `n e^{−λ²/2}` per evaluation (about 1e-6 for `n = 68`, `λ = 6`; the exact constant of the theorem is not restated here),

       |fl(y_p) − y_p| ≤ λ √n u M_p,   n = d_model + 4,   λ = 6,
       M_p = Σ_k |x_k a_k| + Σ_k |h_k| |v_k|⁺ + Σ_k |N_frozen(0)_k| |v_k|⁺

   `n = d_model + 4` is a modelling choice: the longest chain of roundings that one term passes through is taken to be the length-`d_model` accumulation of the readout dot product plus four elementwise operations (the residual add, and the frozen norm's subtract, scale and shift for LayerNorm). Other implementations of the norm can have a different count. The ceiling below caps the effect of that choice.

   Here `x = resid + write`, `h = N_frozen(x)`, and `|v|⁺` is the magnitude of the readout vector, built term by term: `|W_U[io]| + |W_U[s]|` for IOI, `|W_U[target]| + |mean W_U|` for induction. `M_p` sums the magnitudes of everything entering the affine evaluation (input, output, offset). This is the order-independent model, `B_p = tol_match,p + λ√n u (M_p^natural + M_p^control)`.

   **Ceiling.** Tolerances in this project may not be loosened. An earlier version of this control checked the measured d against `1e-5 (1 + max|y_clean|)`, and `B_p` is larger than that on the tiny models. That bound is therefore kept as a ceiling, and the enforced tolerance is

       tol_d,p = min(B_p, 1e-5 (1 + max|y_clean|))

   with `max|y_clean|` taken over the chunk (`D_CEILING = 1e-5`, `d_ceiling`). A chunk's maximum is at most the global one, so this is never looser than the old bound. What the tests assert:

   - `d_ratio ≤ 1`, which is the per-chunk `min(B_p, ceiling)` enforced by `measure_matched`
   - separately, `d_error ≤ 1e-5 (1 + max|y_clean|)` with the maximum over the whole result (the old form of the bound), and `max|d_control − d_natural| ≤` that bound for every draw
   - with `D_CEILING` patched to 1e-30, `measure_matched` raises `MatchError` with `d check failed`

3. **Norm** (`norm_error`, `norm_ratio`): `||w'_applied| − |w_applied||` per position. The exact norms are equal, so it is bounded deterministically by `κ u |w| + γ_{d_head} (‖|e||W|ᵀ‖ + ‖|u'||W|ᵀ‖)`. The norms themselves are taken in float64.

Observed on the tiny GPT-NeoX models (parallel and sequential, IOI and induction, heads (0,0), (1,2), (2,3), α ∈ {1, 0.5}, first 4 eval chunks):

| check | max observed | max ratio observed / tolerance | implied tolerance |
|---|---|---|---|
| write-level d-match | 8.0e-8 | 0.015 | about 5e-6 |
| measured fp32 d | 9.5e-7 | 0.021 (against min(B, ceiling)) | min(B ≈ 1e-4, ceiling ≈ 4.8e-5 to 7.1e-5 for the whole set; per chunk it can be lower) |
| write norm | 4.1e-7 | 0.018 | about 2e-5 |

The write-level d-match tolerance is about 10× tighter than the earlier `1e-5 (1 + max|y|) ≈ 4.8e-5`. On its own, the order-independent model `B` for the *measured fp32* d would be about 2× looser than that bound. A bound that holds for any summation order must charge `√n u` per unit of the absolute term mass `M_p` (≈ 30 here, while `|y| ≈ 5`). The observed 1–2 ulp of `|y|` reflects favourable ordering and cancellation that `B` cannot assume. Because tolerances may not be loosened, the earlier bound stays as a ceiling, and on these models it is the binding one. The tightest check of the match is the write-level one.

## Null for `rho` (`rho_shuffle_null`)

`rho_shuffle_null(passes, strata, *, blocks, n_perm=1000, seed=1803, key="rho_blocks")` keeps `d` and permutes the response within strata. It returns `RhoNull(rho, null, centre, p_value, specificity)`, where `p_value = (1 + #{|null − centre| ≥ |rho − centre|}) / (1 + n_perm)` and `specificity = rho − centre`.

The centre is the mean of a *separate* set of `n_perm` permutations with its own seed (`SeedSequence([seed, 11])`), not of the draws in `null`. The centre therefore depends only on the data's permutation orbit and on independent randomness. Under the null, the observed statistic and the `null` draws stay exchangeable given the centre, so the `+1` p-value keeps its exact level. Estimating the centre from the same draws would make it only approximate. This doubles the cost of the null. `shuffled_passes(passes, strata, *, blocks, draws, seed)` returns the shuffled `Passes`, with `r`, `r_ln`, `r_blocks` permuted by the same index. This is a null for `rho`, not for `S`.

**`blocks` is a required keyword.** Passing `blocks=None` explicitly declares the rows exchangeable. **For induction that is wrong:** each prompt contributes 23 correlated rows (`IND_POS`). Shuffling them one by one understates the null spread. Pass whole examples as blocks, `blocks=example_blocks(task, n_examples)`. Blocks are moved as units, aligned by position, must lie in one stratum and must have equal sizes within a stratum. Expand per-example strata with `row_labels(task, labels)`.

A test shows the effect of blocks. It uses 30 blocks of 8 rows, a shared random effect per block in both `d` and `r`, and `d` independent of `r`. Over 300 data seeds with `n_perm = 99`, the blocked null rejects at `p ≤ 0.05` in 10/300 = 3.3% of seeds, inside the binomial 99.9% interval [4, 29], and the test asserts this. The row-level null (`blocks=None`) rejects in 127/300 = 42% of seeds, badly anti-conservative. That rate is reported here and not asserted.

**Why strata matter.** If `d` and `r` share a between-stratum offset (a template effect), the pooled `rho` is large even when they are independent within every stratum. A within-stratum null keeps the offset and centres on the pooled `rho`, so its specificity is about 0. A pooled null centres on 0 and reports the confound as a coupling.

## Null for `S` (`specificity_null`)

`specificity_null(head, controls, *, blocks, n_perm=1000, seed=1803, key="rho_blocks")` tests `H0`: the head's perturbation and the control perturbations are exchangeable for each example. Under `H0`, for every block (an example) the `1 + K` rows (head and `K` control draws) can be permuted among the labels "head", "control 1", …, "control K". Each permutation draws one uniform random relabelling per block, and recomputes

    S* = rho(relabelled head) − mean_j rho(relabelled control j)

It returns `SpecificityNull(s, null, p_value)` with `p_value = (1 + #{|S*| ≥ |S|}) / (1 + n_perm)`. With one control draw, the relabelling is a fair swap per block. The rows of the head and the controls must be aligned (same examples, same order), as `measure_matched` and `measure_controls` produce them. `blocks` is required for the same reason as above: for induction use `example_blocks`, so that all 23 rows of a prompt are swapped together. Seed: `SeedSequence([seed, 10])`.

**When this null is appropriate.** Exchangeability must hold under the hypothesis you want to test.

- `de_match` and the random controls (`gauss_n`, `rot_n` …): appropriate. Head and control are both perturbations of the same example and context. Under "the response does not depend on the head-specific part of the perturbation", their labels are exchangeable per example.
- `repair`: **not appropriate as a test of `S = 0`.** For repair, the head row of example `i` uses `e_i` and the control row uses `e_π(i)`, another example's perturbation. Whenever `z` depends on context, the two rows differ systematically even when the response is not context-specific (for example, `|e_i|` and `d_i` follow the example's own context). Exchangeability then fails, and the swap null tests a stronger hypothesis than `S = 0`: that the head and re-paired perturbations are interchangeable example by example. A small p-value for `repair` does not by itself show a context-specific response.

The tests check the level of the nulls over many independent data seeds: the number of rejections at `p ≤ 0.05` lies in the binomial 99.9% interval (400 seeds for the `rho` null with rows, 300 for the `rho` null with correlated rows in blocks, 300 for the `S` null with exchangeable head and controls; `n_perm = 99` throughout).

## Constructed cases in the tests

The test toy (`tests/test_matched_controls.py`) has `d_model = 8`, 2 heads of size 4, two layers, an identity final norm, and position-wise linear head inputs. The studied head writes `s_i (e₀ + e₁)/√2`, where `s_i = τ̄ − τ_i` is set by the token. The IOI readout vector is `2 e₀`. A downstream "MLP" in layer 1 reads the residual and writes back along `e₀`.

| downstream | head `rho` | `gauss_n` | `repair` | `de_match` |
|---|---|---|---|---|
| reads `e₁` (geometry counterweight) | −1 | `rho ≈ 0`, `S ≈ −1` | `rho = −1`, `S = 0` | `rho ≈ 0`, `S ≈ −0.9` |
| reads `e₀` (generic counterweight) | −1 | `rho = −1`, `S = 0` | `S = 0` | `S = 0`, and `d` and `r` reproduced |
| reads `e₁`, gated by a context bit | ≈ −1 | | pooled `S ≈ −0.26`, stratified by the bit `S ≈ 0` | |
| reads `e₁` at the previous position (head writes at positions 1 and 2) | −1 | | | `scope="readout"`: `S = 0`; `scope="all"`: `S ≈ −1` |

The first row is the case where the naive control passes and the matched control correctly fails. `gauss_n` reports a strongly specific counterweight, because random directions do not hit `e₁`, the direction the downstream reads. That is a property of the head's write geometry: every example's perturbation points the same way, and any example's perturbation would have produced the same response. Re-pairing keeps that geometry and gives `S = 0`, the correct answer to "does the response depend on this head's context". `de_match` gives `S ≈ −0.9`, the correct answer to its own question: the response is carried by the `e₁` part of the write, which the readout does not see.

The third row shows that re-pairing does detect a context-specific pairing, and that stratifying by the context variable preserves it. The fourth row shows how the scopes differ.

## When to use which

- The naive control says "specific" and you want to know whether context matters: `repair`. `S_repair ≈ 0` means the response is a property of the perturbation geometry.
- You want to know whether the response is "just a reaction to `d`": `de_match` with `scope="readout"`. `S ≈ 0` means a function of the direct effect explains `rho`.
- You need a significance level for `S` of `de_match` or a random control: `specificity_null` with `blocks=example_blocks(...)`. Do not use it as a test of `S = 0` for `repair` (see above).
- You need a baseline or significance level for `rho` itself, respecting templates: `rho_shuffle_null` with strata and blocks.
- Stratify `repair` by any variable you want to hold fixed.

## Limitations

- `de_match` matches `d` under the frozen final norm. `r_ln` and `r_blocks` are free to change, and the redraw changes the write's effect on the live norm statistics.
- `readout_direction` assumes the frozen norm is elementwise affine and that each readout row reads one distinct position. Both hold for the two tasks and the norms in the library. The enforced write-level and fp32 d checks would expose a violation.
- The fp32 d tolerance is `min(B, 1e-5 (1 + max|y_clean|))`. `B` rests on the probabilistic rounding model (independent mean-zero errors), and the ceiling is the earlier fixed bound, kept because tolerances may not be loosened. The write-level and norm tolerances are deterministic.
- The conditioning limit `κ ≤ 6 √(d_model + 4)` can reject real heads with badly conditioned output weights. That is deliberate: fail closed.
- In head space the redraw has `d_head − 1` degrees of freedom at read positions, and none when `d_head = 1`.
- `repair` cannot pair rows of different shapes. Strata of size 2 or 3 allow only 1 or 2 distinct re-pairings, and `n_distinct` reports it.
- Both nulls assume exchangeability of the units given (rows, or blocks within strata). Dependence across examples (shared tokens, overlapping contexts) is not modelled.
- None of these controls has a counterpart in the research scripts. Their correctness rests on the constructed cases, the identities above and the tests.

## API

    measure_matched(probe, task, chunks, means, heads, wmean, kinds=("repair", "de_match"), draws=3, seed=1803,
                    strata=None, scope="readout", alpha=1.0) -> list[MatchedResult]
    MatchedResult: head, natural, controls, bookkeeping, match_error, match_ratio, d_error, d_ratio,
                   norm_error, norm_ratio, cond, n_distinct, sources
    matched_specificity(result, key="rho_blocks") -> dict[str, float]
    specificity_null(head, controls, *, blocks, n_perm=1000, seed=1803, key="rho_blocks") -> SpecificityNull
    rho_shuffle_null(passes, strata, *, blocks, n_perm=1000, seed=1803, key="rho_blocks") -> RhoNull
    shuffled_passes(passes, strata, *, blocks, draws=3, seed=1803) -> list[Passes]
    repair_plan(strata, draws=3, seed=1803) -> list[ndarray]
    distinct_repairs(strata) -> int
    repair_rows(rows, strata, source) -> list[Tensor]
    perturbation_rows(probe, chunks, means, heads) -> list[list[Tensor]]
    readout_direction(probe, task, chunk, resid, stats, wmean) -> Tensor
    write_basis(w) -> WriteBasis(q, r, cond)
    cond_limit(d_model) -> float
    d_ceiling(y_clean) -> float
    direct_matched_z(e, basis, direction, generator, scope="readout") -> Tensor
    key_strata(chunks), row_labels(task, labels), example_blocks(task, n_examples)

These are not exported from `relaycw/__init__.py`, which this workstream does not own. Import them from `relaycw.matched_controls`.
