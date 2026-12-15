# Derivative mode (exact first order)

`relaycw.derivative` measures the α → 0 limit of the instrument exactly. It uses forward-mode
differentiation in fp32 with eager attention, and sits next to the finite doses of
`relaycw.measure`.

## Definitions

For one head, the instrument replaces its input `z` to the attention output projection by
`z + α (z̄ − z)`. The four passes are functions of α:

- `y_frozen(α)`: head replaced, later writes clamped, final LayerNorm statistics frozen at clean
- `y_ln(α)`: the same, final LayerNorm live
- `y_full(α)`: everything recomputed
- `y_clean = y_frozen(0) = y_ln(0) = y_full(0)`

The derivative mode returns, per example, the derivatives at α = 0 per unit α:

| field      | value                        |
|------------|------------------------------|
| `d`        | `y_frozen'(0)`               |
| `r`        | `y_full'(0) − y_frozen'(0)`  |
| `r_ln`     | `y_ln'(0) − y_frozen'(0)`    |
| `r_blocks` | `y_full'(0) − y_ln'(0)`      |
| `y_clean`  | the clean readout            |

These are the limits of `d(α)/α`, `r(α)/α`, `r_ln(α)/α` and `r_blocks(α)/α` as α → 0. They are
returned as a `relaycw.Passes`, so `relaycw.summarize` and the other statistics apply unchanged.

The exact slope is `b(0) = cov(d'(0), r'(0)) / var(d'(0))` (`slopes(passes)["b"]`). `b_ln(0)` and
`b_blocks(0)` are defined the same way. `cov` and `var` are both quadratic in the data, so the
factor α cancels and `b(0) = lim b(α)` as α → 0.

The exact dose ratio is `Λ_exact = b(0) / b(1)` (`exact_dose_ratio(at_zero, at_one)`). Here
`b(1)` comes from the finite α = 1 measurement (`measure(..., doses=(1.0,))`).

## API

- `derivative(probe, task, chunks, means, heads, wmean)` returns one `DerivativeResult` per head.
  It takes the same leading arguments as `measure`. Each result has these fields:
  - `head`
  - `passes`: the derivative `Passes`
  - `bookkeeping`: the largest `|y_clamped'(0) − y_ln'(0)|`
  - `zero_noise`: the largest `|y_full(0) − y_clean|` of the primal pass, as in `measure`
- `signed_passes(probe, task, chunks, means, heads, wmean, alpha)` returns the finite `Passes` at
  any real dose, including negative doses. The formulas are those of `measure`. At α = 0.03, 0.3
  and 1 the result is bit-for-bit equal to `measure` (tested). `measure` itself rejects negative
  doses.
- `slopes(passes)` returns `b`, `b_ln` and `b_blocks` for any `Passes`.
- `exact_dose_ratio(at_zero, at_one)` returns `Λ_exact` for `b`, `b_ln` and `b_blocks`. It returns
  `None` where `b(1) = 0`.
- `jvp_at_zero(fn, device)` evaluates the outputs of `fn(α)` and their derivatives at α = 0.
- `calibration_exact()` differentiates the constructed relay, counterweight and null maps of
  `relaycw.calibration` and returns their `rho` and a pass flag.
- `ForwardModeError` (a `RuntimeError`) is raised when the forward-mode computation cannot be
  trusted (see Failure modes).

Empty input follows `measure`. With `heads=[]`, `derivative` and `signed_passes` return `[]`.
With no chunks and at least one head, they raise `ValueError`, as `measure` does.

## How the derivative is computed

`jvp_at_zero` opens a forward-mode level with `torch.autograd.forward_ad.enter_dual_level`. It
creates a dual scalar `α = 0 + 1·ε` and evaluates the passes once with that α. Every tensor that
depends on α carries its tangent, and the tangent of each readout is its derivative at α = 0. One
evaluation gives all passes exactly, with no step size.

- `y_frozen` and `y_ln` are computed from `resid + α · head_write`, as in `measure`.
- `y_full` passes the dual α into `Probe.run(..., replace=..., alpha=α)`. The replace hook
  computes `z + α (z̄ − z)`, so the tangent enters at the head and flows through every later block.
  `Probe.run` returns the residual stream detached, and `detach` drops forward-mode tangents. So
  `derivative` reads the residual stream with its own forward pre-hook on `probe.final_norm`
  during the run, and removes the hook afterwards.
- A fourth pass clamps the downstream writes (`Probe.downstream_clamps`). Its tangent must equal
  `y_ln'(0)`. The largest difference is `DerivativeResult.bookkeeping`.

Each output's tangent is checked before the outputs are stacked. `torch.stack` of a dual tensor
with a plain tensor silently gives the plain one a zero tangent, so the check must come first.

Autograd state: forward-mode AD does not depend on the reverse-mode grad mode. It works inside the
`torch.no_grad()` of `Probe.run` and after `setup_torch()` disables grad globally. `derivative`
runs under `torch.no_grad()` and exits its forward-mode level in a `finally`. The grad mode and
the forward-mode level are therefore the same afterwards as before. The tests cover grad mode both
on and off.

Everything is fp32 with eager attention. The results are converted to float64 numpy arrays only at
the end, as in `measure`.

## Failure modes (fail closed)

- **Missing tangent.** If any pass output carries no tangent, `ForwardModeError` is raised and no
  zeros are substituted. This happens, for example, if `alpha` reaches the hook as a plain float.
  A test forces this by patching `Probe.run` to convert α to a float.
- **Nested forward level.** Torch has no public way to detect an active forward-mode level (only
  the private `forward_ad._current_level`). `derivative` therefore catches torch's "Nested forward
  mode" `RuntimeError` when it opens its level, and raises `ForwardModeError`, which says to call
  `derivative` outside `dual_level()`. Any other `RuntimeError` is re-raised unchanged.

## Calibration networks

`calibration_exact` checks the forward-mode helper `jvp_at_zero` on closed-form maps. It does not
go through the `Probe` hooks or a transformer; the hooks are checked by the finite-difference test
below. It builds torch versions of the constructed maps of `relaycw.calibration`:

- the same inputs and seed 12000
- `v = 1.3`, `β = 0.05`
- `h = tanh(x w)`, `z̄ = 0`, `h_α = (1 − α) h`

At α = 0 the derivatives are:

- **counterweight:** `d' = −v h` and `r' = v h`, so `rho = −1` exactly.
- **null:** `r' = 0` exactly, so `rho = 0`.
- **relay:** `d' = −v h` and `r' = −v h sech²(β h)`. Because the network uses `tanh(β ·)` with
  β = 0.05, `rho = 1 − O(β⁴)`; the observed value is `rho = 0.99999987`, within
  `CALIBRATION_TOL = 5e-5`. The finite-dose relay has the same `O(β⁴)` deviation.

The tests compare the tangents with these closed forms element by element.

## Finite-difference check and its tolerance

The test compares the forward-mode tangent of each field (`d`, `r`, `r_ln`, `r_blocks`) with the
fourth-order central difference

    D(h) = (−f(2h) + 8 f(h) − 8 f(−h) + f(−2h)) / (12 h),   h = FD_STEP = 0.02.

Here `f(α)` is the field computed with `Probe.run` at the finite dose α. That is a separate code
path from the forward-mode pass: the finite `y_full` uses the residual returned by `Probe.run`,
not the pre-hook. The check runs per example on the first `FD_CHUNKS = 3` evaluation chunks, for
3 selected heads, in each of the four model and task cases.

The tolerance per example is

    tol = PEAK_FACTOR · ε_peak · g_D / h  +  h⁴ max|Δ⁵f / h⁵| / 30  +  ROUNDING_ULPS · u · |f'(0)|

### Truncation term

The truncation error of `D(h)` is `h⁴ f⁽⁵⁾(ξ) / 30`. `f⁽⁵⁾` is measured per chunk with the
central fifth difference at the same step:

    (f(3h) − 4 f(2h) + 5 f(h) − 5 f(−h) + 4 f(−2h) − f(−3h)) / (2 h⁵).

The largest value over the chunk is used. This estimate also contains rounding noise
(about `9.2 ε / (2 h⁵)`), which makes the term conservative. It is 6–10% of the tolerance.

### Rounding term (a model, not a bound)

Each fp32 evaluation `f(α)` carries a rounding error `e(α)`. The model treats `e` at different
doses as independent draws from one per-chunk distribution of unknown shape. Two consequences:

1. `D(h)` carries the noise `Σ c_k e(k h) / (12 h)` with gain
   `g_D = sqrt(1 + 64 + 64 + 1) / 12 = 0.950`.
2. The sixth difference at a tiny step, `Δ⁶f = Σ c_k f(k δ)` with `c = (1, −6, 15, −20, 15, −6, 1)`
   and `δ = NOISE_STEP = 1e-3`, is pure noise. Its truncation `δ⁶ f⁽⁶⁾` is about `1e-18 f⁽⁶⁾`.
   Its gain is `g₆ = sqrt(924) = 30.4`.

The noise is measured with three overlapping sixth-difference windows, centred at −6δ, 0 and +6δ
(`NOISE_WINDOWS`, 19 doses), on every example of the chunk. Neighbouring windows share one dose
(±3δ), so the samples of different windows are not fully independent, and the independence
assumption below is approximate. The windows give `3N` noise samples, and
`ε_peak = max |Δ⁶f| / g₆` over all of them. Then `ε_peak · g_D / h` is the peak noise expected in
`D(h)` over the `N` examples.

The model compares two maxima of the same noise process: `N` samples in the check against `3N`
samples in the estimate. For tails that are exponential or lighter, the probability that the
largest of the `N` exceeds twice the largest of the `3N` is about `N · (3N)⁻² = 1/(9N)`. Hence
`PEAK_FACTOR = 2`. Rounding errors are bounded, so a power-law tail is not expected. This is a
model of the rounding noise, not a rigorous bound.

The first version of this check used a Gaussian model, `6 × rms` noise per chunk, and it failed.
The rounding noise of these models is heavy-tailed: the largest errors over about 1500 examples
reach 5–6.7 times the rms, where a Gaussian would give about 3.8. Sequential induction_w head
(1, 3), field `r_ln` exceeded that tolerance by a factor of 1.12. The Gaussian factor was not
raised. Two other models were tried and rejected because they fit worse (largest err/tol up to
2.5):

- σ proportional to `|f|` per example
- per-example σ from the three windows

The empirical-peak model replaced them. With it, the observed ratio of the peak FD error to
`ε_peak · g_D / h` is at most 1.22 over all heads, fields and cases (typically about 1), below
`PEAK_FACTOR = 2`.

**Selection and out-of-sample check.** The rounding model was chosen after trying four models
(Gaussian 6 × rms, magnitude-scaled σ, per-example σ, empirical peak) on the original four cases.
Those four cases therefore do not test the model independently. The out-of-sample check is a
held-out case that was not used to choose it: sequential ioi, the heads ranked 4–6 by
`select_heads`, on evaluation chunks `ev[3:6]`. The test runs the same check and the same
× 0.99 mutation there (`test_held_out_*`), and both pass.

**Chunk-wide terms.** The rounding and truncation terms are computed once per chunk (the
empirical peak and the largest fifth difference), not per example. An error confined to examples
with a small `|f'(0)|` is therefore bounded only at the chunk-wide level. That level is the
tolerance, about 0.01–0.33% of `max |f'(0)|` per field (table below), and 0.2–0.3% for `r_ln` in
sequential ioi. A 1% relative error in the small-`|f'|` examples alone can pass.

### Tangent rounding

The forward-mode value has rounding error `ROUNDING_ULPS · u · |f'(0)|`, with
`u = 2⁻²⁴ = FP32_UNIT_ROUNDOFF` and `ROUNDING_ULPS = 64`. The value 64 is the `γ_n ≈ n u` factor
of the 64-term readout dot product. This term is about `4e-6` relative and negligible.

### Sensitivity (mutation test)

The same check is run with the tangent multiplied by `MUTATION = 0.99`, on the same data. For
every head and every field (`d`, `r`, `r_ln`, `r_blocks`) it must fail on at least one example.
It does, in all four cases.

The tolerance relative to the largest derivative, `max tol / max |f'(0)|` per field, over the 3
heads and the checked chunks:

| field      | parallel ioi   | sequential ioi | parallel induction_w | sequential induction_w |
|------------|----------------|----------------|----------------------|------------------------|
| `d`        | 0.017–0.021%   | 0.013–0.026%   | 0.013–0.017%         | 0.014–0.016%           |
| `r`        | 0.045–0.078%   | 0.054–0.079%   | 0.018–0.025%         | 0.013–0.029%           |
| `r_ln`     | 0.140–0.175%   | 0.265–0.327%   | 0.065–0.092%         | 0.099–0.131%           |
| `r_blocks` | 0.036–0.103%   | 0.048–0.097%   | 0.020–0.023%         | 0.014–0.030%           |

The largest is 0.33%, so a 1% error in any field is detected.

## `d'(0) = d(1)`

`y_frozen` is affine in α because the final-norm statistics are frozen and the readout is linear.
So `d(α) = α d(1)` exactly in real arithmetic. `d(1) = y_frozen(1) − y_clean` is a difference of
two pass values, each bounded by `|y_clean| + |d(1)|`. The test uses
`D1_ULPS · u · (max|y_clean| + max|d(1)|)` with `D1_ULPS = 16`. The observed error is at most
`3.6 u (max|y_clean| + max|d(1)|)` over all heads and cases, i.e. 1.7–3.6 in these units. The
earlier limit of 128 u was about 31 times the observation; it was tightened to 16 u after the
test passed on every case with that value.

## Relation to the finite doses: symmetric doses and Richardson extrapolation

The slope `b(α)` is a smooth function of α with `b(α) = b(0) + c₁ α + c₂ α² + …`. The symmetric
slope

    b_sym(α) = (b(α) + b(−α)) / 2 = b(0) + c₂ α² + c₄ α⁴ + …

removes all odd orders. It also cancels, to first order, any fixed rounding offset in `y_clean`,
whose effect on `b(α)` is odd in α. Richardson extrapolation removes the α² term:

    b_R(α) = (4 b_sym(α) − b_sym(2α)) / 3 = b(0) − 4 c₄ α⁴ + O(α⁶).

The test uses `SYM_DOSE = a = 0.02` and the doses ±a, ±2a and ±4a, computed with `signed_passes`
on the same chunks. Per head and per key (`b`, `b_ln`, `b_blocks`) it asserts two inequalities,
with no threshold taken from the data:

    |b_R(a) − b(0)|  ≤ Z s(b_R(a))  + T + Z s(E)
    |b_R(2a) − b(0)| ≤ Z s(b_R(2a)) + 16 (T + Z s(E))

The terms are:

- **Richardson truncation:** `E = (b_R(2a) − b_R(a)) / 15` estimates `4 c₄ a⁴` up to sign,
  because `b_R(2a) − b_R(a) = −60 c₄ a⁴`. `T = |E|`, and `s(E)` is the noise of that estimate.
  The truncation at 2a is 16 times the truncation at a.
- **Noise (first-order variance propagation).** Every quantity above is a fixed linear combination
  `Σ κ_α b(α)` of slopes at signed doses. One slope is perturbed by the per-example rounding errors
  `e` of the passes, to first order:

      δb = Σ_i [δd_i (v_i − v̄ − 2 b (d_i − d̄)) + (d_i − d̄) δv_i] / (N var(d))

  Here `δd = e_frozen − e_clean`, and `δv` is `e_full − e_frozen` (for `b`),
  `e_ln − e_frozen` (for `b_ln`) or `e_full − e_ln` (for `b_blocks`). This makes `δ(Σ κ_α b(α))`
  linear in the errors. The model treats the errors as independent across examples, passes and
  doses, with per-pass variance `σ_p²`. One exception: the error of `y_clean` is the same at every
  dose, so its coefficients are summed across doses before squaring. That is how the odd-in-α
  cancellation in `b_sym` is accounted for. The variance is `s² = Σ coef² σ_p²`.
- **The σ values.** `σ_p` for frozen, ln and full is the rms of the pooled sixth-difference noise
  samples divided by `g₆`, and `σ_clean = σ_ln` because `y_clean` is computed exactly as
  `y_ln(0)`.
- **Z.** `Z = SIGMA_ALLOWANCE = 5` was fixed before looking at the result. Each `δb` is a weighted
  sum over at least 72 examples, so its distribution is close to normal even though the
  per-example rounding is heavy-tailed. The two-sided 5σ probability is `5.7e-7` per comparison.
- `var(d) > 0` is asserted before every division.
- **What this check is for.** It guards against gross errors only: a `b(0)` from the wrong
  quantity, a wrong sign, or a missing term. It is not a precision test of `b(0)`, because the
  allowance depends on the rounding model and grows as `|b(0)|` shrinks.

This replaces an earlier worst-case (Cauchy–Schwarz) propagation. According to the review, that
version caught a 1% bias in `b(0)` in only 4 of 9 rows of a case.

Observed with the variance propagation:

- `|b_R(a) − b(0)|` is at most 0.37 of its allowance, and `|b_R(2a) − b(0)|` at most 0.13.
- The smallest relative bias of `b(0)` that the check rejects in both directions, computed from
  the allowances by bisection per row, is 0.02–0.97% in 35 of the 36 rows.
- The exception is parallel induction_w head (0, 2), key `b`, where `b(0) = 0.00116` is close to
  zero and a relative bias is not meaningful. It needs 3.75%.

The mutation test therefore uses the level that every row catches, `BIAS_MUTATION = 5%`. It
asserts that `b(0)·(1 ± 0.05)` fails the check in every row. A 1% bias is caught in 35 of 36 rows.

`Λ_exact = b(0) / b(1)` replaces `Λ = b(0.03) / b(1)`. It removes the `O(0.03)` first-order bias
of the smallest finite dose and that dose's rounding noise.

## Bookkeeping and zero dose

- The derivative bookkeeping `|y_clamped'(0) − y_ln'(0)|` was exactly 0 on the tiny models. It is
  tested only against `≤ BOOKKEEPING_TOL = 1e-5`.
- `zero_noise`, the primal `y_full(0)` against `y_clean`, is 0. At α = 0 the hook computes
  `z + 0 · (z̄ − z) = z` exactly, and the test asserts `== 0.0`, as for `measure`.

## Cost (measured)

These are wall-clock means over 10 repetitions on CPU with 2 threads, for one chunk:

- ioi: 24 sequences of 16 tokens
- induction_w: 32 sequences of 49 tokens

Two runs on the same shared machine, plain / finite dose / derivative:

| case | plain `Probe.run` | finite dose (1 run + LayerNorms) | derivative, one head (2 dual runs + LayerNorms) | ratio derivative / plain |
|---|---|---|---|---|
| parallel ioi | 131 / 114 ms | 134 / 117 ms | 537 / 298 ms | 4.1 / 2.6 |
| sequential ioi | 253 / 68 ms | 236 / 82 ms | 760 / 249 ms | 3.0 / 3.6 |
| parallel induction_w | 368 / 330 ms | 408 / 334 ms | 1534 / 1648 ms | 4.2 / 5.0 |
| sequential induction_w | 311 / 434 ms | 350 / 508 ms | 1010 / 1504 ms | 3.3 / 3.5 |

The absolute times vary by up to 3.7× between runs because the machine is shared. One head and
chunk in derivative mode costs 2.6–5.0 plain forward passes. That covers two model runs in dual
mode (the full pass and the clamped bookkeeping pass). A finite dose in `measure` also does two
model runs per head, chunk and dose.

## Limitations

- The full pass reads the residual stream through a temporary pre-hook on `probe.final_norm`,
  because `Probe.run` detaches it. If `Probe.run` turned `alpha` into a float, the tangent would be
  missing and `ForwardModeError` would be raised. If it ran the final norm without its pre-hooks,
  `replaced_resid` would raise `RuntimeError`.
- Derivative mode covers the mean-ablation direction `z̄ − z` only, not the random controls.
- It is first order only. It says nothing about curvature in α; use the finite doses for that.
- The rounding model of the finite-difference check (`PEAK_FACTOR = 2` on the empirical peak) is
  a model. It was checked on the tiny GPT-NeoX models of the tests, not on Pythia.
- `derivative` has no production guard against a tangent that is present but wrong, for example
  partly lost or scaled on its way through a hook. A missing tangent (`None`) raises
  `ForwardModeError`, but a wrong non-`None` tangent is caught only by the test-time
  finite-difference check, not at run time.
