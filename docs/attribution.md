# Attribution: who does the responding

`relaycw.attribution` splits the downstream response of one head into the parts that each later component contributes. It works per head site and per dose, on the same chunks, means and readout as `relaycw.measure`.

    from relaycw.attribution import AttributionProbe, attribute, ln_split, layer_totals

    with AttributionProbe(model) as probe:
        means = rc.mean_z(probe, data[task]["mu"])
        wmean = rc.unembed_mean(probe.unembed, n_vocab)
        by_layer = attribute(probe, task, data[task]["ev"], means, heads, wmean, doses=(1.0, 0.3), level="layer")
        by_head = attribute(probe, task, data[task]["ev"], means, heads, wmean, doses=(1.0, 0.3), level="head")
        splits, reason = ln_split(probe, task, data[task]["ev"], means, heads, wmean, doses=(1.0, 0.3))

`AttributionProbe` is a `relaycw.Probe` with one extra hook feature: it can clamp single head slices of a layer's head input `z` to their clean values (`run_sliced`). It is a drop-in `Probe`, so `mean_z`, `measure` and the other functions accept it. Do not keep a second `Probe` open on the same model while it runs.

## Components

A component is a `Component(kind, layer, head)` with `kind` `"attn"` or `"mlp"`. For a head in layer `l`, the downstream components (`downstream_components(probe, l, level)`) are exactly the writes that `Probe.downstream_clamps` clamps:

- sequential blocks: the MLP of layer `l` (it reads the attention output of layer `l`), then for every later layer the attention, then the MLP;
- parallel blocks: the MLP of layer `l` reads the same input as the attention and is not downstream, so the list starts at layer `l + 1`: attention, then MLP, per layer.

At `level="layer"` each later attention is one component (`head=None`, the whole `z` of that layer is clamped or released). At `level="head"` each later attention is split into one component per head (`head=h`, only the slice of head `h` is clamped or released); MLPs stay whole.

## Telescoping

`r_blocks = y_full − y_ln`. With `K` downstream components `c_1 … c_K` in the order above, pass `P_k` is the forward pass with the head replaced at dose α, `c_1 … c_k` released (recomputed) and `c_{k+1} … c_K` clamped to their clean values, final LayerNorm live:

- `P_0` has everything clamped. It is the bookkeeping pass and equals `y_ln` up to float summation order. The per-sample difference is `clamped_offset = P_0 − y_ln`, and `clamped_gap = max |clamped_offset|`;
- `P_K` has nothing clamped. It is the same computation as `y_full` (`final_gap = max |P_K − y_full|`, 0 in practice).

`attribute` fails closed. If `clamped_gap` exceeds `BOOKKEEPING_TOL` (1e-5, from `relaycw.gates`) for any chunk, it raises `AttributionError` and returns nothing. A gap that large means the clamp set misses a downstream write or the forward pass is not deterministic.

The contribution of `c_k` is `t_k = P_k − P_{k−1}` for `k ≥ 2`, and `t_1 = P_1 − y_ln`. The first part uses `y_ln` as its base so that the parts sum to `y_full − y_ln` exactly whenever `P_K = y_full`. It therefore also carries `clamped_offset`: `t_1 = (P_1 − P_0) + clamped_offset`. The readouts are converted to float64 before every difference, so the sum telescopes without fp32 cancellation error.

`Attribution.telescoping` has shape `(K, n)`, one row per component in order.

The order matters: a component's telescoping part is its effect given that every earlier component is already released and every later one is still clamped. The order is fixed (first downstream write first), so results are comparable across heads and doses.

Per head: at `level="head"` the heads of one layer are released one at a time, in head order, between the MLP before and the MLP after. Their parts sum to that layer's attention part at `level="layer"` (the endpoints are the same passes), which `layer_totals(components, values)` exposes: it sums head rows into `(kind, layer)` rows aligned with the layer-level components.

## Order-free summaries

For every component `u`:

- `single_release[u] = P(only u released) − P_0`: the effect of `u` when every other downstream write is clamped. Its base is the all-clamped pass `P_0`, not `y_ln`, so no row carries the bookkeeping offset;
- `single_clamp[u] = y_full − P(only u clamped)`: what is lost when only `u` is frozen.

Neither depends on an order. Relations to the telescoping parts:

- the first single release is `P_1 − P_0`, so `t_1 = single_release[c_1] + clamped_offset`;
- with two or more components, the last telescoping part equals the last single clamp exactly (both are `y_full − P_{K−1}`);
- with one component, `t_1 − single_clamp[c_1] = clamped_offset`, because the telescoping part has base `y_ln` and the single clamp has base `P_0`.

The passes `P(only c_1 released) = P_1` and `P(only c_K clamped) = P_{K−1}` are reused from the telescoping sequence, not recomputed. The cost is `3K` forward passes per chunk, head and dose: `y_full`, `P_0 … P_K`, `K − 1` single releases and `K − 1` single clamps.

## Interaction remainder

The order-free parts do not add up to `r_blocks` when components interact (a later layer reads what an earlier one wrote). The remainder is reported per sample, by construction:

- `release_interaction = r_blocks − Σ_u single_release[u]`
- `clamp_interaction = r_blocks − Σ_u single_clamp[u]`

Exactly: `release_interaction = clamped_offset + [(P_K − P_0) − Σ_u (P(only u released) − P_0)]` and `clamp_interaction = clamped_offset + [(P_K − P_0) − Σ_u (P_K − P(only u clamped))]`, with `P_K = y_full`.

On a non-interacting path, the effect of releasing any component does not depend on which others are released. There, both brackets vanish and **both remainders equal `clamped_offset` per sample**, so `|remainder| ≤ clamped_gap ≤ 1e-5`, independent of `K`. The final LayerNorm is live in every pass, so a real network is never exactly non-interacting. The test builds one that is: every downstream write but one has zero output weights. A remainder well above `clamped_gap` means the response is produced jointly by several components, and no single component owns it.

## Split of r_LN into a mean part and a sigma part

Ported from `round17_pythia.measure` (`rmu`, `rsg`) and `round17_pythia.Probe.ln_sigma`. With `x = resid + α · head_write` and the clean statistics `(μ, σ)`:

- `y_frozen = readout(LN(x; μ, σ))`
- `y_sigma = readout(LN(x; mean(x), σ))`: live mean, frozen scale
- `y_ln = readout(LN(x; mean(x), sd(x)))`

`r_ln_mu = y_sigma − y_frozen` (`rmu`), `r_ln_sigma = y_ln − y_sigma` (`rsg`), and `r_ln = r_ln_mu + r_ln_sigma = y_ln − y_frozen`. The differences are taken in float64, so the sum holds to rounding; `Passes.r_ln` subtracts in fp32 and can differ from `LnSplit.r_ln` by a few fp32 ulps of `y`.

`ln_split` validates the doses first and then returns `(splits, None)`. If the final norm has no mean statistic (its `NormFreeze` is not `LayerNormFreeze`, for example an RMSNorm), it returns `(None, reason)` and computes nothing.

## Edge cases

- A head with no downstream component (the last layer of a parallel model) has `K = 0`: `telescoping`, `single_release` and `single_clamp` have shape `(0, n)`, and both interaction remainders equal `r_blocks`, which is then `y_full − y_ln`, only float summation noise. This case costs 2 passes.
- The last layer of a sequential model has one component, its own MLP. Its single release and single clamp are equal, its telescoping part differs from them by `clamped_offset`, and both remainders equal `clamped_offset`.
- α = 0 gives zero parts, `r_blocks` and `clamped_offset` everywhere (tested to 1e-6).
- When every head of a layer is clamped, the clamp is applied to the whole `z` of that layer, as in `Probe.downstream_clamps`, so the layer-level and head-level passes are identical.
- At `level="head"`, `K` grows by `n_heads − 1` per later layer, and the cost (`3K`) grows with it.
- `AttributionProbe.run_sliced` raises `ValueError` when a slice clamp targets a layer that `replace` or `add` also touches in the same call. The slice clamp is applied after them and would silently overwrite their result.
- Unknown levels, negative or empty doses, and an empty chunk list raise `ValueError`. A clamped gap above `BOOKKEEPING_TOL` raises `AttributionError`.
- fp32 and eager attention only, as for every `Probe`.
