# Sites

`relaycw.sites` generalizes the instrument from one attention head to other components. A *site* is a quantity `q` inside the model. The site is perturbed by the dose replacement

    q -> q + alpha * (qbar - q)

where `qbar` is the mean of `q` over a reference batch (per chunk key and per position, as for heads), and `alpha` is the dose. The four passes, `d`, `r`, `r_LN`, `r_blocks`, the bookkeeping gate, the zero-dose noise and the linearity check are the same as in `relaycw.passes.measure` (see the README).

## What each site defines

| piece | meaning |
|---|---|
| `stream` | the recorded tensor the site lives in: `("z", L)`, `("mlp", L)`, `("hidden", L)` or `("resid", L)` |
| `quantity(probe, x)` | `q`, extracted from the stream tensor `x` |
| `mean(probe, stream_means)` | `qbar`, the same extraction applied to the reference mean of the stream |
| `write(probe, x, xbar)` | the change in the residual stream caused by `q -> qbar` (dose 1), used for `y_frozen = LN_frozen(resid + alpha * write)` and `y_ln = LN(resid + alpha * write)` |
| `perturbed(probe, ids, xbar, alpha, clamps=None)` | the hooked rerun with the replacement; with `clamps` it is the bookkeeping pass |
| `clamp_from(parallel)` | `(first clamped attention layer, first clamped MLP layer)`; every later attention input `z` and MLP output is clamped to its clean value in the bookkeeping pass |

## Streams

| stream | GPT-NeoX module | hook |
|---|---|---|
| `("z", L)` | input of `layers[L].attention.dense` (concatenated head outputs) | `Probe` pre-hook |
| `("mlp", L)` | output of `layers[L].mlp` | forward hook |
| `("hidden", L)` | input of `layers[L].mlp.dense_4h_to_h` (activation after the nonlinearity) | forward pre-hook |
| `("resid", L)` | output of `layers[L]`, the residual stream after block `L` | forward hook |

## Site types

Notation: `W_O` is the attention output projection of layer `L` (`[d_model, d_model]`), `W_out` the MLP output projection (`[d_model, d_mlp]`), `s` the slice of head `h`.

| site | quantity `q` | write (dose 1) | clamped attention layers | clamped MLP layers, parallel | clamped MLP layers, sequential |
|---|---|---|---|---|---|
| `HeadSite(L, h)` | `z[..., s]` | `(zbar[..., s] - z[..., s]) @ W_O[:, s].T` | `> L` | `> L` | `>= L` |
| `AttentionSite(L)` | `z` (all heads of layer `L`) | `(zbar - z) @ W_O.T` | `> L` | `> L` | `>= L` |
| `MLPSite(L)` | MLP output `m` | `mbar - m` | `> L` | `> L` | `> L` |
| `NeuronSite(L, n)` | hidden activation `a[..., n]` | `(abar[..., n] - a[..., n]) * W_out[:, n]` | `> L` | `> L` | `> L` |
| `DirectionSite(L, u, positions)` | `<h, u>` with `h` the residual after block `L`, at `positions` | `(qbar - q) * u` at `positions`, zero elsewhere | `> L` | `> L` | `> L` |

Why the clamp sets differ:

- In a sequential GPT-NeoX block the MLP reads `LN(h + attn)`, so an attention site of layer `L` is read by the MLP of the same layer. That MLP is clamped. In a parallel block the MLP reads `LN(h)`, so only layers after `L` read the change.
- An MLP site (whole output or one neuron) is written after its own layer's attention has run, in both block types. Only layers after `L` read it.
- A direction site is the output of block `L`. Only layers after `L` read it.

`HeadSite` uses the same hook path and the same arithmetic as `relaycw.passes.measure`, and gives bit-for-bit the same `Passes`, bookkeeping, zero-dose noise and linearity. `AttentionSite` uses the same replacement on every head slice of the layer.

`DirectionSite` normalizes `u` to unit length, so that `<h', u> = q + alpha * (qbar - q)` after the replacement. `positions=None` means every position. Negative positions count from the end of the sequence. A position that repeats after this resolution is an error. `qbar` is the per-position mean of `<h, u>` over the reference batch, so a probe or SAE direction can be passed as is. Because `qbar` is per position, the reference sequences and the evaluation sequences of one chunk key must have the same length; otherwise `write` and the replacement raise `ValueError` instead of reading the wrong mean rows. The stream tensor must be `[batch, positions, d_model]` and its mean `[positions, d_model]`.

The layer of a direction site is a block index `0 <= L < n_layers`: the site sits on the output of block `L`. A direction on the embedding output, before block 0, is not supported.

`SiteProbe.run_sites` checks every captured or edited stream: the kind must be known (edits are allowed on `mlp`, `hidden` and `resid` only; `z` is changed through `replace`), and the layer must be an integer in `[0, n_layers)`. Anything else raises `ValueError`.

## API

- `SiteProbe(model)` is a `Probe` with three more hook sets (MLP hidden activations, MLP outputs, block outputs). Idle, every hook returns `None`, and the model output is bit-for-bit the output without hooks.
- `SiteProbe.run_sites(ids, capture=(), edit=None, record=False, replace=None, mean_z=None, alpha=1.0, clamp_z=None, clamp_mlp=None)` runs one forward pass and returns `(resid, record, streams)`, with the captured streams in `streams`.
- `site_means(probe, chunks, sites)` returns `{chunk_key: {stream: mean}}`. For `("z", L)` it is bit-for-bit `relaycw.mean_z`.
- `measure_sites(probe, task, chunks, means, sites, wmean, doses=(1.0,))` returns one `SiteResult` per site, with `site`, `passes[alpha]` (a `relaycw.Passes`), `bookkeeping[alpha]`, `zero_noise` and `linearity`. `relaycw.summarize_doses(result.passes)` works on them as on head results. `relaycw.bookkeeping_error` and `relaycw.bookkeeping_gate` read only the `.bookkeeping` attribute of each result; their type hints currently name `HeadResult`.
- `head_sites(heads)` turns `(layer, head)` pairs into `HeadSite`s.
- `site_clamps(probe, record, site)` builds the clamp dictionaries from a clean record.

`site_means` and `measure_sites` need a `SiteProbe` and raise `TypeError` for a plain `Probe`.

## Example on a tiny model

```python
import torch
import relaycw as rc
from relaycw.sites import (
    AttentionSite,
    DirectionSite,
    HeadSite,
    MLPSite,
    NeuronSite,
    SiteProbe,
    measure_sites,
    site_means,
)

model = rc.tiny_gpt_neox(parallel=False)
data = rc.build_data(rc.Enc(None, n_vocab=256, bos=0), (130, 256))
task = "ioi"
u = torch.randn(64, generator=torch.Generator().manual_seed(0))
sites = [HeadSite(1, 2), AttentionSite(1), MLPSite(1), NeuronSite(1, 7), DirectionSite(1, u, positions=(-1,))]

with SiteProbe(model) as probe:
    wmean = rc.unembed_mean(probe.unembed, 256)
    means = site_means(probe, data[task]["mu"], sites)
    results = measure_sites(probe, task, data[task]["ev"], means, sites, wmean, doses=(0.0, 0.03, 1.0))

for res in results:
    row = rc.summarize_doses(res.passes)["doses"][1.0]
    print(res.site, round(row["rho"], 3), round(row["rho_blocks"], 3), res.zero_noise, max(res.bookkeeping.values()))
```

## Tests

`tests/test_sites.py` checks, on parallel and sequential tiny models and both tasks:

- `HeadSite` against `relaycw.measure`, with `np.array_equal` on every part and equal bookkeeping, zero-dose noise and linearity, at doses 0, 0.03 and 1;
- the bookkeeping gate (`< 1e-5`) at doses 0.03 and 1 and zero-dose noise exactly 0 for every new site type, with nonzero `d`;
- that `|d|` at dose 0 is at most `1e-5` (it is the difference between the frozen-statistics and the live final LayerNorm, of order `1e-7`);
- that the bookkeeping gate fails when the same-layer MLP clamp of a sequential attention site is left out, and when the clamp set of an MLP, neuron or direction site starts one layer late for attention, for MLPs or for both, in parallel and sequential blocks;
- that a direction site refuses a mean whose shape does not match the inputs, and that `run_sites` refuses unknown stream kinds and out-of-range layers;
- that an idle `SiteProbe` leaves the logits `torch.equal` to the model without hooks;
- constructed models with known answers. The final LayerNorm is replaced by an identity, used by both the live and the frozen pass, so `r_LN = 0` exactly. The block after the site is made into `x -> x + k x` (attention muted, MLP linear with gain `k`). `k = 0.5` gives `rho = +1` and `c_dr = 0.5`, `k = -0.5` gives `rho = -1` and `c_dr = -0.5`, and a muted block gives no response (`coupling_stats` rho exactly 0, `max |r| < 1e-5`). The linear MLP placed in the same layer as an attention site gives `rho = +1` in sequential blocks and no response in parallel blocks. A direction site in the last layer gives `r = 0` exactly.

In the constructed model for the neuron site, the neuron's output column is multiplied by 16. With the original column, the direct effect at α = 0.25 has an rms of about 0.004 while `|y|` reaches about 22. Float32 rounding of `y` then shifts `c_dr` by about 8e-5, which is above the 5e-5 tolerance. With the gain the shift is below 5e-6.

The bookkeeping margin in the constructions is thin, by nature. The bookkeeping error is float32 rounding of `y`. It was measured at 1 to 6 ulps of `max |y|` in every construction and in every regular-model case. Without a final LayerNorm the residual stream is not normalized, so with the identity final map `max |y|` reaches 28.9 (largest with the `k = +0.5` reader, which multiplies the residual by 1.5), against at most about 6 in the tiny models with their LayerNorm. Across the downstream-reader constructions the observed bookkeeping error is at most 6.7e-6 against the absolute `1e-5` gate. The largest values, 3.8e-6 to 6.7e-6, occur where `max |y|` is largest (the `k = +0.5` reader, and the null reader on induction). The `k = -0.5` reader halves the residual and stays at or below 4.9e-6, and the direction sites in front of a muted block give exactly 0. The relative error is at the float32 floor, and no construction change lowers it. Rescaling `y` would widen the margin only by making the absolute gate more lenient relative to the signal, which loosens the tolerance in effect. The margin is therefore kept as it is. The runs are deterministic (fixed seeds, CPU), so the margin is thin but stable.

The null constructions recompute the forward pass, so `r` there is float32 rounding (below `1e-5`), not an exact zero, except for the last-layer direction site. `corr` of rounding noise has no meaning, so these tests use `coupling_stats`, whose `rho` is 0 when `E[r²] / E[d²] < 1e-6`, as in `relaycw.calibration`.
