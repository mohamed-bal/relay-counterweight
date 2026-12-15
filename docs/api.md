# API

All measurement functions take the same leading arguments:

- `probe`: a `relaycw.Probe` attached to the model
- `task`: `"ioi"` or `"induction_w"`
- `chunks`: a list of chunks from `build_data(...)[task][split]`
- `means`: the result of `mean_z(probe, reference_chunks)`
- `heads`: a list of `(layer, head)` pairs (most functions)
- `wmean`: `unembed_mean(probe.unembed, n_vocab)`, used by the induction readout

## models

- `load_pythia(repo, step, device="cpu", dtype=torch.float32, attn="eager")` loads a GPT-NeoX checkpoint in fp32 with eager attention. Any other dtype or attention raises `PrecisionError` before anything is loaded.
- `tiny_gpt_neox(parallel, scale=8.0, seed=0)` builds the small random GPT-NeoX model used by the tests.
- `require_precision(dtype, attn)` and `check_model(model)` are the precision guard.
- `setup_torch()` disables autograd globally and turns TF32 off.
- `Adapter` is the interface a model family must provide. `GPTNeoXAdapter` implements it, and `adapter_for(model)` picks the adapter from `model.config.model_type`.

## probe

- `Probe(model)` registers the hooks. Use it as a context manager, or call `close()` to remove the hooks.
- `Probe.run(ids, record=False, replace=None, mean_z=None, alpha=1.0, add=None, clamp_z=None, clamp_mlp=None)` runs one forward pass. It returns the residual stream before the final LayerNorm and, if `record=True`, the head inputs `z` and the MLP outputs of every layer.
- Outside `run`, the hooks see `neutral_state()` and change nothing.
- `Probe.stats`, `Probe.ln_frozen` and `Probe.ln_live` compute the final LayerNorm statistics, the LayerNorm with frozen statistics, and the live LayerNorm.
- `Probe.head_write(rec, means, head)` is the residual write of `z̄ − z` for one head.

## passes

- `mean_z(probe, chunks)` returns the mean head input per chunk key.
- `select_heads(probe, task, chunks, means, wmean, k=8)` returns the k heads with the largest frozen damage `E[d²]`, together with the damage matrix.
- `measure(probe, task, chunks, means, heads, wmean, doses=(1.0,))` returns one `HeadResult` per head. Each has `passes[alpha]` (a `Passes` with `d`, `r`, `r_ln`, `r_blocks`, `y_clean`), `bookkeeping[alpha]`, `zero_noise` and `linearity`.

## controls

- `measure_controls(probe, task, chunks, means, heads, wmean, kinds=CONTROLS, draws=3, seed=1803)` returns one `ControlResult` per head, with `controls[kind][draw]` (a `Passes`), `scale`, `bookkeeping` and `norm_error`.

## readout

- `corr`, `coupling`, `slope`, `kappa`, `dose_ratio` and `coupling_stats` are the statistics.
- `summarize(passes)` gives the statistics for one `Passes`.
- `summarize_doses(result.passes)` gives them for every dose, plus `Λ` for `b`, `b_ln` and `b_blocks`.
- `specificity(head_summary, {kind: [draw_summaries]}, key="rho_blocks")` gives `S` per control kind.

## gates

- `calibration()` runs the constructed relay, counterweight and null networks.
- `stat_gate()` runs the correlation calibration.
- `bookkeeping_error(results)` and `bookkeeping_gate(results, tol=1e-5)` check the bookkeeping identity.
- `null_gate(probe, task, chunks, means, wmean)` returns the error and scale for ablating a head in the last layer.

## stats

- `groups_for(task, chunks)` gives one prompt label per row of a `Passes`.
- `bootstrap_passes(passes, groups=...)` and `bootstrap_dose_ratio(small, full, groups=...)` give guarded point estimates, group bootstrap intervals, leave-one-group-out ranges and the top-1% share. `groups` is required; pass `None` only when the rows are independent.
- `guarded_rho`, `guarded_coupling`, `guarded_slope` and `guarded_dose_ratio` return a `Guarded` value or a reason.
- `to_jsonable` and `dumps` give strict JSON.
- Details: `docs/statistics.md`.
