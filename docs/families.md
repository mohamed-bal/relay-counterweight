# Model families

`relaycw.families` adds adapters for GPT-2 and for the Llama family (Llama, Mistral, Qwen2, Gemma). `import relaycw` calls `register_family_adapters()`, so `Probe(model)` picks the adapter from `model.config.model_type`. By default it does not replace an adapter already registered for one of these model types (for example one registered by the user with `relaycw.register_adapter`); `register_family_adapters(overwrite=True)` replaces it. It returns the model types it registered.

| `model_type` | adapter | final-norm freeze |
|---|---|---|
| `gpt2` | `GPT2Adapter` | `LayerNormFreeze` |
| `llama` | `LlamaFamilyAdapter` | `RMSNormFreeze` |
| `mistral` | `LlamaFamilyAdapter` | `RMSNormFreeze` |
| `qwen2` | `LlamaFamilyAdapter` | `RMSNormFreeze` |
| `gemma` | `GemmaAdapter` | `GemmaRMSNormFreeze` |

Measurement is fp32 with eager attention only. Every adapter calls `relaycw.models.check_model(model)` in its constructor, so a bf16/fp16 model or an sdpa/flash model raises `PrecisionError`. See R19.0c and R19.0d in the research registry: bf16 is off by 0.4–0.9 nats, fp16 gives NaN on the eager path, and the AOTriton sdpa backward computes wrong gradients.

All five families are sequential (`parallel = False`): the MLP of layer `l` reads the residual after attention of layer `l`, so `downstream_clamps` clamps the MLP of the head's own layer.

The norm formulas below were checked against the forward code of transformers 5.21.0 (`models/*/modeling_*.py`). With the `kernels` package absent, `@use_kernel_forward_from_hub("RMSNorm")` leaves the Python forward in place; if `kernels` is installed and a model is kernelized, the parity test is the check to rerun.

## GPT-2

Hooked modules, for block `h[l]` of `model.transformer`:

- `head_output(l)`: `h[l].attn.c_proj`. Its input is the merged head output `z` of width `n_head * head_dim` (head-major, `attn_output.reshape(..., -1)`).
- `mlp(l)`: `h[l].mlp`; its output is the MLP write to the residual.
- `mlp_hidden(l)`: `h[l].mlp.c_proj`; its input is the activation `act(c_fc(x))`.
- `final_norm`: `transformer.ln_f` (`nn.LayerNorm`).
- `layer_module(l)`: `h[l]`.
- `unembed`: `lm_head.weight`, `[vocab, d_model]`.

GPT-2 uses `Conv1D`, which stores its weight as `[in, out]` and computes `x @ W + b`. `out_weights[l]` and `mlp_out_weight(l)` therefore return `c_proj.weight.T`, which is `[d_model, n_head * head_dim]` and `[d_model, d_mlp]`, the `nn.Linear` convention the probe expects. `out_weights` is a property, so it follows the current parameters, and `Probe.out_weights` reads it from the adapter on every use, so moving the model or reassigning its weights after the probe is built is safe.

Final norm frozen: `LayerNormFreeze`, `stats(x) = (μ, σ)` with `μ = mean(x)`, `σ = sqrt(var(x) + eps)` (biased variance), and `frozen(x, (μ, σ)) = (x − μ) / σ · weight + bias`.

## Llama, Mistral, Qwen2

Hooked modules, for decoder layer `layers[l]` of `model.model`:

- `head_output(l)`: `layers[l].self_attn.o_proj`. Its input is `z` of width `num_attention_heads * head_dim`, head-major.
- `mlp(l)`: `layers[l].mlp`; output `down_proj(act(gate_proj(x)) * up_proj(x))`.
- `mlp_hidden(l)`: `layers[l].mlp.down_proj`; its input is `act(gate_proj(x)) * up_proj(x)`, width `intermediate_size`.
- `mlp_out_weight(l)`: `down_proj.weight`, `[d_model, d_mlp]`.
- `out_weights[l]`: `o_proj.weight`, `[d_model, n_heads * d_head]`.
- `final_norm`: `model.norm` (RMSNorm).
- `unembed`: `lm_head.weight`.

`d_head` is read from `self_attn.head_dim`, so a config with an explicit `head_dim` is handled. The adapter checks that `o_proj` reads `n_heads * d_head` features and raises `ValueError` otherwise.

Final norm in transformers 5.21.0 (Llama, Mistral, Qwen2 are identical):

```
variance = x.float().pow(2).mean(-1, keepdim=True)
out = weight * (x * rsqrt(variance + variance_epsilon)).to(input_dtype)
```

Frozen (`RMSNormFreeze`): there is no mean statistic. `stats(x) = (s,)` with `s = rsqrt(mean(x²) + eps)` per position, and `frozen(x, (s,)) = weight * (x * s)`. In fp32 the casts are no-ops, the operation order is the same as the live forward, and `frozen(x, stats(x))` equals the live norm bit for bit on the tiny models. For fixed `s` the map is linear in `x` (no bias).

## Gemma

Same modules as the Llama family (`GemmaAdapter` subclasses `LlamaFamilyAdapter`). Differences:

- `GemmaRMSNorm` stores `weight` as an offset initialised to zero and multiplies by `1 + weight`, after the normalisation and in float32:

  ```
  out = (x.float() * rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps)) * (1.0 + weight.float())
  ```

  Frozen (`GemmaRMSNormFreeze`): `stats` as above (`eps` is read from `module.eps`), `frozen(x, (s,)) = (x * s) * (1 + weight)`.
- `head_dim` is a config field (256 by default) and need not equal `hidden_size / num_attention_heads`, so `n_heads * d_head` can differ from `d_model`. `z` and `o_proj` have width `n_heads * d_head`; the residual has width `d_model`.
- The embedding is multiplied by `sqrt(hidden_size)` inside `embed_tokens`. This happens before the first layer and does not affect the hooks.

## Grouped-query attention

Llama, Mistral, Qwen2 and Gemma share each key/value head across `num_attention_heads / num_key_value_heads` query heads. The probe acts on `z`, the per-query-head output that enters `o_proj`, so a "head" is a query head: replacing head `h` changes only the slice `z[..., h * d_head:(h + 1) * d_head]` and its write `o_proj.weight[:, slice]`. The shared key/value projections are not touched. `adapter.n_kv_heads` records the number of key/value heads for reference; nothing in the measurement uses it.

## Tiny models

`relaycw.families.tiny_model(family, scale=8.0, seed=0)` (or `tiny_gpt2`, `tiny_llama`, `tiny_mistral`, `tiny_qwen2`, `tiny_gemma`) builds a random model in code, with no download:

| | GPT-2 | Llama / Mistral / Qwen2 | Gemma |
|---|---|---|---|
| vocab | 256 | 256 | 256 |
| d_model | 64 | 64 | 64 |
| layers | 4 | 4 | 4 |
| query heads | 4 | 4 | 4 |
| key/value heads | 4 | 2 (GQA) | 2 (GQA) |
| head_dim | 16 | 16 | 24 (4 × 24 = 96 ≠ 64) |
| d_mlp | 256 | 256 | 256 |
| positions | 128 | 128 | 128 |

All use `attn_implementation="eager"`, float32, dropout 0, untied unembedding, `pad_token_id=None` (so token 0, the test BOS, has a normal embedding). Mistral has `sliding_window=None` and Qwen2 `use_sliding_window=False`. After the default initialisation every parameter that is not a norm parameter is multiplied by `scale` (as `tiny_gpt_neox` does), so heads have large effects, and every norm parameter gets `0.1 · N(0, 1)` added (generator seeded with `seed + 1`), so the final norm weight (and the LayerNorm bias) are not trivial and the frozen-norm formula is tested with a real weight. The default initialisation runs under `torch.random.fork_rng`, and the norm noise uses a local generator, so building a tiny model leaves the global torch RNG state unchanged; the same `seed` gives the same parameters. With the same seed, tiny Llama and tiny Mistral are the same network: with the sliding window off, the two architectures coincide.

## Tests

`tests/test_families.py`, parametrized over the five families:

- `register_family_adapters` maps every model type, keeps a user adapter by default and replaces it with `overwrite=True`; the tests restore `relaycw.models.ADAPTERS` afterwards;
- `tiny_model` leaves the global torch RNG state unchanged and is deterministic in `seed`;
- the precision guard refuses bf16, fp16 and sdpa models;
- in neutral state the logits are `torch.equal` to the model without hooks, and `probe.run` followed by the final norm and the unembedding reproduces them;
- adapter layout: weight shapes, `z` width, and `head_output` / `mlp_hidden` modules agree with `out_weights` / `mlp_out_weight`;
- frozen-norm parity with the live norm: `torch.equal` for the four RMSNorm families, < 1e-5 for GPT-2's LayerNorm; linearity in `x` for fixed stats;
- bookkeeping gate (`bookkeeping_error < 1e-5`) for both tasks on `build_data(Enc(None, n_vocab=256, bos=0), (130, 256))`, the top 4 heads from `select_heads`, doses `(0.03, 1.0)`; the test also requires non-zero `E[d²]`, `d` and `r_blocks`, so it is not vacuous;
- head-site arrays `d`, `r`, `r_ln`, `r_blocks` of the top 2 heads at dose 1.0 are unchanged (≤ 1e-6) when the evaluation chunks are re-chunked to batches of 16 in the same example order (the original batches are 32 for induction and 24 for IOI). These measurements run with one torch thread: with 4 threads, CPU matmul kernels split work by batch shape and Llama/Mistral IOI differ by 1.8e-6, so batch-size invariance at 1e-6 holds only for single-threaded fp32 runs.

## Slow tests (real checkpoints)

`test_smallest_public_checkpoint_neutral_and_parity` is marked `slow` and is skipped unless `--runslow` is passed. It loads the checkpoint offline from the cache under `HF_HOME` (set by `conftest.py`), checks neutral-state logits and frozen-norm parity. On a real checkpoint the parity bound is relative: the largest absolute difference between the frozen and the live norm must stay below 1e-5 times max(1, largest absolute norm output), because the two compute the same formula in a different order and float32 rounding scales with the size of the output. Repo ids:

| family | repo id | weights |
|---|---|---|
| GPT-2 | `openai-community/gpt2` | real, 124M |
| Llama | `HuggingFaceTB/SmolLM2-135M` | real, 135M (`model_type` `llama`, GQA) |
| Mistral | `hf-internal-testing/tiny-random-MistralForCausalLM` | random, tiny |
| Qwen2 | `Qwen/Qwen2.5-0.5B` | real, 0.5B (`model_type` `qwen2`, GQA) |
| Gemma | `fxmarty/tiny-random-GemmaForCausalLM`, revision `ca53c1ebb8b142110b71662d702e4923e5426cb4` | random, tiny (`model_type` `gemma`) |

There is no small Mistral or Gemma (v1) release with real weights; the smallest real Gemma v1 checkpoint is `google/gemma-2b` (gated, 2.5B). First run (2026-12-15, Windows, transformers 5.21.0, after downloading the checkpoints): Llama, Mistral and Qwen2 passed. GPT-2 failed the earlier absolute bound with 1.53e-5, exactly 2^-16, which is one float32 rounding step for values between 128 and 256; the bound is now relative, as above. The Gemma repo id first listed here, `hf-internal-testing/tiny-random-GemmaForCausalLM`, is not publicly available on the Hub (HTTP 401 without a token); it was replaced by the repository above, pinned to its commit. Rerun after both changes: all five passed. GPT-2's ratio was 6.7e-8, below float32 machine epsilon (1.19e-7); with the same 2^-16 difference this puts its largest norm output near 228, inside the 128–256 range. The four RMSNorm families gave exactly 0.
