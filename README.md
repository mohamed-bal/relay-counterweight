# relaycw

`relaycw` measures how the rest of a transformer responds when one component is perturbed. The first supported component is one attention head in a GPT-NeoX (Pythia) model.

The question it answers: when a head's output is pushed toward its mean, do the downstream layers pass the change on (relay) or push back against it (counterweight)?

## What it measures

For a head with output `z` (its slice of the input to the attention output projection), the instrument replaces `z` by

    z + α (z̄ − z)

Here `z̄` is the mean of `z` over a separate reference batch, and `α` is the dose. `α = 1` is mean ablation.

On the evaluation inputs it computes a scalar task readout `y` in four passes:

| pass       | head replaced | later writes            | final LayerNorm statistics |
|------------|---------------|-------------------------|----------------------------|
| `y_clean`  | no            | clean                   | clean                      |
| `y_frozen` | yes           | clamped to clean values | frozen at clean            |
| `y_ln`     | yes           | clamped to clean values | recomputed                 |
| `y_full`   | yes           | recomputed              | recomputed                 |

From the four passes:

- direct effect: `d = y_frozen − y_clean`
- downstream response: `r = y_full − y_frozen`, split into
  - `r_LN = y_ln − y_frozen` (the final LayerNorm)
  - `r_blocks = y_full − y_ln` (the later blocks)

Reported per head and per dose (`relaycw.summarize`):

- `rho = corr(d, r)`, and likewise `rho_ln` and `rho_blocks`
- `c_dr = E[d r] / E[d²]`, and likewise `c_dr_ln` and `c_dr_blocks`
- the dose slope `b(α) = cov(d, r) / var(d)`, and likewise `b_ln` and `b_blocks`
- `Λ = b(0.03) / b(1)` (`relaycw.summarize_doses`)
- `κ = −(2 E[d r] + E[r²]) / E[d²] = 1 − E[(d + r)²] / E[d²]`, a diagnostic only
- `damage_frozen = E[d²] / var(y_clean)`

`rho = +1` is a pure relay, `rho = −1` a pure counterweight, and `rho = 0` means no linear response.

### Matched random control

The same head is perturbed by random directions instead of `z̄ − z` (`relaycw.measure_controls`):

| kind      | direction                                  | size                                                              |
|-----------|--------------------------------------------|-------------------------------------------------------------------|
| `rot_n`   | random rotation of `z̄ − z` in head space   | write norm matched to the natural perturbation at every position  |
| `gauss_n` | Gaussian                                   | write norm matched to the natural perturbation at every position  |
| `rot_d`   | random rotation of `z̄ − z` in head space   | rescaled so that `E[d²]` matches the natural perturbation         |
| `gauss_d` | Gaussian                                   | rescaled so that `E[d²]` matches the natural perturbation         |

The specificity is `S = rho(head) − rho(control)`, averaged over draws (`relaycw.specificity`). By default it is computed on `rho_blocks`, as in the source scripts.

### Gates

- **Bookkeeping** (`relaycw.bookkeeping_gate`): a pass with the head replaced and every later write clamped to its clean value must reproduce `y_ln` to within `1e-5` in fp32.
- **Calibration** (`relaycw.calibration`): constructed relay, counterweight and null networks must give `rho = +1`, `−1` and `0` at α ∈ {0.25, 0.5, 0.75, 1}.
- `relaycw.stat_gate` and `relaycw.null_gate` are also available.

## Modules

| module | what it adds | documentation |
|---|---|---|
| `relaycw` (core) | probe, the four passes, doses, readouts, random controls, gates, IOI and induction tasks, GPT-NeoX adapter | [`docs/api.md`](docs/api.md), [`docs/source_map.md`](docs/source_map.md) |
| `relaycw.derivative` | the α → 0 limit measured exactly by forward-mode differentiation, with calibration networks and a finite-difference check | [`docs/derivative.md`](docs/derivative.md) |
| `relaycw.sites` | the instrument on other components: attention, MLP, single neurons, directions | [`docs/sites.md`](docs/sites.md) |
| `relaycw.attribution` | which later component carries the response, with an exact telescoping split and a mean/sigma split of the LayerNorm term | [`docs/attribution.md`](docs/attribution.md) |
| `relaycw.matched_controls` | controls that keep one property of the head's perturbation and break another | [`docs/matched_controls.md`](docs/matched_controls.md) |
| `relaycw.stats` | confidence intervals, guarded ratios, influence diagnostics, strict JSON output | [`docs/statistics.md`](docs/statistics.md) |
| `relaycw.families` | GPT-2, Llama, Mistral, Qwen2 and Gemma adapters with exact RMSNorm freezing | [`docs/families.md`](docs/families.md) |

## Precision

Measurement runs in **fp32 with eager attention only**. bf16 and fp16 change Pythia-160m losses by 0.4–0.9 nats or give NaN. On the AMD GPU used in the source research, the AOTriton sdpa backward computed wrong gradients. `relaycw.load_pythia` and `relaycw.Probe` raise `PrecisionError` if they are asked for bf16, fp16, sdpa or any other non-eager attention, or if the model has non-fp32 parameters.

## Install

    pip install -e .[dev]

Dependencies: `torch`, `numpy`, `transformers`. Development: `pytest`, `ruff`.

## Usage on a tiny random model (no download)

```python
import relaycw as rc

model = rc.tiny_gpt_neox(parallel=True)
data = rc.build_data(rc.Enc(None, n_vocab=256, bos=0), (130, 256))
task = "ioi"

with rc.Probe(model) as probe:
    means = rc.mean_z(probe, data[task]["mu"])
    wmean = rc.unembed_mean(probe.unembed, 256)
    heads, _ = rc.select_heads(probe, task, data[task]["sel"], means, wmean)
    results = rc.measure(probe, task, data[task]["ev"], means, heads[:2], wmean, doses=rc.DOSES)
    controls = rc.measure_controls(probe, task, data[task]["ev"], means, heads[:2], wmean)

for res, ctl in zip(results, controls):
    summary = rc.summarize_doses(res.passes)
    head = summary["doses"][1.0]
    draws = {kind: [rc.summarize(p) for p in ctl.controls[kind]] for kind in rc.CONTROLS}
    print(res.head, head["rho"], head["rho_blocks"], summary["dose_ratio"], rc.specificity(head, draws))
    print("bookkeeping gate:", rc.bookkeeping_gate([res]))
```

## Usage on Pythia (downloads the model and tokenizer)

```python
import relaycw as rc
from transformers import AutoTokenizer

rc.setup_torch()
tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-70m", revision="step143000")
data = rc.build_data(rc.Enc(tok))
model = rc.load_pythia("EleutherAI/pythia-160m", 143000, "cpu")

with rc.Probe(model) as probe:
    means = rc.mean_z(probe, data["ioi"]["mu"])
    wmean = rc.unembed_mean(probe.unembed, len(tok))
    heads, _ = rc.select_heads(probe, "ioi", data["ioi"]["sel"], means, wmean)
    res = rc.measure(probe, "ioi", data["ioi"]["ev"], means, heads[:1], wmean, doses=rc.DOSES)[0]

print(res.head, rc.summarize_doses(res.passes)["doses"][1.0])
```

## Tests

    pytest                # CPU only, tiny random GPT-NeoX models, no downloads
    pytest --runslow      # also loads EleutherAI/pythia-160m (step143000) from the Hugging Face cache
    ruff check .
    ruff format --check .

The equivalence tests import the original research scripts read-only and compare the library with them. The scripts are in `frozen/experiments/` of the paper repository ([mohamed-bal/relay-or-counterweight-paper](https://github.com/mohamed-bal/relay-or-counterweight-paper)); point `RELAYCW_SOURCE` at that folder. Without it the equivalence tests are skipped.

See `docs/` for the mapping from each public function to its source and for the API.

## License

MIT; see [`LICENSE`](LICENSE).
