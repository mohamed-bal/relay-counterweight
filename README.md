# relaycw

[![ci](https://github.com/mohamed-bal/relay-counterweight/actions/workflows/ci.yml/badge.svg)](https://github.com/mohamed-bal/relay-counterweight/actions/workflows/ci.yml)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![python](https://img.shields.io/badge/python-3.10%2B-blue.svg)
![precision](https://img.shields.io/badge/measurement-fp32%20%C2%B7%20eager%20attention-lightgrey.svg)

`relaycw` measures how the rest of a transformer responds when one component is perturbed. The first supported component is one attention head in a GPT-NeoX (Pythia) model; adapters for GPT-2, Llama, Mistral, Qwen2 and Gemma are included.

The question it answers: when a head's output is pushed toward its mean, do the downstream layers pass the change on (**relay**) or push back against it (**counterweight**)?

It is the instrument behind the paper *Relay or Counterweight? Downstream Responses to Hidden-Unit and Attention-Head Ablation* ([mohamed-bal/relay-or-counterweight-paper](https://github.com/mohamed-bal/relay-or-counterweight-paper)), packaged as a library and checked against the research scripts it was extracted from.

<p align="center"><img src="docs/figures/passes.png" width="860" alt="The four forward passes: y_clean, y_frozen, y_ln and y_full, with d, r_LN and r_blocks as the differences between consecutive passes"></p>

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

## Calibration

Before any model is measured, the readout is run on three small networks built so that the answer is known: a relay (`r = d`), a counterweight (`r = −d`) and a network in which nothing reads the perturbed unit (`r = 0`). The figure uses the exact α → 0 limit from `relaycw.derivative.calibration_tangents` on 30,000 inputs; `relaycw.calibration` runs the same check at α ∈ {0.25, 0.5, 0.75, 1}, and the test suite requires both to pass.

<p align="center"><img src="docs/figures/calibration.png" width="860" alt="Scatter of r against d for the constructed relay (rho +1), counterweight (rho -1) and null (rho 0) networks"></p>

| network | ρ = corr(d, r) |
|---|---|
| relay | +1.000 (0.99999987) |
| counterweight | −1.000 |
| null | 0 exactly |

## Example: one head of Pythia-160m

Pythia-160m at step 143000, IOI task, 288 evaluation examples. `select_heads` ranks the heads by their frozen damage `E[d²]` on a separate selection batch; the figures use the first one, **L8H10**.

<p align="center"><img src="docs/figures/pythia_head.png" width="860" alt="Left: per-example r_LN and r_blocks against d for head L8H10 at alpha 1. Right: slope of r on d against the dose for r_LN, r_blocks and the total r"></p>

At α = 1 the response opposes the direct effect: ρ = −0.74 and `c_dr` = −1.04. Almost all of it comes from the later blocks (ρ_blocks = −0.74, `c_dr_blocks` = −1.041); the final LayerNorm adds little (ρ_LN = −0.11, `c_dr_ln` = −0.002). The total effect `d + r` keeps 18% of the energy of the direct effect (κ = 0.82). The slope b(α) goes from −0.64 at α = 0.03 to −0.79 at α = 1 (Λ = b(0.03) / b(1) = 0.81), so the opposition is already there for small perturbations, not only at full ablation.

<p align="center"><img src="docs/figures/pythia_attribution.png" width="860" alt="Bar chart of the share of c_dr_blocks carried by each later component of Pythia-160m for head L8H10"></p>

`relaycw.attribution` releases the later components one at a time, first downstream write first. The six parts sum to `c_dr_blocks` to within 2e-9, and the all-clamped pass matches `y_ln` to 4.3e-6 (gate: 1e-5). The attention of layer 9 carries about half of the opposition (−0.50 of −1.04) and the MLP of layer 11 about a quarter (−0.27). Telescoping parts depend on that order; [`docs/attribution.md`](docs/attribution.md) describes the order-free summaries.

**Cross-check.** The same head was measured in the paper's run R17 on an AMD GPU in fp32 (`results/round17_pythia_v2.jsonl` in the paper repository): ρ = −0.7377, ρ_LN = −0.1111, `c_dr` = −1.0429. The library on CPU gives −0.7378, −0.1111 and −1.0429.

**One head, not a rule.** Another IOI head selected in the same R17 run, L10H7, is a relay (ρ = +0.62). Which heads relay and which push back, across model sizes and training, is what the paper studies.

## Checked against the research code

The equivalence tests import the original research scripts read-only and compare the arrays and summaries the library produces with theirs. Largest absolute differences from the full run with real checkpoints (`pytest --runslow`, Windows, Python 3.12.10, torch 2.15.0, transformers 5.21.0, CPU, 15 December 2026):

| comparison | largest difference |
|---|---|
| R12 calibration ρ | 0 |
| R17 (α = 1, tiny models): `d`, `r_ln`, `y_clean` | 0 |
| R17 (α = 1, tiny models): `r`, `ρ`, `κ` | 2.6e-6, 2.9e-7, 4.8e-6 |
| R18 dose sweep, every dose and array | 0 |
| R18c random controls, every kind | ≤ 7.2e-7 |
| Pythia-160m, R18 arrays and summaries, every dose | 0 |
| Pythia-160m, R17 at α = 1: `d`, `r_ln`, `y_clean` | 0 |
| Pythia-160m, R17 at α = 1: `ρ` | 5.7e-5, the same as the difference between the two research scripts themselves |
| bookkeeping gate, Pythia-160m | 4.3e-6 (gate: 1e-3 on Pythia, 1e-5 on tiny models) |
| attribution: telescoping parts vs `r_blocks` | 0 |

The tests that use the research scripts need them on disk: they are in `frozen/experiments/` of the paper repository, and `RELAYCW_SOURCE` must point at that folder. Without it these tests are skipped, so the CI run covers the library on tiny random models only.

### Other model families

Each family is checked on the smallest public checkpoint: the hooked model must give the same logits as the plain model (`torch.equal`), and the frozen final norm must match the live norm when the statistics are not changed.

| family | checkpoint | frozen-norm parity, relative |
|---|---|---|
| GPT-2 | `openai-community/gpt2` | 6.7e-8 |
| Llama | `HuggingFaceTB/SmolLM2-135M` | 0 |
| Mistral | `hf-internal-testing/tiny-random-MistralForCausalLM` | 0 |
| Qwen2 | `Qwen/Qwen2.5-0.5B` | 0 |
| Gemma | `fxmarty/tiny-random-GemmaForCausalLM` | 0 |

Details and tolerances: [`docs/families.md`](docs/families.md).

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

Dependencies: `torch`, `numpy`, `transformers`. Development: `pytest`, `ruff`. Figures: `matplotlib` (`pip install -e .[figures]`).

Exact versions used for the runs above: [`requirements/lock-cpu.txt`](requirements/lock-cpu.txt).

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

## Figures

The figures in this README are drawn by [`scripts/readme_figures.py`](scripts/readme_figures.py) from the library itself, and the numbers they show are written to `docs/figures/figures.json`:

    pip install -e .[figures]
    python scripts/readme_figures.py                  # the four passes and the calibration (no download)
    python scripts/readme_figures.py pythia           # one Pythia-160m head on CPU (needs the model in the cache)

The `pythia` part loads `EleutherAI/pythia-160m` (step 143000) and the `EleutherAI/pythia-70m` tokenizer through `transformers`, from the cache under `HF_HOME`; set `HF_HUB_OFFLINE=1` to forbid downloads. The Pythia figures in this README were drawn on Windows, CPU, torch 2.15.0, transformers 5.21.0.

## License

MIT; see [`LICENSE`](LICENSE).
