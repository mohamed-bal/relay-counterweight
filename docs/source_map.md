# Where each public function comes from

The source scripts are in `frozen/experiments/` of the paper repository (mohamed-bal/relay-or-counterweight-paper). The library ports them without changing the order of floating-point operations, so that `tests/test_equivalence.py` can compare outputs to within 1e-6.

| relaycw | source | notes |
|---|---|---|
| `readout.coupling_stats` | `round12_confirm.coupling_stats` | unchanged |
| `gates.calibration` | `round12_confirm.calibration` | `AMP` → `relay`, `COMP` → `counterweight`, `NULL` → `null`. Keys are float doses. `ok` requires \|rho ∓ 1\| ≤ 5e-5 and null = 0, which is stricter than the source's ±0.95. |
| `readout.corr` | `round17_pythia.corr` | unchanged |
| `readout.coupling`, `readout.kappa` | `round17_pythia.head_row` (`c`, `kappa`) | |
| `readout.slope` | `round18_dose.dose_row` (`b`) | |
| `readout.summarize` | `round18_dose.dose_row` and the `kappa` of `round17_pythia.head_row` | the `r_LN` split into mean and sigma parts is not ported |
| `readout.dose_ratio`, `readout.summarize_doses` | `round18_dose.order_gate` (`lambda = b(0.03)/b(1)`) | |
| `readout.specificity` | `round18c_specific.head_rows` (`specificity`) | |
| `probe.Probe` | `round17_pythia.Probe`, `round18_dose.DoseProbe`, `round18c_specific.PerturbProbe` | one hook set: record, clamp, replace by dose, add |
| `probe.neutral_state` | `round20_redundancy.neutral_state` | the hooks always see a state object; outside `run` it is neutral |
| `probe.Probe.head_write` | `round17_pythia.Probe.delta` | one head |
| `probe.Probe.downstream_clamps` | the `cz`/`cm` dictionaries in `round17_pythia.measure` | |
| `passes.mean_z` | `round17_pythia.mean_z_by_key` | |
| `passes.select_heads` | `round17_pythia.select` | returns the top-k heads and the e2 matrix; the joint selection is not ported |
| `passes.measure` | `round18_dose.measure_dose`, and `round17_pythia.measure` for single heads at α = 1 | replacement uses the dose formula `z + α(z̄ − z)` at every α |
| `controls.generator`, `rotation`, `norm_match`, `control_z` | `round18c_specific.gen`, `rotation`, `norm_match`, `control_z` | the seed is a parameter (default 1803) |
| `controls.measure_controls` | `round18c_specific.measure_specific` | only the control kinds; the mean-ablation entries come from `passes.measure` |
| `gates.stat_gate`, `gates.null_gate` | `round17_pythia.stat_gate`, `null_gate` | |
| `gates.bookkeeping_error`, `bookkeeping_gate` | `book` in `round17_pythia.measure` and `round18_dose.measure_dose` | tolerance 1e-5 |
| `tasks.*` (`Enc`, `build_data`, `build_ioi`, `build_induction`, `readout`, ...) | `round17_pythia` | unchanged |
| `models.load_pythia`, `models.setup_torch` | `round17_pythia.load`, `setup_torch` | `load_pythia` refuses non-fp32 or non-eager |
| `models.tiny_gpt_neox` | `round18c_specific.tiny` | adds `attn_implementation="eager"` |
| `models.GPTNeoXAdapter`, `models.Adapter` | the attributes read in `round17_pythia.Probe.__init__` | adapter interface for other model families |

## Differences from the source

- `round17_pythia.Probe` replaces the head output by exactly `z̄` at α = 1. `relaycw` uses `z + 1·(z̄ − z)`, as `round18_dose.DoseProbe` does.
  - In float32 the two differ by a few ulps.
  - Against `round17_pythia.measure`, `d`, `r_LN`, `y_clean` and every summary statistic agree to within 1e-6.
  - `r` and `r_blocks` can differ by more than 1e-6. The test bounds them by the difference between `round17_pythia.measure` and `round18_dose.measure_dose` themselves.
  - Against `round18_dose` and `round18c_specific` the library is exact.
- `tfm_lab.py` (`measure_head`, `score_heads`) is not ported. It defines its own small transformer class, not a GPT-NeoX model. Its four passes are the same as those of `round17_pythia.measure`, which the library ports.
- `round17_pythia.Probe` checks nothing about precision. `relaycw.Probe` checks for fp32 parameters and eager attention when it is built and at every `run`.
- `round18c_specific.measure_specific` builds the mean-ablation passes by adding `α(z̄ − z)` to `z`. `relaycw` uses the replacement hook for these passes. The test `test_mean_doses_match_round18c_additive_path` checks that the two agree.
- `measure` returns the linearity check of `d` (`lin_d` in the source) per head. The source keeps one maximum over all heads.
- Hook outputs run under `torch.no_grad()` inside `Probe.run` and the public measurement functions. The source disables gradients globally through `setup_torch`.
