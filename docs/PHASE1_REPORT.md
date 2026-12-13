# Phase 1 report: brain model setup and timing

Date: 2026-10-04 · Status: **done**

## What was installed
- Model: Philip Shiu's *Drosophila* whole-brain leaky integrate-and-fire model,
  https://github.com/philshiu/Drosophila_brain_model (URL verified; commit `91bdd1e`, 2024-09-14),
  cloned into `brain_model/Drosophila_brain_model/`.
- Connectome data ships **inside the repo** (no separate download needed, ~190 MB):
  - FlyWire v630 (used in the paper): 127,400 neurons, 14,687,178 connections
  - FlyWire v783 (public release): 138,639 neurons, 15,091,983 connections
- Python 3.10 + Brian2 **2.9.0** (Cython code generation), pandas, pyarrow, joblib.
  The repo pins Brian2 2.5.1, which has no prebuilt wheel for ARM Linux; 2.9.0 reproduces the
  repo's output exactly (below), so we use it.

## Reproduction check (repo's example experiment, unchanged model code)
Stimulus: the 21 right-hemisphere sugar-sensing neurons from `example.ipynb`, 1 s trials,
compared with the repo's shipped `results/example/sugarR.parquet` (30 trials).

| Our run | Neurons compared | Pearson r (rates) | Top-50 overlap | MN9 rate (ref 93.3 Hz) | Spikes/trial (ref 17,052) |
|---|---|---|---|---|---|
| 10 seeds @ 150 Hz (current `default_params`) | 393 | 0.994 | 49/50 | 85.0 ± 4.4 Hz | 13,656 |
| 10 seeds @ 200 Hz | 406 | **1.000** | **50/50** | **92.4 ± 5.4 Hz** | **16,922** |

The shipped reference was evidently generated at 200 Hz (the notebook text says "by default
200 Hz"; `model.py` now defaults to 150 Hz). At 200 Hz we reproduce it essentially exactly,
including activation of the proboscis motor neuron MN9, the paper's headline sugar→feeding result.
**The install works.** Seed-to-seed variation of MN9 is ~5–6% (sd/mean).

v783 also runs (20 of the 21 v630 sugar IDs exist in v783; IDs change between releases, so
Phase 3 should pick neurons from v783 annotations directly).

## Timing: one simulated second
Measured in a Linux VM on a MacBook Pro (Apple Silicon, **4 cores,
4 GB RAM**, single process). Running natively on macOS will likely be at least as fast.

| Scenario | Wall time per simulated second | Peak RAM |
|---|---|---|
| Repo example (21 sugar neurons, ~14k spikes/s, ~380 active neurons) | **2.0–2.2 s** | 2.6 GB |
| Model build + data load (per process, once) | ~1 s (+ ~20 s Cython compile the very first time) | |
| Load test: 1,000 random neurons driven, one `PoissonGroup` (~0.55 M spikes/s) | 2.5 s | 2.8 GB |
| Load test: 5,000 random neurons (~1.3 M spikes/s, ~19k active) | 3.2 s | 2.8 GB |
| Load test: 12,000 random neurons (~2.6 M spikes/s, ~30k active) | 4.2 s | 2.8 GB |
| Repo's own approach (one `PoissonInput` object per neuron), 300 neurons | 8 s | 2.8 GB |
| Same, 1,000 neurons | did not finish 50 ms in 150 s (RAM maxed out) | 3.7 GB |

Load tests use random neurons only to stress the CPU; they are not experiments
(`pipeline/phase1_scaling_probe.py`).

### Native macOS run (2026-10-04)
Re-run by Ali in Terminal on the MacBook Pro (12 cores; Python 3.12, Brian2 2.10.1, pandas 3.0.6):
**2.2 s wall per simulated second** (build 0.4 s, peak 3.0 GB), and the 10-seed check gave
results identical to the VM run (Pearson r = 1.000, MN9 92.4 ± 5.4 Hz, same per-seed rates).
Same seed → same spikes across machines and Brian2 versions, so runs are reproducible by seed.

## What this decides
- **Clip length: 20 s clips are affordable.** Even with heavy visual drive, expect ~1–1.5 min
  per seed per 20 s clip (≈4 s per simulated second), so 3 seeds × 7 clips (4 games + 3 controls)
  ≈ 25–35 min total. 10 s clips halve that.
- **Phase 4 must not use the repo's one-`PoissonInput`-per-neuron setup** for visual input:
  it stalls beyond a few hundred driven neurons. Use a single `PoissonGroup` whose rates follow
  the video (via `TimedArray`), connected 1:1 to the target visual neurons. Same input per spike
  (`w_syn × f_poi`), so the model itself is unchanged.
- **Memory:** model uses ~2.6 GB. At ~2.5 M spikes/s a 20 s run records ~50 M spikes (~0.6 GB),
  so with 4 GB we should bin spikes into 100 ms counts as we go (or run in 5 s chunks) rather than
  keep every spike. Run seeds one at a time, not in parallel (each process needs ~2.7 GB).
- Note for the Method section: activity in this model can spread widely when many inputs are
  driven (12k random inputs → 30k active neurons). Input rates/scale in Phase 3 need
  calibrating against the blank-screen control so the visual system is not simply saturated.

## Files added
- `brain_model/Drosophila_brain_model/` — the model repo + connectome data (git-ignored)
- `pipeline/phase1_benchmark.py` — builds the model unchanged, runs the sugar example, times it
- `pipeline/phase1_compare.py` — compares our run with the repo's shipped reference output
- `pipeline/phase1_scaling_probe.py` — CPU/memory load test with one `PoissonGroup`
- `pipeline/requirements.txt`, `.gitignore`
- `results/phase1/` — spike files and timing JSON from the runs above (git-ignored)
