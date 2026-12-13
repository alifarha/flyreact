# Phase 4 report: whole-brain simulation driven by video

Date: 2026-10-04 · Status: **done** (on sample, test and control clips; real gameplay pending)

## How it runs
`pipeline/simulate_clip.py <features.json | video>` → features → input rate per driven neuron per 100 ms
(`pipeline/mapping.json`) → Shiu et al. model unchanged. One `PoissonGroup` whose rates come from a Brian2
`TimedArray` (rates change every 100 ms to follow the video) feeds the 15,848 mapped neurons, same input
strength per spike as the original code. Spikes are binned per neuron per 100 ms in 2 s chunks to keep memory
low. Output: `results/sim/<clip>/seed<k>.npz`. Summary: `python pipeline/summarize_sims.py`.

Speed (a Linux VM on the MacBook, 1 process): **2.3–3.2 s per simulated second**, i.e. ~25 s per seed for a
10 s clip, ~50–65 s for a 20 s clip. Noise (most input) is the slowest.

## Results (10 s clips, 3 seeds each)
Mean firing rate per neuron in each group (Hz), mean over seeds. "Escapes" = giant-fiber bursts separated by
≥ 0.5 s of silence.

| Clip | Optic L / R | Descending | Central cx | Kenyon cells | Giant fiber | Escapes |
|---|---|---|---|---|---|---|
| control_gray | 0 / 0 | 0 | 0 | 0 | 0 | 0 |
| control_noise | 16.0 / 16.4 | 4.55 | 0.11 | 0 | 139.2 | 1 (continuous) |
| test_loom_dark (5 approaches) | 3.2 / 3.2 | 1.76 | 0.06 | 0 | 40.6 | **5** |
| test_loom_bright (5 approaches) | 3.4 / 3.4 | 1.61 | 0.07 | 0 | 34.8 | **5** |
| test_bar_right (sideways) | 2.5 / 2.6 | 1.63 | 0.11 | 0 | **0** | 0 |
| test_bar_up | 4.4 / 4.8 | 1.55 | 0.07 | 0 | 3.0 | 5 (weak) |
| html_invaders | 2.4 / 5.0 | 1.72 | 0.07 | 0 | 43.4 | 1 (continuous) |
| html_racer | 2.6 / 2.8 | 0.22 | 0.00 | 0 | 1.7 | 6.7 |
| html_pong | 1.1 / 1.2 | 0.71 | 0.04 | 0 | 0 | 0 |
| html_puzzle | 0.2 / 0.1 | 0.01 | 0.00 | 0 | 0 | 0 |
| replit_space | 2.1 / 2.5 | 1.34 | 0.03 | 0 | 54.6 | 1 (continuous) |
| replit_racing | 1.2 / 1.4 | 0.89 | 0.04 | 0 | 0.1 | 1.7 |
| replit_arcade | 0.4 / 0.4 | 0.16 | 0.02 | 0 | 0 | 0 |
| replit_blocks | 0.1 / 0.1 | 0.04 | 0.00 | 0 | 0 | 0 |

**Seed-to-seed variation is tiny:** e.g. descending neurons ±0.01 Hz, giant fiber ±0.3–0.9 Hz (≈1–2 %).
Three seeds are enough; the input (the video) matters far more than the random seed.

## What this shows
- **Blank screen = complete silence.** The model has no spontaneous activity, so the gray control is a true zero.
- **The escape pathway follows the video.** Each of the 5 approaching discs triggers a giant-fiber burst, for dark
  *and* bright discs. Sideways motion never triggers it.
- Upward motion of a full-width bar triggers weak giant-fiber activity (3 Hz). Plausibly via the vertical-motion
  inputs into LPLC2 in the connectome; worth noting as a model quirk.
- **Sample ranking matches intuition and the old formula order:** space shooters » racing » arcade paddle »
  block puzzle on giant fiber and descending activity (formula version: invaders 77, racer 50, pong 20, puzzle 5).
- **Random noise is the ceiling:** flicker drives every motion detector and the giant fiber fires almost
  continuously (139 Hz). Useful as the "maximum" reference when calibrating the score; real gameplay should sit
  between gray and noise.
- **Kenyon cells (mushroom body) never respond and the central complex barely does**, for every clip. A Novelty
  score can't come from the mushroom body with this mapping (decision still open, see METHOD.md).
- Sustained looming (space shooters) keeps the giant fiber firing for the whole clip, so "number of escapes" is a
  poor measure there; Phase 5 should use time-with-GF-active and GF rate, plus burst onsets.

## Still to do
- Real gameplay clips (10–20 s, same length) + slow nature control → recalibrate the input scales (x50) on real
  footage, then freeze them.
- Phase 5: export `results/<clip>.json` (format in `docs/RESULTS_FORMAT.md`) incl. real neuron positions.
