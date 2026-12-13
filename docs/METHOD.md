# FlyReact method (draft, Phase 3)

Plain-language version first, details after. Everything marked **[verify]** was written from memory
and must be checked before anything is published.

## In one paragraph
A gameplay clip is shrunk to a 40×30 grid, split into a left and right half (the fly's two eyes), and
turned into a handful of visual signals: motion in four directions, separately for brightening and
darkening edges; approaching objects; and change against the recent background. Each signal sets how
often a specific, real population of visual neurons in the FlyWire connectome is made to fire. A whole-brain
simulation (Shiu et al.) then lets that activity spread through the wiring diagram, and we record what the
rest of the simulated brain does, for example whether the giant fiber escape neuron fires.

**What it is not:** no real fly watched anything. The score measures how strongly a simulated visual system
responds to motion, looming and change; it says nothing about whether a game is good. How video becomes
neuron input is our own design (below). The Shiu et al. model is best validated for taste and touch
circuits; visual pathways are less validated.

## 1. Video → visual signals (`pipeline/extract_features.py`)
- Each frame is center-cropped to 4:3, shrunk to 40×30 cells by averaging (≈600 cells per eye, similar to
  the ~750 ommatidia of a fly eye **[verify count]**), converted to brightness 0–1. 60 analysis frames/s.
- **Direction-selective motion:** Hassenstein–Reichardt correlators between neighbouring cells, the classic
  model of fly motion detection **[verify: Hassenstein & Reichardt 1956]**. Computed separately on
  brightening (ON) and darkening (OFF) signals, mirroring the ON (T4) and OFF (T5) motion pathways.
  Directions are expressed per eye: front-to-back (away from the screen centre), back-to-front, up, down.
- **Approaching objects (looming):** at each grid position, net motion is measured in four arms
  (rightward to the right, leftward to the left, up above, down below) and combined by geometric mean, so
  only edges moving apart in all directions count. This copies the principle of LPLC2 looming detectors
  **[verify: Klapoetke et al. 2017, Nature]**. A version using only darkening edges captures dark approaching
  objects (LC4-like).
  - Checks: a translating bar gives 0; an expanding dark disc and an expanding bright disc both respond
    (the old formula only saw dark objects, so dark-themed games could never trigger escape); only the dark
    disc drives the dark-only version.
- **Scene change:** brightening and darkening relative to a slowly updating background.
- The original app's features (motion left/right, novelty, dark looming) are still computed for comparison.

## 2. Visual signals → real neurons (`pipeline/mapping.json`)
Neuron types and IDs come from the FlyWire v783 annotations (Schlegel et al. 2024; optic-lobe types from
Matsliah et al. 2024 **[verify]**). Left half of the screen → left eye → left optic lobe.

| Signal (per eye) | Neurons driven (per side) | Why |
|---|---|---|
| ON motion front-to-back / back-to-front / up / down | T4a / T4b / T4c / T4d (~725–864 each) | ON elementary motion detectors; subtypes a–d prefer these four directions **[verify mapping: Maisak et al. 2013, Nature]** |
| OFF motion, same four directions | T5a / T5b / T5c / T5d (~727–775 each) | OFF elementary motion detectors |
| Looming, any contrast | LPLC2 (108 L / 102 R) | Looming detectors; major input to the giant fiber |
| Looming, dark objects | LC4 (54 L / 50 R) | Looming detectors tuned to dark approaching objects; major giant fiber input **[verify: von Reyn et al. 2017; Ache et al. 2019]** |
| Brightening / darkening vs background | L1 / L2 lamina neurons (~800–900 each) | Broad early-visual input for scene change (ON / OFF pathways) |

- 15,848 neurons are driven in total. Every neuron in a channel gets the same rate (no retinotopy yet).
- Rate = maxHz × x / (x + x50): 0 Hz for a blank screen, half of maxHz at x = x50, saturating above.
  maxHz = 100 Hz (50 Hz for lamina), within the range the model's authors use for activation (100–200 Hz).
  The x50 values are provisional, set from the sample clips; they must be **recalibrated on real gameplay and
  then frozen** before games are compared, so every game is scored on the same scale.
- Simplification to state openly: in a real fly, lamina neurons are graded (non-spiking) and respond to light
  level; here they are driven by a change signal, and T4/T5/LPLC2/LC4 are driven directly by our feature
  detectors rather than computing motion themselves from photoreceptor input.

## 3. Whole-brain simulation (Shiu et al. model, unchanged)
- Leaky integrate-and-fire model of all 138,639 FlyWire v783 neurons and ~15 M connections, parameters as
  published **[verify: Shiu et al. 2024, Nature]**. Reproduced the authors' example exactly (Phase 1).
- Input: one Poisson source per driven neuron, same strength per spike as the original code.
- Time-varying input (rates follow the video every 100 ms) comes in Phase 4.

## 4. First results with constant input (500 ms, 3 seeds, `pipeline/phase3_test_sim.py`)
Network responses (driven neurons excluded from the group averages):

| Input | Giant fiber (DNp01) | Descending neurons | Central complex | Kenyon cells | Active neurons |
|---|---|---|---|---|---|
| Nothing (blank) | 0 Hz | 0 | 0 | 0 | 0 |
| Rightward motion (both eyes) | 0 Hz | 2.3 Hz | 0.2 Hz | 0 | 4,661 |
| Motion in all directions | 91 ± 2 Hz | 3.6 Hz | 0.1 Hz | 0 | 15,254 |
| LPLC2 looming | 142 ± 1 Hz | 2.5 Hz | 0 | 0 | 749 |
| LC4 looming | 88 ± 1 Hz | 1.4 Hz | 0 | 0 | 470 |
| LPLC2 + LC4 | 161 ± 2 Hz | 3.4 Hz | 0 | 0 | 1,037 |
| Lamina L1 + L2 | 0 Hz | 0 | 0 | 0 | 8,015 (optic lobe only) |

What this shows:
- **The looming → escape pathway works in the model:** driving the real LC4 and LPLC2 neurons makes the
  giant fiber fire strongly, consistent with their known role as its main visual inputs. Sideways motion
  alone does not trigger it. Results are very stable across seeds.
- Motion in every direction at once (like visual noise) also triggers the giant fiber, so the noise
  control will matter for calibration.
- **Kenyon cells (mushroom body) stay silent and the central complex barely responds** for all visual
  inputs tested. In this model, our visual inputs don't reach the mushroom body. A "Novelty" score based on
  mushroom-body activity would always be 0; Phase 5 needs another readout for novelty (e.g. optic-lobe
  scene-change activity), or drive documented visual projection neurons to the mushroom body. To decide.
- Speed: 2.3–3.0 s of computing per simulated second with all 15,848 inputs driven.

## Citations (all **[verify]** before publishing)
- Dorkenwald et al. (2024) Neuronal wiring diagram of an adult brain. *Nature*.
- Schlegel et al. (2024) Whole-brain annotation and multi-connectome cell typing of *Drosophila*. *Nature*.
- Matsliah et al. (2024) Neuronal parts list and wiring diagram for a visual system. *Nature*.
- Shiu et al. (2024) A *Drosophila* computational brain model reveals sensorimotor processing. *Nature*.
- Maisak et al. (2013) A directional tuning map of *Drosophila* elementary motion detectors. *Nature*.
- Klapoetke et al. (2017) Ultra-selective looming detection from radial motion opponency. *Nature*.
- von Reyn et al. (2017) Feature integration drives probabilistic behavior in the *Drosophila* escape response. *Neuron*.
- Ache et al. (2019) Neural basis for looming size and velocity encoding in the *Drosophila* giant fiber escape pathway. *Current Biology*.
- Hassenstein & Reichardt (1956), correlation-type motion detector. *Z. Naturforsch.*
