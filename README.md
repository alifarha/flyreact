# FlyReact

**Show a simulated fruit fly brain any video: a film scene, a meme, a game, your webcam.**

**[Try it in your browser](https://alifarha.github.io/flyreact/)** (Chrome on a desktop or laptop works best).

Video features drive real visual neurons in a whole-brain simulation of the fruit fly connectome. FlyReact reduces a video to what a fly-like visual system would pick up (motion, approaching objects), feeds
that into 15,848 real visual neurons of the [FlyWire](https://flywire.ai) connectome, and lets a published
whole-brain model run the other ~123,000 neurons. The viewer then shows all 138,639 neurons as they spike.

![A dark disc grows in the fly's-eye panel; the simulated brain responds and the escape circuit fires](docs/images/tour.gif)

*A disc approaches five times (bottom left: what the eye model receives). The gold and pink fans are the looming detectors; they converge on the giant fiber (red), the fly's escape neuron.*

## What it shows

An object coming straight at the fly triggers the escape circuit. Motion that merely passes by does not.

| Clip (10 s) | Giant fiber rate | Escape bursts |
|---|---|---|
| Blank gray screen | 0 Hz | 0 |
| Slow natural texture | 0.0 Hz | 0 |
| Bar moving sideways | 0 Hz | 0 |
| Five approaching dark discs | 40.6 Hz | 5, one per disc |
| Five approaching bright discs | 34.8 Hz | 5, one per disc |
| The dark approach played backwards (receding) | 2.5 Hz | 3, when the full-size disc reappears |
| Random noise | 139.2 Hz | continuous |

The giant fiber is the neuron pair that triggers a fly's escape jump. Nothing in FlyReact tells it when to fire:
the looming detectors LPLC2 and LC4 are driven by the video, and the connectome wiring does the rest. Results
vary by about 1–2 % between random seeds. Full table: [docs/PHASE4_REPORT.md](docs/PHASE4_REPORT.md).

Each clip also gets a **Fly Score** (0–100): how strongly the simulated visual system responds, scaled between
the gray control (floor) and the noise control (ceiling). The score is provisional.

### Cut a pathway

The viewer can replay a clip with a group of neurons silenced (outgoing connections set to zero, the method of
Shiu et al.). Giant-fiber spikes over the clip, one simulation run:

| Clip | Intact | LC4 silenced | LPLC2 silenced | Both silenced |
|---|---|---|---|---|
| Five approaching dark discs | 814 | 690 | 330 | 53 |
| Space shooter (synthetic) | 876 | 787 | 403 | 282 |
| First-person shooter gameplay | 951 | 914 | 504 | 484 |

For a clean approaching disc, the two looming-detector types carry 93 % of the escape signal, and LPLC2 matters
more than LC4. For busy footage that is not the case: with both silenced, the giant fiber still fires at a third
to a half of its intact rate, so in this model strong, widespread motion reaches the escape neuron by other
routes too. Note that LPLC2 and LC4 are driven directly from the video here, so this tests how the signal reaches
the giant fiber, not how looming is detected.

### How this compares with real flies

The giant-fiber pathway is one of the best-studied circuits in the fly, so the simulation can be held against
experiments. In short: the wiring story agrees, the numbers do not transfer.

- **Agrees in kind.** In flies, LC4 and LPLC2 are the two main identified visual inputs to the giant fiber. LC4
  mainly conveys how fast the image expands and LPLC2 how large it is (von Reyn et al. 2017; Ache et al. 2019).
  In the simulation, too, removing them removes most of the giant fiber's response to looming.
- **The real giant fiber fires once or twice, not eighty times a second.** In recordings, a looming stimulus
  evoked one or two giant-fiber spikes, and only in some flies (von Reyn et al. 2014). The model's giant fiber
  fires in sustained bursts. Its spike counts are a property of this simplified model and should not be read as
  escape probability.
- **Our LPLC2-over-LC4 ranking is not a finding about flies.** It depends on how strongly our own mapping drives
  each cell type. In the fly the split depends on the stimulus, and LC4 is reported to make more synapses onto
  the giant fiber than LPLC2.
- **Real flies have other ways out.** Silencing the giant fiber in flies removes the fastest takeoffs but does
  not change how often they take off (von Reyn et al. 2014). An "escape" here means a giant-fiber burst only.
- **Not checked.** We found no experiment that silenced LC4 and LPLC2 together while recording the giant fiber,
  so the 93 % figure above has no experimental counterpart that we know of. We read von Reyn et al. 2014 and
  Klapoetke et al. 2017 in full, but only the abstracts of von Reyn et al. 2017 and Ache et al. 2019.

## What this is not

- **No real fly watched anything.** This is a computer simulation.
- **The Fly Score is not a rating.** It does not say whether a video or a game is good or liked. It measures how strongly a
  simulated visual system responds to motion and approaching objects.
- **The video-to-neuron mapping is our own design choice**, not a published model of the fly eye. It is described
  in [docs/METHOD.md](docs/METHOD.md) and kept in one file, [pipeline/mapping.json](pipeline/mapping.json).
- **The brain model is less validated for vision.** Shiu et al. validated it mainly on feeding and grooming
  circuits.
- **There is no novelty score.** The mushroom body stays silent for visual input in this model.

## Open the viewer

The viewer is a static page with no dependencies and no build step. Results for 15 clips are included: three games,
four procedurally drawn samples, and eight controls and tests.

![The FlyReact viewer: every neuron of the simulated fly brain, lit up by first-person shooter gameplay](docs/images/viewer.png)

```bash
git clone https://github.com/alifarha/flyreact.git && cd flyreact
python flyreact.py view
```

This serves `viewer/` at http://localhost:8765 and opens it. It needs only Python 3, no packages.

| Key or link | What it does |
|---|---|
| Space | Play / pause |
| H, or `?clean` in the link | Clean view for screen recording |
| Drag, scroll | Rotate, zoom |
| `#<clip id>` | Open a clip, e.g. `/#test_loom_dark` |
| `?t=6.6` | Open paused at 6.6 s |

What is in it:

- **Live mode**: the whole-brain model runs in your browser, in real time, on a stimulus you control or on your
  webcam. Throw a disc at the fly and watch the escape circuit fire. See [Live mode](#live-mode) below.

- **Show it your own**: a button in the bar under the brain. Open a video file, use your webcam, share a browser tab
  that is playing a video, or throw discs at it on the stimulus pad.
- **Pick a clip**: the record in the same bar opens every recorded clip as a sleeve, grouped by kind, with its
  Fly Score.
- **Take the tour**: a one-minute guided walk from a blank screen to gameplay.
- **Cut a pathway**: silence LPLC2, LC4 or both and replay the same clip (three clips so far).
- **What the eye receives**: the 40×30 image the feature extraction starts from, for synthetic and test clips.
- **Escape pathway**: the traced shapes of 316 real neurons, the giant fiber pair and the LPLC2 and LC4 looming
  detectors that connect to it, drawn as lines that brighten when the neuron spikes.
- **The escape moment**: when the giant fiber bursts, the frame around the brain turns pink, a message in the bar
  says "Escape reflex firing", rings expand from the two giant-fiber cells and a pulse runs down the fiber. These are illustrations of the event: the
  simulation ends at the brain and has no body.
- **Sneak up on it**: a game in live mode. Bring an object up to the fly without setting off the escape
  circuit. A 3-second approach loses it a third of the way in; a patient one of about 19 seconds gets there.
- **Slow at escapes**: recorded clips drop to quarter speed for a moment when the escape circuit fires.
- **Save card**: one image with the brain, the Fly Score and the escape count, for sharing a result.
- **Sound**: one click per giant-fiber spike.

No game, film or video footage is shown or stored in this repository, only the simulated brain activity.

## Live mode

"Show it your own" in the viewer downloads the connectome wiring (37 MB) and runs all 138,639 neurons
and 15 million connections in a background thread of the page. There is no server: the simulation runs on your
machine.

- **Input**: a stimulus pad (move a disc, hold to make it approach), your webcam, any video file (choose one or
  drop it onto the page), or a browser tab or window you pick, for example a video playing on a website. Camera frames and video files never leave the browser
  tab; only a 40×30 grayscale image is computed from them.
- **Agrees with the offline pipeline**: the looming test clip played as a video file gave 5 escape bursts and a
  mean giant-fiber rate of 41 Hz in 10 s; the recorded reference runs give 5 bursts and 40.6 Hz. The sideways-bar
  clip gave none in both.
- **Same model**: [viewer/live-worker.js](viewer/live-worker.js) implements the Shiu et al. equations directly.
  The Python twin of that code, [pipeline/experiments/live_feasibility.py](pipeline/experiments/live_feasibility.py),
  reproduces the reference runs (814 giant-fiber spikes on the looming clip against 799–820 in three reference
  runs).
- **Same eye**: [viewer/live-features.js](viewer/live-features.js) is a port of the Python feature extraction and
  agrees with it frame by frame to within 0.002 % on gameplay footage.
- **Taste and touch**: buttons switch on real sugar, bitter or antennal-touch neurons, the senses the brain
  model was validated on. Sugar drives the feeding motor neuron MN9 at about 80 Hz and adding bitter shuts it
  down to about 4 Hz, as the original paper reports; antennal touch drives a set of descending neurons.
- **Which side the threat is on**: three escape-related descending neuron types (DNp02, DNp04, DNp11) fire on
  the side of an approaching object. In a test of five thrown discs the side was reported correctly four times
  and left undecided once.
- **Record 20 s**: keeps the simulated reaction to whatever you are showing (for example a video playing in
  another tab) as a clip you can replay and save. Only spikes, rates and the score are stored, never the picture.
  `python pipeline/import_recording.py <file>` adds a saved recording to the clips shipped with the viewer.
  See [Famous videos](#famous-videos) below.
- **Live Fly Score**: the same formula as the offline score, as a running average. The looming test clip scores
  60 live against 61 offline; the slow natural texture scores 7 against 6.
- **What differs**: live mode uses a 0.6 ms time step instead of 0.1 ms. On test clips the results match; on busy
  gameplay the giant fiber runs about 7 % high.
- **Speed**: about 70 % of one core of an Apple M4 Pro for real time. Slower machines will fall behind real time,
  and the viewer says so when that happens.

### Famous videos

What does a fly brain make of the Rickroll, a jump to hyperspace, or a president swatting a fly? The clip list has a
"Videos" group for reactions like these. A film scene or a music video belongs to its owner, so no footage is
downloaded, stored or shipped. You play the video in a browser tab, live mode watches that tab, and "Record 20 s"
keeps only the simulated reaction.

1. Open the video in a Chrome tab and pause it just before the moment you want.
2. In the viewer choose "Show it your own", then "A tab or window", and pick that tab.
3. Start the video, press "Record 20 s" and type the video's name, for example `Rickroll`.
4. Add the downloaded recordings to the viewer:

```bash
python pipeline/import_recording.py --all        # every recording in ~/Downloads
```

A recording whose name matches [pipeline/videos.json](pipeline/videos.json) gets a proper title and goes into
"Videos"; anything else is listed under "Recorded live". The list of videos, with links and what to record, is in
[docs/RECORDING_LIST.md](docs/RECORDING_LIST.md). These entries come from one live run in the browser, where the
other clips are three offline runs, and they are labelled that way.

### Your content, your responsibility

Whatever you show the fly, from a webcam, a file or a browser tab, is read on your own machine and is not
uploaded or kept. Recordings contain simulated brain activity only. You decide what to show it and what to do
with the results; make sure you have the right to use any video you publish alongside them.

## How it works

1. **Video to features** ([pipeline/extract_features.py](pipeline/extract_features.py)). Each frame becomes a
   40×30 grayscale "compound eye" image. Reichardt-style ON/OFF motion detectors and an LPLC2-style looming
   detector run on it, in 100 ms bins.
2. **Features to real neurons** ([pipeline/build_mapping.py](pipeline/build_mapping.py)). Feature values set the
   input firing rates of 15,848 FlyWire neurons: T4a–d and T5a–d (motion), LPLC2 and LC4 (looming), L1 and L2.
3. **Whole-brain simulation** ([pipeline/simulate_clip.py](pipeline/simulate_clip.py)). The leaky
   integrate-and-fire model of Shiu et al. runs unchanged in Brian2, with input rates that follow the video.
   Three random seeds per clip.
4. **Export** ([pipeline/export_results.py](pipeline/export_results.py),
   [pipeline/export_viewer.py](pipeline/export_viewer.py)). Region rates, escape events and per-neuron spike
   counts go to `viewer/data/`.

## Run your own clip

The quick way needs no setup: open the viewer and drop a video file onto it (see [Live mode](#live-mode)). The
browser must be able to play the file, so use H.264 MP4 or WebM. The steps below are the full offline pipeline,
which gives three reference runs, a Fly Score and a clip entry in the viewer.


One-time setup (macOS; needs the Xcode command line tools, Python 3.10 or newer, and about 3 GB of free RAM):

```bash
uv venv -p 3.12 .venv && source .venv/bin/activate
uv pip install -r pipeline/requirements.txt
python flyreact.py setup
```

`setup` clones the Shiu et al. model (about 400 MB), downloads the FlyWire neuron annotations (31 MB), builds the
neuron mapping and simulates the random-noise control that the score is scaled against (a few minutes).

Then, for any video:

```bash
python flyreact.py run clips/mygame.mp4 --title "My game"
```

This extracts the features, simulates the whole brain with three random seeds, exports the results and opens the
viewer on your clip, listed under "Your clips". Simulating takes about 2–3 s per simulated second on a laptop, so
keep clips to 10–20 s (`--max-s 15` cuts a longer file). Use plain gameplay footage: trailer cuts and overlays
inflate motion.

To add a cut-pathway run for a clip, simulate it again with `--silence` and re-export:

```bash
python pipeline/simulate_clip.py results/features/mygame.features.json --seeds 0 --silence LPLC2 LC4
python pipeline/export_results.py mygame__no-LPLC2-LC4 && python pipeline/export_viewer.py
```

`python flyreact.py view` opens the viewer without simulating anything. Each step is also a standalone script in
`pipeline/`.

## Experiment: a published model as the eye

[pipeline/experiments/](pipeline/experiments/) swaps our own motion detectors for
[flyvis](https://github.com/TuragaLab/flyvis) (Lappalainen et al., *Nature* 2024), a connectome-constrained model
of the fly visual system. It is not the default. Giant-fiber spikes over 10 s, one seed:

| Clip | Current pipeline | flyvis motion + our looming detector | flyvis only |
|---|---|---|---|
| Looming dark disc | 814 | 883 | 74 |
| Looming bright disc | 692 | 759 | 46 |
| Bar moving sideways | 0 | 0 | 0 |
| Bar moving up | 64 | 95 | 77 |

With flyvis alone, the escape circuit no longer tells an approaching object from upward motion. One known
reason: we have no table linking FlyWire neurons to visual columns, so each neuron gets a random flyvis column
and the map of the visual field is lost. A real column mapping is the open problem here. Setup and usage are in
the docstrings of the two scripts.

## Experiment: can the wiring detect looming by itself?

In the main pipeline our own looming detector tells LPLC2 and LC4 when to fire. The stronger claim would be
that the connectome does this: give each motion neuron (T4/T5) only the motion at its own place in the visual
field, give the looming detectors nothing, and see whether the giant fiber still singles out an approaching
object. Scripts: `retinotopy.py`, `lplc2_wiring.py`, `retino_rates.py` in
[pipeline/experiments/](pipeline/experiments/).

**The wiring has the right shape.** We estimated where each of 12,244 T4/T5 neurons looks from the position of
its arbor in the lobula plate (the four motion layers separate cleanly in that estimate, which checks it). Then,
for each LPLC2 neuron, we compared where its inputs sit:

| Comparison | Mean offset | LPLC2 neurons showing it |
|---|---|---|
| Upward-motion inputs sit above downward-motion inputs | 24 µm | 99 % of 176 |
| Front-to-back inputs sit to one side of back-to-front inputs | 13 µm | 99 % of 176 |

That is the outward-motion arrangement described by Klapoetke et al. (2017), recovered here from the connectome
alone.

**The model does not turn it into looming detection.** Mean LPLC2 rate (Hz) with position-specific motion
input, at three input strengths, one run each:

| Clip | Main pipeline | Wiring only | 10× drive | 100× drive |
|---|---|---|---|---|
| Approaching dark disc | 18.1 | 0.14 | 0.54 | 0.80 |
| Approaching bright disc | 18.8 | 0.06 | 0.24 | 0.33 |
| Receding dark disc | 1.4 | 0.08 | 0.34 | 0.59 |
| Bar moving sideways | 0.0 | 0.01 | 0.02 | 0.04 |
| Bar moving up | 5.6 | 0.30 | 1.29 | 1.72 |

Driven through the wiring alone, LPLC2 barely fires, and an upward bar drives it more than an approaching disc.
So in this simplified model looming selectivity does not emerge by itself, and the main pipeline keeps its own
looming detector. Likely reasons, none tested: the model adds inputs linearly, while real LPLC2 needs motion in
all four directions at once; our 40×30 grid and screen-to-eye mapping are coarse; and which end of the lobula
plate looks forward was taken from the LPLC2 pattern itself.

## Checking the viewer

After any change to `viewer/`, run the automated check (needs Google Chrome and Node 22 or newer):

```bash
node pipeline/check_viewer.mjs
```

It opens a recorded clip and live mode in headless Chrome and runs 42 checks in about 45 seconds: playback and
readouts update, the escape fires on the looming clip, thrown discs fire the escape circuit in live mode and a
sideways bar does not, sugar drives the feeding motor neuron and bitter suppresses it, a looming clip played as a
video file gives the same escape count, giant-fiber rate and Fly Score as the offline pipeline, the simulation
keeps up with real time under load, and no JavaScript errors occur.

## Repository layout

| Path | Contents |
|---|---|
| `flyreact.py` | One command: setup, run a clip, open the viewer |
| `viewer/` | The 3D viewer, the live-mode simulation, and their data |
| `pipeline/` | Feature extraction, mapping, simulation, export |
| `docs/` | Method, results format, a report per phase, and [a methods note for expert review](docs/METHODS_NOTE.md) |
| `app/` | The first version: a single-file app that estimated activity with formulas (not simulated) |

## Sources and licences

- Dorkenwald et al., "Neuronal wiring diagram of an adult brain", *Nature* 634, 124–138 (2024).
  [doi:10.1038/s41586-024-07558-y](https://doi.org/10.1038/s41586-024-07558-y)
- Schlegel et al., "Whole-brain annotation and multi-connectome cell typing of Drosophila", *Nature* 634,
  139–152 (2024). [PubMed 39358521](https://pubmed.ncbi.nlm.nih.gov/39358521/)
- von Reyn et al., "A spike-timing mechanism for action selection", *Nat. Neurosci.* 17, 962–970 (2014).
  [doi:10.1038/nn.3741](https://doi.org/10.1038/nn.3741)
- von Reyn et al., "Feature integration drives probabilistic behavior in the Drosophila escape response",
  *Neuron* 94, 1190–1204 (2017). [doi:10.1016/j.neuron.2017.05.036](https://doi.org/10.1016/j.neuron.2017.05.036)
- Klapoetke et al., "Ultra-selective looming detection from radial motion opponency", *Nature* 551, 237–241
  (2017). [doi:10.1038/nature24626](https://doi.org/10.1038/nature24626)
- Ache et al., "Neural basis for looming size and velocity encoding in the Drosophila giant fiber escape
  pathway", *Curr. Biol.* 29, 1073–1081 (2019). [doi:10.1016/j.cub.2019.01.079](https://doi.org/10.1016/j.cub.2019.01.079)
- Neuron shapes: skeletons from the supplemental files of Schlegel et al.,
  [zenodo.org/records/10877326](https://zenodo.org/records/10877326), thinned by
  [pipeline/export_shapes.py](pipeline/export_shapes.py).
- Shiu et al., "A Drosophila computational brain model reveals sensorimotor processing", *Nature* 634, 210–219
  (2024). [doi:10.1038/s41586-024-07763-9](https://doi.org/10.1038/s41586-024-07763-9).
  Code: [philshiu/Drosophila_brain_model](https://github.com/philshiu/Drosophila_brain_model) (MIT).

The code in this repository is released under the [MIT licence](LICENSE).

The neuron positions and groupings in `viewer/data/` are derived from FlyWire data, which FlyWire releases under
CC BY-NC 4.0 (see the [FlyWire guidelines](https://flywire.ai/guidelines)): attribution required, non-commercial
use only.
