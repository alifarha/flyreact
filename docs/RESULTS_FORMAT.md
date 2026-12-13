# Results format: Mac pipeline → Replit app

> **Version 1.1 (2026-10-04, current, written by `pipeline/export_results.py`).** Changes from 1: no video
> (footage is never shown); `neurons.items[].b` / `.c` = the 100 ms bins in which the neuron fired and the spike
> count (seed 0) instead of exact spike times; `neurons.width/height` give the real brain proportions;
> `score.novelty` is `null` (mushroom body silent in this model) with `noveltyNote`; `score.provisional: true`;
> `regions.*.noiseRefHz` = the rate under the noise control used to scale `level`. The rest is as below.

One JSON file per clip, written by the Mac pipeline (Phase 5) and loaded by the Replit app,
which plays it in sync with the matching video. Version 1, 2026-10-04.

Region keys match the Replit app's `REGION_KEYS` so its brain view, region table and timeline can
read them directly: `opticL, opticR, mushroom, central, lateral, giant, descending`.

```jsonc
{
  "format": "flyreact-results/1",
  "clip": "space-shooter-gameplay",          // id, also the default video file name stem
  "title": "Space shooter (gameplay)",        // display name
  "video": { "file": "space-shooter-gameplay.mp4", "durationS": 20.0 },
  "binMs": 100,                                // all arrays below have one value per bin
  "nBins": 200,
  "seeds": 3,                                  // independent simulation runs averaged

  "regions": {
    "opticL": {
      "level":  [0.02, 0.10, ...],             // 0–1 display value: (rate − control floor) / (ceiling − floor), clipped
      "rateHz": [3.1, 8.4, ...],               // mean firing rate per neuron in the region, mean over seeds
      "sdHz":   [0.4, 0.9, ...],               // standard deviation across seeds
      "nNeurons": 12345                        // neurons counted in this region
    },
    "opticR": { ... }, "mushroom": { ... }, "central": { ... },
    "lateral": { ... }, "giant": { ... }, "descending": { ... }
  },

  "escapeEvents": [                            // giant fiber (DNp01) spiking
    { "t": 4.2, "seedsAgreeing": 3 }           // seconds; how many of the seeds spiked within this bin ±1
  ],

  "score": {                                   // same fields as the app's ScoreResult (no change to the score panel)
    "score": 62, "grade": "Alert",
    "visualDrive": 21.4, "escape": 15.0, "motor": 14.2, "novelty": 11.0,
    "escapeEvents": 2, "duration": 20.0,
    "peakTime": 4.2, "peakDriver": "looming in the giant fibers",
    "seedSpread": 3.1                          // ± points across seeds
  },

  "neurons": {                                 // optional: real neurons for the brain view
    "positions": "fixed-2d",                   // x,y: FlyWire soma/centroid coordinates projected to 2D, 0–1, frontal view
    "items": [
      { "id": "720575940...", "region": "opticL", "x": 0.12, "y": 0.40, "spikes": [0.31, 0.88] }  // spike times (s), seed 0
    ]
  },

  "inputs": {                                  // what was fed in, for the Method section and debugging
    "features": ["motionL", "motionR", "novelty", "loomAcc"],
    "values": { "motionL": [...], "motionR": [...], "novelty": [...], "loomAcc": [...] }
  },

  "meta": {
    "synthetic": false,                        // true ONLY for test files; the app must show a banner when true
    "simulated": true,
    "model": "Shiu et al. leaky integrate-and-fire whole-brain model",
    "connectome": "FlyWire v783",
    "mapping": "docs/METHOD.md",
    "pipelineVersion": "…", "createdAt": "2026-10-…"
  }
}
```

## Rules for the app
- **Video stays local or curated.** Simulated results come from the Mac. The video is either a file the
  visitor already has, or a clip published with the results (only footage we're allowed to show).
- The compound-eye view keeps working as today: it is computed live from the playing video.
- Brain view, region table, timeline and score come from this file, not from formulas, in simulated mode.
- Interpolate between 100 ms bins for smooth animation; never invent activity between files.
- `meta.synthetic: true` → show "Test data, not a simulation result". `meta.simulated: false` → don't load.
- Simulated results go on a separate "Simulated" board, never mixed with visitor-estimated scores.

## Test file
`results/sample/synthetic_replit_space.results.json` follows this format, built from the real features of the
exported Replit "Space shooter" sample, with **made-up activity** (`meta.synthetic: true`). It exists only so
the app can be built and tested before real simulations exist. Regenerate with
`python pipeline/make_synthetic_sample.py`.
