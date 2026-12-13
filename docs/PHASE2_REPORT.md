# Phase 2 report: video → features

Date: 2026-10-04 · Status: **done**

## What was built
| File | What it does |
|---|---|
| `pipeline/extract_features.py` | Video → features per 100 ms bin (CSV + JSON, optional 30×40 motion maps `.npz`). Port of `analyze()` in `app/flyreact.html`, constants exactly as in the project brief. |
| `pipeline/export_sample_clips.py` + `pipeline/sample_clips.js` | Renders the apps' procedural samples frame by frame in headless Chromium and saves them as H.264 MP4 (320×240, 60 fps, 10 s). Both sets: the 4 from `app/flyreact.html` (`html_*`) and the 4 from the Replit app (`replit_*`). Drawing code copied unchanged. Also records the browser's own feature values per frame. |
| `pipeline/check_features.py` | Compares the Python features (from the MP4) with the browser's values. |
| `pipeline/make_synthetic_sample.py` | Writes the synthetic test file for the Replit app (see `docs/RESULTS_FORMAT.md`). |
| `clips/samples/*.mp4`, `results/features/` | Exported clips and their features. |

Speed: feature extraction takes < 1 s for all eight 10 s clips. Not a bottleneck.

## Verification
The port reproduces the browser exactly when it downsamples the same way the browser does
(`--resize browser`, bilinear): Pearson r ≥ 0.98 for every feature on every clip, means within a few %
(remaining differences are H.264 compression). Same results on the Mac and in the cloud (max diff ~1e-4,
video decoder differences).

**Default is `--resize area` (average of all pixels in each of the 40×30 cells) instead.** The browser's
bilinear downsampling samples only a few pixels per cell, so thin lines and small objects flicker
(aliasing). That creates fake motion and fake "looming": e.g. on `html_racer` the browser reports looming
that area averaging doesn't (r = 0.13), and small objects like the pong ball give jumpy motion. Area
averaging is also closer to what an ommatidium does (pool light over its field). For large, real-footage
features the two agree (`html_invaders`: r ≥ 0.99).

## Feature summary (area resize, 60 analysis frames/s)
| Clip | motion L | motion R | novelty | dark share | loomAcc (mean / max) |
|---|---|---|---|---|---|
| html_invaders | 0.0075 | 0.0115 | 0.0912 | 0.10 | 0.0221 / 0.154 |
| html_pong | 0.0017 | 0.0018 | 0.0089 | 0.00 | 0 / 0 |
| html_puzzle | 0.0003 | 0.0002 | 0.0038 | 0.00 | 0 / 0 |
| html_racer | 0.0215 | 0.0213 | 0.0193 | 0.97 | 0 / 0 |
| replit_arcade | 0.0008 | 0.0008 | 0.0052 | 0.00 | 0 / 0 |
| replit_blocks | 0.0003 | 0.0003 | 0.0021 | 0.00 | 0 / 0 |
| replit_racing | 0.0019 | 0.0022 | 0.0127 | 0.98 | 0 / 0 |
| replit_space | 0.0026 | 0.0032 | 0.0243 | 0.01 | 0.0006 / 0.006 |

## Findings that matter later
1. **The two frontends have drifted apart.** The Replit app uses different extraction constants than
   the project brief / `app/flyreact.html` (dark threshold 80/255 ≈ 0.31 vs 0.22, smoothing 0.35 vs 0.3, loom
   margin 0.0015 vs 0.002, decay 0.88 vs 0.85, 20 analysis steps/s vs ~60, stretch-to-4:3 vs crop) and
   different sample clips. The Python pipeline follows the project brief. In simulated mode this stops mattering,
   because the app will read features and activity from the results file.
2. **The Replit samples are much weaker stimuli** than the original ones under the same definitions:
   space shooter looming ~37× lower than `html_invaders`, racing motion ~10× lower than `html_racer`.
   Their formula scores aren't comparable with the 77 / 50 / 20 / 5 quoted for the original samples.
3. **The looming feature only sees dark things growing.** Racing scenes are ~97% "dark" pixels, so they can
   never loom under this definition, whatever happens on screen. Dark-themed games are therefore
   structurally penalised on Escape. Say this in the Method section, or fix it in Phase 3 (e.g. use contrast
   against the local background instead of absolute darkness).
4. Per-frame constants (0.97, 0.7, 0.85) make features depend on the analysis rate; it's fixed at 60/s
   (`--fps`) so results don't depend on each video's frame rate.

## Rerun
```bash
source .venv/bin/activate
uv pip install -r pipeline/requirements.txt            # adds opencv-python-headless
python pipeline/extract_features.py clips/*.mp4 --save_maps     # your own clips
# Optional, re-export samples (needs: pip install playwright && playwright install chromium)
python pipeline/export_sample_clips.py
python pipeline/extract_features.py clips/samples/*.mp4 --per_frame && python pipeline/check_features.py
```
