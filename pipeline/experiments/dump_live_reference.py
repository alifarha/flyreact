"""Reference data for check_live_features.mjs: the 40x30 grids of a clip and the Python features per frame.
Usage: python pipeline/experiments/dump_live_reference.py   -> results/live/grid_<clip>.f32, ref_<clip>.json"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "pipeline"))
import extract_features as ef  # noqa: E402

p = ef.Params()
(ROOT / "results/live").mkdir(parents=True, exist_ok=True)
for clip, path in [("test_loom_dark", "clips/tests/test_loom_dark.mp4"), ("wardogs_fps", "clips/wardogs_fps.mp4")]:
    gen = ef.iter_frames(ROOT / path, p)
    next(gen)
    grids = np.stack([ef.to_grid(f, p) for _, f in gen]).astype("<f4")
    grids.tofile(ROOT / f"results/live/grid_{clip}.f32")
    fx, rows = ef.FeatureExtractor(p), []
    for g in grids:
        out = fx.step(g.copy())
        rows.append(None if out is None else out[0])
    (ROOT / f"results/live/ref_{clip}.json").write_text(json.dumps(rows))
    print(clip, grids.shape)
