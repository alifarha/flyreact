"""Phase 2 check: compare Python features (from the exported .mp4) with the browser's own
analyze() values (recorded while rendering the same frames). Run after export_sample_clips.py and
  python pipeline/extract_features.py clips/samples/*.mp4 --per_frame
"""
import json, glob, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
KEYS = ["motionL", "motionR", "novelty", "dark", "loomAcc"]
print(f"{'clip':18s} " + " ".join(f"{k:>16s}" for k in KEYS) + "   (Pearson r | mean py/browser)")
for f in sorted(glob.glob(str(ROOT / "results/features/browser_reference/*.browser.json"))):
    ref = json.load(open(f)); name = ref["clip"]
    sub = sys.argv[1] if len(sys.argv) > 1 else ""
    py = json.load(open(ROOT / "results/features" / sub / f"{name}.features.json"))["perFrame"]
    n = min(len(ref["perFrame"]), len(py))
    cells = []
    for k in KEYS:
        a = np.array([r[k] for r in ref["perFrame"][:n]]); b = np.array([r[k] for r in py[:n]])
        r = np.corrcoef(a, b)[0, 1] if a.std() > 0 and b.std() > 0 else float("nan")
        ratio = b.mean() / a.mean() if a.mean() > 0 else float("nan")
        cells.append(f"{r:7.3f} | {ratio:5.2f}")
    print(f"{name:18s} " + " ".join(f"{c:>16s}" for c in cells))
