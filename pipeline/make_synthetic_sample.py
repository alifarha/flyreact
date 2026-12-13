"""Build a SYNTHETIC test file in the results format (docs/RESULTS_FORMAT.md).

The inputs (features) are real, extracted from the exported Replit "Space shooter" sample.
The brain activity is MADE UP with simple formulas, only so the Replit app can be built and tested
before real simulation results exist. The file is flagged meta.synthetic = true and must never
be presented as a simulation result.

Usage: python pipeline/make_synthetic_sample.py [features.json] [out.json]
"""
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
src = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results/features/replit_space.features.json"
out = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "results/sample/synthetic_replit_space.results.json"

f = json.loads(src.read_text())
bins = f["bins"]
n = len(bins)
col = lambda k: np.array([b[k] for b in bins])
mL, mR, nov, loom = col("motionL"), col("motionR"), col("novelty"), col("loomAcc")
sat = lambda x, k: 1 - np.exp(-x * k)
rng = np.random.default_rng(0)
noise = lambda: rng.normal(0, 0.015, n)

level = {
    "opticL": sat(mL, 120), "opticR": sat(mR, 120), "mushroom": sat(nov, 25),
    "central": np.clip(np.abs(mL - mR) * 80 + 0.2 * sat((mL + mR) / 2, 120), 0, 1),
    "lateral": np.full(n, 0.02), "giant": sat(loom, 400),
}
level["descending"] = np.clip(0.5 * level["giant"] + 0.3 * level["central"] + 0.2 * (level["opticL"] + level["opticR"]) / 2, 0, 1)
regions = {}
for k, v in level.items():
    v = np.clip(v + noise(), 0, 1)
    regions[k] = {"level": [round(float(x), 4) for x in v],
                  "rateHz": [round(float(x * 40), 2) for x in v],
                  "sdHz": [round(float(abs(x) * 4 + 0.2), 2) for x in v],
                  "nNeurons": 0}

g = np.array(regions["giant"]["level"])
esc = [round(i * f["binMs"] / 1000, 2) for i in range(1, n) if g[i] > 0.5 >= g[i - 1]]

# Made-up neuron dots in rough region areas (frontal view, 0-1). Real positions come in Phase 5.
areas = {"opticL": (0.17, 0.42, 0.12, 0.2), "opticR": (0.83, 0.42, 0.12, 0.2), "mushroom": (0.5, 0.25, 0.14, 0.06),
         "central": (0.5, 0.4, 0.08, 0.03), "lateral": (0.35, 0.37, 0.04, 0.03), "giant": (0.5, 0.55, 0.02, 0.08),
         "descending": (0.5, 0.75, 0.02, 0.12)}
items = []
for k, (cx, cy, rx, ry) in areas.items():
    lv = np.array(regions[k]["level"])
    for j in range(40):
        a, r = rng.uniform(0, 2 * np.pi), np.sqrt(rng.uniform())
        p = lv * 0.25  # spike probability per bin
        spikes = [round(i * f["binMs"] / 1000 + float(rng.uniform(0, 0.1)), 3) for i in range(n) if rng.uniform() < p[i]]
        items.append({"id": f"synthetic-{k}-{j}", "region": k, "x": round(cx + np.cos(a) * r * rx, 4),
                      "y": round(cy + np.sin(a) * r * ry, 4), "spikes": spikes})

mean = lambda k: float(np.mean(regions[k]["level"]))
vis, es, mo, nv = 30 * mean("opticL") / 2 + 30 * mean("opticR") / 2, min(30, 6 * len(esc) + 30 * mean("giant")), 25 * mean("descending"), 15 * mean("mushroom")
score = round(vis + es + mo + nv)
grade = "Full alarm" if score >= 85 else "Alarmed" if score >= 70 else "Alert" if score >= 55 else "Stirred" if score >= 40 else "Unbothered"
peak_i = int(np.argmax(g + np.array(regions["opticL"]["level"])))

doc = {
    "format": "flyreact-results/1", "clip": "synthetic_replit_space",
    "title": "TEST DATA: Space shooter sample (synthetic, not simulated)",
    "video": {"file": "replit_space.mp4", "durationS": f["durationS"]},
    "binMs": f["binMs"], "nBins": n, "seeds": 0, "regions": regions,
    "escapeEvents": [{"t": t, "seedsAgreeing": 0} for t in esc],
    "score": {"score": score, "grade": grade, "visualDrive": round(vis, 1), "escape": round(es, 1),
              "motor": round(mo, 1), "novelty": round(nv, 1), "escapeEvents": len(esc), "duration": f["durationS"],
              "peakTime": round(peak_i * f["binMs"] / 1000, 2), "peakDriver": "looming in the giant fibers", "seedSpread": 0},
    "neurons": {"positions": "synthetic", "items": items},
    "inputs": {"features": ["motionL", "motionR", "novelty", "loomAcc"],
               "values": {k: [round(float(x), 6) for x in col(k)] for k in ["motionL", "motionR", "novelty", "loomAcc"]}},
    "meta": {"synthetic": True, "simulated": False,
             "note": "Real video features; activity, neurons and score are made up for app testing only.",
             "model": "none (synthetic)", "connectome": "none", "mapping": "none",
             "pipelineVersion": "phase2-sample", "createdAt": str(date.today())},
}
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(doc, separators=(",", ":")))
print(f"wrote {out} ({out.stat().st_size // 1024} KB), synthetic score {score} ({grade}), {len(esc)} escape events")
