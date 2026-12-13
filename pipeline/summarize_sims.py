"""Phase 4 summary: per clip, mean group firing rates (mean ± sd across seeds) and escape events.

An escape event = a 100 ms bin in which the giant fiber (either DNp01) spikes, after >= 500 ms without
GF spikes (so one sustained burst counts once). Usage: python pipeline/summarize_sims.py
Writes results/sim/summary.csv and prints a table.
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
GROUPS = ["opticL", "opticR", "mushroom", "central", "lateral", "giant", "descending"]


def events(gf_times, gap=0.5):
    ev, last = [], -1e9
    for t in np.sort(gf_times):
        if t - last >= gap:
            ev.append(t)
        last = t
    return ev


rows = []
for d in sorted((ROOT / "results/sim").glob("*/")):
    seeds = sorted(d.glob("seed*.npz"))
    if not seeds:
        continue
    per = []
    for f in seeds:
        z = np.load(f)
        gr = dict(zip(z["group_names"], z["group_rates"].mean(1)))
        gf = z["gf_spikes"][:, 1] if len(z["gf_spikes"]) else np.array([])
        per.append({**{g: float(gr.get(g, np.nan)) for g in GROUPS},
                    "escapes": len(events(gf)), "spikes_per_s": float(z["count"].sum()) / float(z["sim_s"]),
                    "active": int(len(np.unique(z["neuron"]))), "wall_per_s": float(z["wall_sim_s"]) / float(z["sim_s"])})
    df = pd.DataFrame(per)
    row = {"clip": d.name, "seeds": len(seeds)}
    for c in df.columns:
        row[c] = df[c].mean()
        row[c + "_sd"] = df[c].std(ddof=0)
    rows.append(row)
out = pd.DataFrame(rows)
out.to_csv(ROOT / "results/sim/summary.csv", index=False)
pd.set_option("display.width", 200)
show = out[["clip", "seeds", "opticL", "opticR", "descending", "descending_sd", "central", "mushroom", "giant", "giant_sd", "escapes", "escapes_sd", "spikes_per_s", "active"]]
print(show.round(2).to_string(index=False))
