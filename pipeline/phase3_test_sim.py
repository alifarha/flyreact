"""Phase 3 check: do the mapped visual neurons reach the rest of the brain in the model?

Drives input channels from results/mapping/input_neurons.csv at constant rates (no video yet) and
reports the mean firing rate of each readout group plus the giant fiber (DNp01). Uses the Shiu et al.
model unchanged, with ONE PoissonGroup feeding all input neurons (each Poisson spike adds w_syn * f_poi
to the target, exactly the repo's input strength; see docs/PHASE1_REPORT.md for why not PoissonInput).

Usage: python pipeline/phase3_test_sim.py [--t_ms 500] [--seeds 3]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "brain_model" / "Drosophila_brain_model"
sys.path.insert(0, str(REPO))
from brian2 import Network, PoissonGroup, Synapses, SpikeMonitor, Hz, ms, seed as b2seed  # noqa: E402
from model import create_model, default_params as P  # noqa: E402

TESTS = {
    "blank": {},
    "motion_rightward": {"T4bL": 100, "T5bL": 100, "T4aR": 100, "T5aR": 100},
    "motion_all_dirs": {f"{t}{d}{s}": 100 for t in ("T4", "T5") for d in "abcd" for s in "LR"},
    "loom_LPLC2": {"LPLC2L": 100, "LPLC2R": 100},
    "loom_LC4": {"LC4L": 100, "LC4R": 100},
    "loom_both": {"LPLC2L": 100, "LPLC2R": 100, "LC4L": 100, "LC4R": 100},
    "lamina_L1_L2": {"L1L": 50, "L1R": 50, "L2L": 50, "L2R": 50},
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t_ms", type=float, default=500)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    inp = pd.read_csv(ROOT / "results/mapping/input_neurons.csv")
    rd = pd.read_csv(ROOT / "results/mapping/readout_neurons.csv")
    inp["key"] = inp.channel + inp.side
    targets = np.array(sorted(inp.model_index.unique()))
    pos = {m: i for i, m in enumerate(targets)}

    t0 = time.time()
    neu, syn, mon = create_model(REPO / "Completeness_783.csv", REPO / "Connectivity_783.parquet", P)
    pg = PoissonGroup(len(targets), rates=0 * Hz)
    feed = Synapses(pg, neu, on_pre="v += w_in", namespace={"w_in": P["w_syn"] * P["f_poi"]})
    feed.connect(i=np.arange(len(targets)), j=targets)
    neu.rfc[targets] = 0 * ms                       # as in the repo for Poisson-driven neurons
    net = Network(neu, syn, mon, pg, feed)
    net.store("init")
    print(f"[build] {time.time() - t0:.1f}s, {len(targets)} input neurons", flush=True)

    groups = {g: d.model_index.values for g, d in rd.groupby("group")}
    T = a.t_ms / 1000
    results = {}
    for name, drive in TESTS.items():
        if a.only and name not in a.only:
            continue
        rates = np.zeros(len(targets))
        for key, hz in drive.items():
            for m in inp.loc[inp.key == key, "model_index"]:
                rates[pos[m]] = hz
        per_seed = []
        for s in range(a.seeds):
            net.restore("init")
            pg.rates = rates * Hz
            b2seed(s)
            t1 = time.time()
            net.run(a.t_ms * ms)
            wall = time.time() - t1
            counts = np.bincount(np.asarray(mon.i[:]), minlength=len(neu))
            # exclude directly driven neurons from group means so we see network effects only
            driven = set(targets[rates > 0])
            row = {}
            for g, ids in groups.items():
                ids2 = [i for i in ids if i not in driven]
                row[g] = float(counts[ids2].mean() / T) if ids2 else float("nan")
            row["gf_hz"] = float(counts[groups["giant"]].mean() / T)
            row["active_neurons"] = int((counts > 0).sum())
            row["wall_s_per_sim_s"] = wall / T
            per_seed.append(row)
        df = pd.DataFrame(per_seed)
        results[name] = {"mean": df.mean().round(3).to_dict(), "sd": df.std().round(3).to_dict()}
        m = results[name]["mean"]
        print(f"{name:18s} GF {m['gf_hz']:6.1f} Hz | DN {m['descending']:5.2f} | KC {m['mushroom']:5.2f} | "
              f"CX {m['central']:5.2f} | LH {m['lateral']:5.2f} | optic L/R {m['opticL']:5.2f}/{m['opticR']:5.2f} | "
              f"active {m['active_neurons']:7.0f} | {m['wall_s_per_sim_s']:.1f} s/sim-s", flush=True)
    out = ROOT / "results" / "phase3"
    out.mkdir(parents=True, exist_ok=True)
    (out / "test_sim.json").write_text(json.dumps({"t_ms": a.t_ms, "seeds": a.seeds, "tests": TESTS, "results": results}, indent=1))


if __name__ == "__main__":
    main()
