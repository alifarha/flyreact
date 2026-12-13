"""Experiment: turn flyvis responses (results/flyvis/<clip>.npz) into input rates for the whole-brain model.

Each FlyWire T4a-d / T5a-d / L1 / L2 neuron is given the response of one flyvis cell of the same type and eye.
NOTE: the column is picked at random (fixed seed), because we have no table that says which FlyWire neuron sits
in which visual column. Population statistics are kept, the retinotopic map is not.
rate = maxHz * x / (x + x50), with maxHz from pipeline/mapping.json and x50 = the 90th percentile of the type's
response over the four test clips (our choice).

Variants written per clip:
  fv_<clip>    flyvis drives T4/T5/L1/L2; LPLC2 and LC4 get NO direct input (only what the connectome carries)
  fvh_<clip>   same, plus LPLC2/LC4 driven by our own looming detector as before (hybrid)

Usage: python pipeline/experiments/flyvis_to_rates.py test_loom_dark test_bar_right ...
Then:  python pipeline/simulate_clip.py --rates_npz results/flyvis/rates/fv_test_loom_dark.npz --seeds 0
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FV = ROOT / "results" / "flyvis"
REF = ["test_loom_dark", "test_loom_bright", "test_bar_right", "test_bar_up"]
TYPES = ["T4a", "T4b", "T4c", "T4d", "T5a", "T5b", "T5c", "T5d", "L1", "L2"]


def main():
    cfg = json.loads((ROOT / "pipeline" / "mapping.json").read_text())
    max_hz = {c["name"]: c["maxHz"] for c in cfg["channels"]}
    inp = pd.read_csv(ROOT / "results/mapping/input_neurons.csv")
    ref = [np.load(FV / f"{c}.npz") for c in REF]
    x50 = {t: float(np.percentile(np.concatenate([z[t + s].ravel() for z in ref for s in "LR"]), 90)) for t in TYPES}
    print("x50:", {t: round(v, 3) for t, v in x50.items()})
    rng = np.random.default_rng(783)
    column = {int(m): int(rng.integers(721)) for m in inp.model_index}      # same assignment for every clip
    (FV / "rates").mkdir(exist_ok=True)
    for clip in sys.argv[1:]:
        z = np.load(FV / f"{clip}.npz")
        old = np.load(ROOT / "results/sim" / clip / "rates_in.npz")
        n_bins = min(len(z["T4aR"]), len(old["LPLC2L"]))
        for variant in ("fv", "fvh"):
            targets, cols = [], []
            for (ch, side), d in inp.groupby(["channel", "side"]):
                idx = d.model_index.to_numpy()
                if ch in TYPES:
                    x = z[ch + side][:n_bins][:, [column[int(m)] for m in idx]]
                    r = max_hz[ch] * x / (x + x50[ch])
                elif variant == "fvh":
                    r = np.repeat(old[ch + side][:n_bins, None], len(idx), 1)
                else:
                    continue
                targets.append(idx); cols.append(r.astype(np.float32))
            t = np.concatenate(targets); r = np.concatenate(cols, 1)
            order = np.argsort(t)
            np.savez_compressed(FV / "rates" / f"{variant}_{clip}.npz", clip=f"{variant}_{clip}", binMs=100.0,
                                targets=t[order], rates=r[:, order])
            print(f"{variant}_{clip}: {len(t)} driven neurons, mean {r.mean():.1f} Hz, max {r.max():.1f} Hz")


if __name__ == "__main__":
    main()
