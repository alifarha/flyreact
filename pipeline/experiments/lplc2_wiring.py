"""Experiment: do the estimated T4/T5 positions show LPLC2's known wiring pattern?

Klapoetke et al. (Nature 2017) showed that an LPLC2 neuron's dendrites in the four lobula-plate layers each
spread in that layer's preferred motion direction, away from the centre: the neuron sees motion pointing OUTWARD
from its centre in all four directions. If our position estimates (retinotopy.py) are right, then for a given
LPLC2 neuron the T4/T5 inputs of type c (upward motion) should sit above those of type d (downward), and the
inputs of type a (front-to-back) should sit behind those of type b (back-to-front).
The second comparison also tells us which end of the lobula plate's short axis looks forward.

Usage: python pipeline/experiments/lplc2_wiring.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT / "brain_model" / "Drosophila_brain_model"


def main():
    pos = pd.read_csv(ROOT / "results/retinotopy/t4t5_positions.csv")
    inp = pd.read_csv(ROOT / "results/mapping/input_neurons.csv")
    up, medial = np.zeros(len(pos)), np.zeros(len(pos))
    for side, d in pos.groupby("side"):
        ax1 = np.array(json.loads(d.ax1.iloc[0])); ax2 = np.array(json.loads(d.ax2.iloc[0]))
        up[d.index] = d.s1 * (-1 if ax1[1] > 0 else 1) / 1000                       # micrometres, dorsal positive
        medial[d.index] = d.s2 * np.sign(ax2[0]) * (1 if side == "L" else -1) / 1000   # medial positive
    pos["up"], pos["medial"] = up, medial
    pos["dir"] = pos.channel.str[-1]
    p = pos.set_index("model_index")
    lplc2 = inp[inp.channel == "LPLC2"][["model_index", "side"]].drop_duplicates()
    con = pd.read_parquet(REPO / "Connectivity_783.parquet", columns=["Presynaptic_Index", "Postsynaptic_Index", "Connectivity", "Excitatory x Connectivity"])
    con = con[con.Postsynaptic_Index.isin(lplc2.model_index) & con.Presynaptic_Index.isin(p.index)]
    con = con.join(p[["up", "medial", "dir", "channel"]], on="Presynaptic_Index")
    print(f"{len(lplc2)} LPLC2 neurons; T4/T5 -> LPLC2 connections: {len(con):,}, synapses {con.Connectivity.sum():,} "
          f"(per LPLC2 neuron: {con.Connectivity.sum() / len(lplc2):.0f})")
    print("synapses by input type:", con.groupby("channel").Connectivity.sum().to_dict())
    print("sign of these connections in the model:", con["Excitatory x Connectivity"].gt(0).mean().round(3), "excitatory")
    wmean = lambda d, col: np.average(d[col], weights=d.Connectivity)
    rows = []
    for post, d in con.groupby("Postsynaptic_Index"):
        g = {k: v for k, v in d.groupby("dir")}
        if all(k in g and g[k].Connectivity.sum() >= 5 for k in "abcd"):
            rows.append({"c_minus_d_up": wmean(g["c"], "up") - wmean(g["d"], "up"),
                         "a_minus_b_medial": wmean(g["a"], "medial") - wmean(g["b"], "medial")})
    r = pd.DataFrame(rows)
    for col, text in (("c_minus_d_up", "upward-motion inputs sit ABOVE downward-motion inputs"),
                      ("a_minus_b_medial", "front-to-back inputs sit MEDIAL of back-to-front inputs")):
        v = r[col]
        print(f"{text}: mean {v.mean():+.1f} um, median {v.median():+.1f} um, positive in {(v > 0).mean():.0%} of {len(v)} LPLC2 neurons")
    r.to_csv(ROOT / "results/retinotopy/lplc2_wiring.csv", index=False)


if __name__ == "__main__":
    main()
