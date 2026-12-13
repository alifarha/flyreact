"""Experiment: the senses the Shiu et al. model was validated on (taste, antennal touch), and a steering readout.

Uses the Brian2-free model (live_feasibility.py, 0.6 ms step). Sensory neurons are taken from the FlyWire
annotations (taste neurons by modality, antennal JO neurons by zone); the original paper's own lists use
older neuron IDs. MN9 is the ID used in the original repo.
  1. Sugar taste neurons at 150 Hz -> proboscis motor neuron MN9 (the paper's headline result).
  2. Sugar + bitter -> MN9 should drop (the paper reports that bitter suppresses it).
  3. Antennal touch (JO-CE + JO-F) -> which descending neurons respond most?
  4. Looming shown to the LEFT eye only, then the RIGHT eye only -> left/right difference in descending neurons
     linked to steering (DNa01, DNa02) and in the two giant fibers.
Usage: python pipeline/experiments/senses_test.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "pipeline" / "experiments"))
import live_feasibility as lf  # noqa: E402

MN9 = 720575940660219265
DT, SECS = 0.6, 3.0


def main():
    n, indptr, post, w = lf.load_csr()
    comp = pd.read_csv(lf.REPO / "Completeness_783.csv", index_col=0)
    idx = pd.Series(np.arange(n), index=comp.index)
    ann = pd.read_csv(ROOT / "data/flywire/Supplemental_file1_neuron_annotations.tsv", sep="\t", low_memory=False,
                      usecols=["root_id", "super_class", "cell_class", "cell_sub_class", "cell_type", "side"])
    ann = ann[ann.root_id.isin(idx.index)].assign(i=lambda d: d.root_id.map(idx).astype(int))
    ct = ann.cell_type.fillna("")
    g = {"neu_sugar": ann[ann.cell_sub_class == "sugar"].i.to_numpy(),          # labellar sugar taste neurons (LB3c)
         "neu_bitter": ann[ann.cell_sub_class == "bitter"].i.to_numpy(),        # bitter taste neurons (LB1a)
         "neu_water": ann[ann.cell_sub_class == "water"].i.to_numpy(),          # water taste neurons (LB3a)
         "neu_JON_CE": ann[ct.str.match(r"JO-[CE]")].i.to_numpy(),              # antennal mechanosensory neurons, zones C and E
         "neu_JON_F": ann[ct.str.match(r"JO-F")].i.to_numpy()}                  # zone F
    print({k: len(v) for k, v in g.items()}, "MN9 index", int(idx[MN9]))
    bins = int(SECS * 10)

    def run(groups):                                   # groups: list of (indices, rate Hz)
        t = np.unique(np.concatenate([i for i, _ in groups]))
        rates = np.zeros((bins, len(t)), np.float32)
        for i, hz in groups:
            rates[:, np.isin(t, i)] = hz
        counts, _ = lf.simulate(n, indptr, post, w, t, rates, DT)
        return counts.sum(0) / SECS                     # Hz per neuron

    r = run([(g["neu_sugar"], 150)])
    print(f"1. sugar 150 Hz           -> MN9 {r[idx[MN9]]:.1f} Hz")
    r2 = run([(g["neu_sugar"], 150), (g["neu_bitter"], 150)])
    print(f"2. sugar + bitter 150 Hz  -> MN9 {r2[idx[MN9]]:.1f} Hz")
    rw = run([(g["neu_water"], 150)])
    print(f"   water 150 Hz           -> MN9 {rw[idx[MN9]]:.1f} Hz")
    rj = run([(np.concatenate([g["neu_JON_CE"], g["neu_JON_F"]]), 150)])
    dn = ann[ann.super_class == "descending"].assign(hz=lambda d: rj[d.i.to_numpy()]).sort_values("hz", ascending=False)
    print("3. antennal touch 150 Hz  -> top descending neurons:", ", ".join(f"{t}({s[0]}) {h:.0f} Hz" for t, s, h in zip(dn.cell_type.head(8), dn.side.head(8), dn.hz.head(8))))
    print(f"   descending neurons above 5 Hz: {(dn.hz > 5).sum()} of {len(dn)}; MN9 {rj[idx[MN9]]:.1f} Hz")
    dn.head(12)[["root_id", "i", "cell_type", "side", "hz"]].to_csv(ROOT / "results/live/touch_top_dn.csv", index=False)

    # 4. one-eyed looming, from the looming clip's own input rates
    inp = pd.read_csv(ROOT / "results/mapping/input_neurons.csv")
    z = np.load(ROOT / "results/sim/test_loom_dark/rates_in.npz")
    for eye in "LR":
        d = inp[inp.side == eye]
        t = np.array(sorted(d.model_index.unique())); pos = {m: k for k, m in enumerate(t)}
        rates = np.zeros((bins, len(t)), np.float32)
        for ch, dd in d.groupby("channel"):
            cols = [pos[m] for m in dd.model_index]
            rates[:, cols] = np.maximum(rates[:, cols], z[ch + eye][:bins, None])
        counts, _ = lf.simulate(n, indptr, post, w, t, rates, DT)
        hz = counts.sum(0) / SECS
        out = []
        for ct in ["DNa01", "DNa02", "DNp01", "DNp02", "DNp04", "DNp11"]:
            a = ann[ann.cell_type == ct]
            out.append(f"{ct} L {hz[a[a.side == 'left'].i].mean():.1f} / R {hz[a[a.side == 'right'].i].mean():.1f}")
        print(f"4. looming to the {eye} eye only -> " + ";  ".join(out))


if __name__ == "__main__":
    main()
