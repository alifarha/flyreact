"""Experiment: where does each T4/T5 neuron look? Estimate a visual-field position for every T4a-d / T5a-d
neuron from its traced shape, so that motion input can be given to the right neurons instead of to all of them.

T4 and T5 axons end in the lobula plate, which is a retinotopic sheet with four layers (a-d). Method:
  1. Take the branch points and tips of every T4/T5 skeleton (these mark arbors, not connecting fibres).
  2. The lobula plate is found from the data: the voxels where arbors of both T4 and T5 are dense
     (T4 dendrites are in the medulla, T5 dendrites in the lobula; only their axons share a neuropil).
  3. A neuron's position = centroid of its arbor nodes in those voxels.
  4. Per hemisphere, principal components of the positions: the two long axes span the sheet, the short
     one is depth. Built-in check: subtypes a, b, c, d must separate along depth (the four layers).

Needs data/flywire/sk_lod1_783_healed_ds2.parquet (see export_shapes.py).
Usage: python pipeline/experiments/retinotopy.py   ->  results/retinotopy/t4t5_positions.csv (+ .png)
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
SKEL = ROOT / "data" / "flywire" / "sk_lod1_783_healed_ds2.parquet"
OUT = ROOT / "results" / "retinotopy"
VOX = 4000.0          # nm
MIN_BOTH = 3          # arbor nodes of T4 and of T5 needed in a voxel to call it lobula plate


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    inp = pd.read_csv(ROOT / "results/mapping/input_neurons.csv")
    cells = inp[inp.channel.str.match(r"T[45][abcd]$")].drop_duplicates("root_id")[["root_id", "model_index", "channel", "side"]]
    print(f"reading {len(cells)} T4/T5 skeletons ...", flush=True)
    tab = pq.read_table(SKEL, columns=["node_id", "parent_id", "x", "y", "z", "neuron"],
                        filters=[("neuron", "in", cells.root_id.tolist())]).to_pandas()
    print(f"{tab.neuron.nunique()} found, {len(tab):,} nodes", flush=True)
    kids = tab.groupby(["neuron", "parent_id"]).size().rename("kids")
    tab = tab.join(kids, on=["neuron", "node_id"])
    arbor = tab[tab.kids.fillna(0) != 1].merge(cells, left_on="neuron", right_on="root_id")   # branch points and tips
    arbor["fam"] = arbor.channel.str[:2]
    vox = np.floor(arbor[["x", "y", "z"]].to_numpy() / VOX).astype(np.int64)
    arbor["vox"] = vox[:, 0] * 1_000_000 + vox[:, 1] * 1_000 + vox[:, 2]

    rows = []
    for side, a in arbor.groupby("side"):
        n = a.groupby(["vox", "fam"]).size().unstack(fill_value=0)
        lop = n.index[(n.get("T4", 0) >= MIN_BOTH) & (n.get("T5", 0) >= MIN_BOTH)]
        b = a[a.vox.isin(lop)]
        g = b.groupby("root_id")
        pos = g[["x", "y", "z"]].mean()
        pos["n"] = g.size()
        pos = pos[pos.n >= 3].join(cells.set_index("root_id"))
        xyz = pos[["x", "y", "z"]].to_numpy()
        c = xyz - xyz.mean(0)
        w, v = np.linalg.eigh(np.cov(c.T))
        order = np.argsort(w)[::-1]
        pcs = c @ v[:, order]
        pos["s1"], pos["s2"], pos["depth"] = pcs[:, 0], pcs[:, 1], pcs[:, 2]
        pos["ax1"] = [v[:, order[0]].round(3).tolist()] * len(pos)
        pos["ax2"] = [v[:, order[1]].round(3).tolist()] * len(pos)
        tot = (cells.side == side).sum()
        print(f"\nside {side}: lobula-plate voxels {len(lop)}, neurons placed {len(pos)} of {tot} "
              f"({len(pos) / tot:.0%}); sheet extent (nm, sd) {np.sqrt(w[order]).round(0)}")
        print("  sheet axis 1 (x, y, z):", v[:, order[0]].round(2), " axis 2:", v[:, order[1]].round(2), " depth:", v[:, order[2]].round(2))
        d = pos.groupby("channel").depth.agg(["mean", "std", "size"]).round(0)
        print("  depth by subtype (nm):", "  ".join(f"{k} {r['mean']:+.0f}±{r['std']:.0f}" for k, r in d.iterrows()))
        rows.append(pos.reset_index())
    out = pd.concat(rows)
    out.to_csv(OUT / "t4t5_positions.csv", index=False)
    print(f"\nwrote {OUT / 't4t5_positions.csv'} ({len(out)} neurons)")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(2, 2, figsize=(11, 9))
        for r, (side, d) in enumerate(out.groupby("side")):
            for ch, col in zip("abcd", ["tab:blue", "tab:orange", "tab:green", "tab:red"]):
                m = d.channel.str.endswith(ch)
                axes[r, 0].scatter(d.s1[m], d.s2[m], s=2, c=col, label=ch)
                axes[r, 1].scatter(d.s1[m], d.depth[m], s=2, c=col)
            axes[r, 0].set_title(f"{side}: sheet (axis 1 vs axis 2)"); axes[r, 1].set_title(f"{side}: axis 1 vs depth (layers a-d)")
            axes[r, 0].set_aspect("equal"); axes[r, 0].legend(markerscale=5)
        fig.tight_layout(); fig.savefig(OUT / "t4t5_positions.png", dpi=90)
    except ImportError:
        pass


if __name__ == "__main__":
    main()
