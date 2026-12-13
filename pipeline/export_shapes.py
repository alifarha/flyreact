"""Export traced shapes (skeletons) of the escape-pathway neurons for the viewer.

Neurons: the giant fiber pair (DNp01) and the looming detectors LPLC2 and LC4 that feed it.
Source: sk_lod1_783_healed_ds2.parquet (5.4 GB) from the supplemental files of Schlegel et al., Nature 2024,
https://zenodo.org/records/10877326 . Put it in data/flywire/. Skeleton coordinates are in nanometres.

Each skeleton is thinned to about TARGET nodes (branch points, tips and every k-th node in between are kept),
then written as line segments in the viewer's coordinates (see viewer/data/brain.json).

Usage: python pipeline/export_viewer.py && python pipeline/export_shapes.py
Output: viewer/data/shapes.json, shapes.bin (per line vertex: uint16 xyz, uint16 neuron slot, uint16 path distance)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "viewer" / "data"
SKEL = ROOT / "data" / "flywire" / "sk_lod1_783_healed_ds2.parquet"
TYPES = ["giant", "LPLC2", "LC4"]
TARGET = 350


def thin(d):
    """Return (xyz of kept nodes, (child, parent) index pairs into them, path distance from the root per kept node)."""
    ids = d.node_id.to_numpy()
    parent = d.parent_id.to_numpy()
    xyz = d[["x", "y", "z"]].to_numpy(np.float64)
    idx = {n: k for k, n in enumerate(ids)}
    par = np.array([idx.get(p, -1) for p in parent])
    n_children = np.bincount(par[par >= 0], minlength=len(ids))
    k = max(1, len(ids) // TARGET)
    children = [[] for _ in ids]
    for i, p in enumerate(par):
        if p >= 0:
            children[p].append(i)
    depth = np.zeros(len(ids), int)
    dist = np.zeros(len(ids))                  # path length from the skeleton root, nm
    stack = list(np.nonzero(par < 0)[0])
    while stack:
        i = stack.pop()
        for c in children[i]:
            depth[c] = depth[i] + 1
            dist[c] = dist[i] + np.linalg.norm(xyz[c] - xyz[i])
            stack.append(c)
    keep = (par < 0) | (n_children != 1) | (depth % k == 0)
    new = -np.ones(len(ids), int)
    new[keep] = np.arange(keep.sum())
    edges = []
    for i in np.nonzero(keep)[0]:
        p = par[i]
        while p >= 0 and not keep[p]:
            p = par[p]
        if p >= 0:
            edges.append((new[i], new[p]))
    return xyz[keep], np.array(edges, int).reshape(-1, 2), dist[keep] / max(dist.max(), 1.0)


def main():
    brain = json.loads((OUT / "brain.json").read_text())
    centre, half = np.array(brain["centreNm"]), brain["halfNm"]
    inp = pd.read_csv(ROOT / "results/mapping/input_neurons.csv")
    rd = pd.read_csv(ROOT / "results/mapping/readout_neurons.csv")
    rows = [rd[rd.group == "giant"].assign(type=0)[["root_id", "model_index", "type"]]]
    for t in (1, 2):
        rows.append(inp[inp.channel == TYPES[t]].drop_duplicates("root_id").assign(type=t)[["root_id", "model_index", "type"]])
    want = pd.concat(rows).reset_index(drop=True)
    print(f"reading {len(want)} skeletons from {SKEL.name} ...", flush=True)
    tab = pq.read_table(SKEL, filters=[("neuron", "in", want.root_id.tolist())]).to_pandas()

    verts, slots, dists, neurons = [], [], [], []
    for r in want.itertuples():
        d = tab[tab.neuron == r.root_id]
        if d.empty:
            continue
        xyz, edges, dist = thin(d)
        unit = (xyz * np.array([1, -1, 1]) - centre) / half          # same frame as the neuron dots (y flipped)
        seg = unit[edges.ravel()]                                    # child, parent, child, parent, ...
        verts.append(seg)
        slots.append(np.full(len(seg), len(neurons), np.uint16))
        dists.append(dist[edges.ravel()])
        neurons.append({"i": int(r.model_index), "type": int(r.type), "nodes": int(len(xyz))})
    v = np.concatenate(verts)
    p16 = np.round((np.clip(v, -1, 1) + 1) / 2 * 65535).astype("<u2")
    d16 = np.round(np.concatenate(dists) * 65535).astype("<u2")       # 0 at the skeleton root, 1 at the farthest tip
    (OUT / "shapes.bin").write_bytes(p16.tobytes() + np.concatenate(slots).astype("<u2").tobytes() + d16.tobytes())
    n_giant = int(sum(len(v_) for v_, n_ in zip(verts, neurons) if n_["type"] == 0))
    meta = {"types": TYPES, "nVerts": int(len(v)), "nGiantVerts": n_giant, "neurons": neurons,
            "source": "Skeletons from Schlegel et al. 2024 supplemental files, zenodo.org/records/10877326 (thinned)",
            "layout": "uint16 xyz * nVerts (0..65535 -> -1..1, line list), uint16 neuron slot * nVerts, uint16 path distance from the skeleton root * nVerts (0..65535 -> 0..1)"}
    (OUT / "shapes.json").write_text(json.dumps(meta, separators=(",", ":")))
    per = pd.Series([n["type"] for n in neurons]).map(dict(enumerate(TYPES))).value_counts().to_dict()
    size = ((OUT / "shapes.bin").stat().st_size + (OUT / "shapes.json").stat().st_size) / 1e6
    print(f"{len(neurons)} of {len(want)} neurons found {per}, {len(v) // 2:,} segments, {size:.1f} MB")
    print("range of exported coordinates:", v.min(0).round(2), v.max(0).round(2))


if __name__ == "__main__":
    main()
