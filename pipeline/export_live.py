"""Export what the viewer's live mode needs to run the whole-brain model in the browser.

  viewer/data/live/wiring.bin.gz  the connectome wiring of the Shiu et al. model (FlyWire v783): gzip of
                                  uint32 row starts (n+1), uint32 target index per connection (stored as the
                                  difference to the previous target within a row), int16 signed synapse count
  viewer/data/live/targets.bin    uint32 model index of each video-driven neuron, then uint8 input group
  viewer/data/live/live.json      sizes, model parameters, and the input groups from pipeline/mapping.json

Usage: python pipeline/export_live.py
"""
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "brain_model" / "Drosophila_brain_model"
OUT = ROOT / "viewer" / "data" / "live"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    n = len(pd.read_csv(REPO / "Completeness_783.csv", usecols=[0]))
    df = pd.read_parquet(REPO / "Connectivity_783.parquet",
                         columns=["Presynaptic_Index", "Postsynaptic_Index", "Excitatory x Connectivity"])
    df = df.sort_values(["Presynaptic_Index", "Postsynaptic_Index"], kind="stable")
    counts = np.bincount(df.Presynaptic_Index, minlength=n)
    indptr = np.zeros(n + 1, np.int64)
    np.cumsum(counts, out=indptr[1:])
    post = df.Postsynaptic_Index.to_numpy(np.int64)
    delta = post.copy()
    delta[1:] -= post[:-1]
    first = indptr[:-1][counts > 0]
    delta[first] = post[first]                         # first connection of each row: absolute index
    w = df["Excitatory x Connectivity"].to_numpy()
    assert np.abs(w).max() < 32768 and delta.min() >= 0
    raw = indptr.astype("<u4").tobytes() + delta.astype("<u4").tobytes() + w.astype("<i2").tobytes()
    wiring = OUT / "wiring.bin.gz"
    if not (wiring.exists() and gzip.decompress(wiring.read_bytes()) == raw):     # leave an identical file untouched
        wiring.write_bytes(gzip.compress(raw, 9, mtime=0))

    cfg = json.loads((ROOT / "pipeline" / "mapping.json").read_text())
    chans = {c["name"]: c for c in cfg["channels"]}
    inp = pd.read_csv(ROOT / "results/mapping/input_neurons.csv")
    assert (inp.groupby("model_index").channel.nunique() == 1).all()
    groups, tg, gi = [], [], []
    for (ch, side), d in inp.groupby(["channel", "side"]):
        c = chans[ch]
        groups.append({"channel": ch, "side": side, "feature": c["feature"] + side, "x50": c["x50"],
                       "maxHz": c["maxHz"], "n": int(d.model_index.nunique())})
        idx = np.unique(d.model_index)
        tg.append(idx); gi.append(np.full(len(idx), len(groups) - 1))
    # Other senses, the ones the Shiu et al. model was validated on. Neurons from the FlyWire annotations.
    ann = pd.read_csv(ROOT / "data/flywire/Supplemental_file1_neuron_annotations.tsv", sep="\t", low_memory=False,
                      usecols=["root_id", "super_class", "cell_sub_class", "cell_type", "side"])
    comp = pd.read_csv(REPO / "Completeness_783.csv", index_col=0)
    idx_of = pd.Series(np.arange(n), index=comp.index)
    ann = ann[ann.root_id.isin(idx_of.index)].assign(i=lambda d: d.root_id.map(idx_of).astype(int))
    ct = ann.cell_type.fillna("")
    senses = {"sugar": ann[ann.cell_sub_class == "sugar"].i, "bitter": ann[ann.cell_sub_class == "bitter"].i,
              "touch": ann[ct.str.match(r"JO-[CEF]")].i}
    for name, ids in senses.items():
        ids = np.setdiff1d(np.unique(ids), np.concatenate(tg))
        groups.append({"sense": name, "maxHz": 150, "n": int(len(ids))})
        tg.append(ids); gi.append(np.full(len(ids), len(groups) - 1))
    side_idx = lambda types, side: [int(v) for v in ann[ann.cell_type.isin(types) & (ann.side == side)].i]
    escape_dn = ["DNp02", "DNp04", "DNp11"]            # descending neurons that fire on the side of a looming object
    touch_csv = ROOT / "results/live/touch_top_dn.csv"  # from pipeline/experiments/senses_test.py
    watch = {"mn9": int(idx_of[720575940660219265]),
             "escapeLeft": side_idx(escape_dn, "left"), "escapeRight": side_idx(escape_dn, "right"),
             "touch": [int(v) for v in pd.read_csv(touch_csv).i] if touch_csv.exists() else []}
    tg, gi = np.concatenate(tg), np.concatenate(gi)
    order = np.argsort(tg)
    (OUT / "targets.bin").write_bytes(tg[order].astype("<u4").tobytes() + gi[order].astype(np.uint8).tobytes())
    meta = {"n": n, "nConnections": int(len(post)), "nTargets": int(len(tg)), "groups": groups, "watch": watch,
            "params": {"dtMs": 0.6, "vThMv": 7.0, "tMbrMs": 20.0, "tauMs": 5.0, "tRfcMs": 2.2, "tDlyMs": 1.8, "wSynMv": 0.275},
            "note": "Shiu et al. parameters; dtMs is the live-mode time step (the reference runs use 0.1 ms)",
            "rawBytes": len(raw)}
    (OUT / "live.json").write_text(json.dumps(meta, indent=1))
    print(f"{n} neurons, {len(post):,} connections, {len(tg)} driven neurons in {len(groups)} groups; "
          f"wiring.bin.gz {(OUT / 'wiring.bin.gz').stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
