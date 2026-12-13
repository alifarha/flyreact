"""Phase 3: resolve pipeline/mapping.json into concrete model neurons.

For every input channel and side it finds the FlyWire v783 neurons of the listed cell types and their
index in the Shiu et al. model (Completeness_783.csv order). Same for the readout groups.

Usage:   python pipeline/build_mapping.py
Output:  results/mapping/input_neurons.csv     channel, side, feature, root_id, model_index, cell_type
         results/mapping/readout_neurons.csv   group, root_id, model_index
         results/mapping/summary.json          counts per channel / group
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "brain_model" / "Drosophila_brain_model"


def load():
    cfg = json.loads((ROOT / "pipeline" / "mapping.json").read_text())
    ann = pd.read_csv(ROOT / cfg["annotations"], sep="\t", low_memory=False,
                      usecols=["root_id", "super_class", "cell_class", "cell_type", "side",
                               "pos_x", "pos_y", "pos_z", "soma_x", "soma_y", "soma_z"])
    comp = pd.read_csv(REPO / "Completeness_783.csv", index_col=0)
    idx = pd.Series(range(len(comp)), index=comp.index)
    ann = ann[ann.root_id.isin(idx.index)].copy()
    ann["model_index"] = ann.root_id.map(idx).astype(int)
    return cfg, ann


def main():
    cfg, ann = load()
    out = ROOT / "results" / "mapping"
    out.mkdir(parents=True, exist_ok=True)
    rows, summary = [], {"inputs": {}, "readout": {}}
    for ch in cfg["channels"]:
        for s, side in cfg["sides"].items():
            sel = ann[ann.cell_type.isin(ch["cellTypes"]) & (ann.side == side)]
            if sel.empty:
                raise SystemExit(f"No neurons for {ch['name']} {side}: check cellTypes {ch['cellTypes']}")
            for r in sel.itertuples():
                rows.append({"channel": ch["name"], "side": s, "feature": ch["feature"] + s,
                             "root_id": r.root_id, "model_index": r.model_index, "cell_type": r.cell_type})
            summary["inputs"][f"{ch['name']}{s}"] = len(sel)
    inp = pd.DataFrame(rows)
    inp.to_csv(out / "input_neurons.csv", index=False)

    rrows = []
    for g, rule in cfg["readout"].items():
        if g.startswith("_"):
            continue
        m = pd.Series(True, index=ann.index)
        for col, vals in rule.items():
            m &= ann[col].isin(vals) if isinstance(vals, list) else (ann[col] == vals)
        sel = ann[m]
        rrows += [{"group": g, "root_id": r.root_id, "model_index": r.model_index} for r in sel.itertuples()]
        summary["readout"][g] = len(sel)
    pd.DataFrame(rrows).to_csv(out / "readout_neurons.csv", index=False)
    summary["totalDriven"] = int(inp.model_index.nunique())
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
