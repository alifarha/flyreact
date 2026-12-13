"""Phase 5: turn simulation output into one results JSON per clip for the viewer (Replit app).

Format: docs/RESULTS_FORMAT.md (flyreact-results/1.1).
- Region activity = mean firing rate per neuron in each readout group, mean over seeds, per 100 ms bin.
  `level` (0-1, for display) = rate / rate of the same group under the random-noise control, clipped.
  Floor = gray control (complete silence in this model).
- Escape events = onsets of giant-fiber (DNp01) bursts >= 20 Hz (>= 0.5 s quiet before), kept when >= 2 seeds
  agree within 0.2 s. Single stray spikes are not counted.
- Neurons: a FIXED sample of ~6,000 real FlyWire neurons (same for every clip), with their real 2D positions
  (FlyWire anchor coordinates, posterior view: fly's left on the left, dorsal up) and, for seed 0, the 100 ms
  bins in which each fired and how many spikes.
- Score: PROVISIONAL, to be recalibrated on real gameplay (Phase 6). Novelty is not available because the
  mushroom body never responds in this model; the other three parts are rescaled to 100.

Usage: python pipeline/export_results.py [clip ...]     (default: every clip in results/sim/)
       --title "Name shown in the viewer" works when exporting a single clip.
"""
import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
GROUPS = ["opticL", "opticR", "mushroom", "central", "lateral", "giant", "descending"]
SAMPLE = {"opticL": 1500, "opticR": 1500, "mushroom": 600, "central": 400, "lateral": 200,
          "giant": 2, "descending": 600, "other": 1200}


def grade(s):
    # Names describe how strongly the simulated visual system reacts, not whether the fly "likes" what it sees:
    # a high score includes the escape circuit firing.
    return "Full alarm" if s >= 85 else "Alarmed" if s >= 70 else "Alert" if s >= 55 else "Stirred" if s >= 40 else "Unbothered"


def onsets(times, gap=0.5):
    ev, last = [], -1e9
    for t in np.sort(times):
        if t - last >= gap:
            ev.append(float(t))
        last = t
    return ev


def neuron_sample():
    ann = pd.read_csv(ROOT / "data/flywire/Supplemental_file1_neuron_annotations.tsv", sep="\t", low_memory=False,
                      usecols=["root_id", "pos_x", "pos_y"])
    comp = pd.read_csv(ROOT / "brain_model/Drosophila_brain_model/Completeness_783.csv", index_col=0)
    idx = pd.Series(range(len(comp)), index=comp.index)
    ann = ann[ann.root_id.isin(idx.index)].copy()
    ann["model_index"] = ann.root_id.map(idx).astype(int)
    rd = pd.read_csv(ROOT / "results/mapping/readout_neurons.csv")
    grp = dict(zip(rd.model_index, rd.group))
    ann["region"] = ann.model_index.map(grp).fillna("other")
    rng = np.random.default_rng(20241004)
    parts = []
    for g, n in SAMPLE.items():
        d = ann[ann.region == g]
        parts.append(d.iloc[rng.choice(len(d), min(n, len(d)), replace=False)])
    s = pd.concat(parts)
    x0, x1 = ann.pos_x.min(), ann.pos_x.max()
    y0 = ann.pos_y.min()
    span = x1 - x0
    s["x"] = ((s.pos_x - x0) / span).round(4)
    s["y"] = ((s.pos_y - y0) / span).round(4)
    h = float(((ann.pos_y.max() - y0) / span).round(4))
    return s, h


def load_seeds(d):
    out = []
    for f in sorted(d.glob("seed*.npz")):
        z = np.load(f)
        out.append(z)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clips", nargs="*")
    ap.add_argument("--title", default=None)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "export")
    a = ap.parse_args()
    sim = ROOT / "results" / "sim"
    clips = a.clips or sorted(p.name for p in sim.iterdir() if p.is_dir() and list(p.glob("seed*.npz"))
                            and (ROOT / "results/features" / f"{p.name.split('__')[0]}.features.json").exists())
    noise = load_seeds(sim / "control_noise")
    if not noise:
        raise SystemExit("Run the noise control first: python pipeline/simulate_clip.py results/features/control_noise.features.json --seeds 0 1 2")
    nz = noise[0]
    ref = {g: float(np.mean([dict(zip(z["group_names"], z["group_rates"].mean(1)))[g] for z in noise])) for g in GROUPS}
    sample, h = neuron_sample()
    rd = pd.read_csv(ROOT / "results/mapping/readout_neurons.csv")
    n_per_group = rd.group.value_counts().to_dict()
    a.out.mkdir(parents=True, exist_ok=True)

    for clip in clips:
        seeds = load_seeds(sim / clip)
        feats = json.loads((ROOT / "results/features" / f"{clip.split('__')[0]}.features.json").read_text())   # "__no-X" = silencing variant
        bin_ms = int(seeds[0]["binMs"])
        n_bins = seeds[0]["group_rates"].shape[1]
        rates = {g: np.stack([dict(zip(z["group_names"], z["group_rates"]))[g] for z in seeds]) for g in GROUPS}
        regions = {}
        for g in GROUPS:
            m, sd = rates[g].mean(0), rates[g].std(0)
            lvl = np.clip(m / ref[g], 0, 1) if ref[g] > 0 else np.zeros_like(m)
            regions[g] = {"level": [round(float(v), 4) for v in lvl], "rateHz": [round(float(v), 3) for v in m],
                          "sdHz": [round(float(v), 3) for v in sd], "nNeurons": int(n_per_group.get(g, 0)),
                          "noiseRefHz": round(ref[g], 3)}
        # escape events agreed by >= 2 seeds
        GF_ON = 20.0   # Hz; a bin counts as "giant fiber active" above this (single stray spikes = 5 Hz)
        # escape burst onsets: bins where the giant fiber fires at >= GF_ON (stray single spikes don't count)
        per_seed = [onsets(np.nonzero(rates["giant"][k] >= GF_ON)[0] * bin_ms / 1000) for k in range(len(seeds))]
        cand = sorted(t for ev in per_seed for t in ev)
        events = []
        for t in cand:
            if events and abs(t - events[-1]["t"]) < 0.2:
                continue
            agree = sum(any(abs(t - u) < 0.2 for u in ev) for ev in per_seed)
            if agree >= min(2, len(seeds)):
                events.append({"t": round(t, 2), "seedsAgreeing": agree})
        gf_active = float(np.mean([(rates["giant"][k] >= GF_ON).mean() for k in range(len(seeds))]))

        # provisional score (see docstring)
        cv = lambda x: float((1 - np.exp(-3 * x)) / (1 - np.exp(-3)))
        lv = lambda g: float(np.mean(regions[g]["level"]))
        V = cv((lv("opticL") + lv("opticR")) / 2)
        E = cv(0.5 * lv("giant") + 0.5 * gf_active)
        M = cv(lv("descending"))
        parts = {"visualDrive": 30 * V, "escape": 30 * E, "motor": 25 * M}
        total = round(sum(parts.values()) / 85 * 100)
        per_seed_scores = []
        for k in range(len(seeds)):
            l = lambda g: float(np.mean(np.clip(rates[g][k] / ref[g], 0, 1)))
            f = float((rates["giant"][k] >= GF_ON).mean())
            per_seed_scores.append((30 * cv((l("opticL") + l("opticR")) / 2) + 30 * cv(0.5 * l("giant") + 0.5 * f) + 25 * cv(l("descending"))) / 85 * 100)
        drivers = {"motion across the optic lobes": (lv("opticL") + lv("opticR")) / 2, "the giant fiber escape pathway": lv("giant"),
                   "descending motor neurons": lv("descending")}
        tot_bin = sum(np.array(regions[g]["level"]) for g in ["opticL", "opticR", "giant", "descending"])
        peak_i = int(np.argmax(tot_bin))
        score = {"score": total, "grade": grade(total), "provisional": True,
                 "visualDrive": round(parts["visualDrive"], 1), "escape": round(parts["escape"], 1),
                 "motor": round(parts["motor"], 1), "novelty": None,
                 "noveltyNote": "Not available: the mushroom body does not respond to visual input in this model.",
                 "escapeEvents": len(events), "giantFiberActiveFraction": round(gf_active, 3),
                 "duration": round(n_bins * bin_ms / 1000, 2), "peakTime": round(peak_i * bin_ms / 1000, 2),
                 "peakDriver": max(drivers, key=drivers.get), "seedSpread": round(float(np.std(per_seed_scores)), 2)}

        # neurons: fixed sample, seed 0 spikes as (bin, count)
        z0 = seeds[0]
        nb, nn, nc = z0["bin"], z0["neuron"], z0["count"]
        order = np.argsort(nn, kind="stable")
        nb, nn, nc = nb[order], nn[order], nc[order]
        items = []
        for r in sample.itertuples():
            lo, hi = np.searchsorted(nn, r.model_index), np.searchsorted(nn, r.model_index, side="right")
            items.append({"id": str(r.root_id), "region": r.region, "x": float(r.x), "y": float(r.y),
                          "b": nb[lo:hi].astype(int).tolist(), "c": nc[lo:hi].astype(int).tolist()})
        keys = ["motionL", "motionR", "novelty", "expandL", "expandR", "expandOffL", "expandOffR"]
        doc = {
            "format": "flyreact-results/1.1", "clip": clip,
            "title": a.title if (a.title and len(clips) == 1) else clip.replace("_", " "),
            "binMs": bin_ms, "nBins": n_bins, "seeds": len(seeds), "regions": regions,
            "escapeEvents": events, "score": score,
            "neurons": {"positions": "flywire-anchor-2d", "view": "posterior: fly's left on the left, dorsal up",
                        "width": 1.0, "height": h, "spikesFromSeed": int(z0["seed"]), "items": items},
            "inputs": {"features": keys, "values": {k: [round(float(b.get(k, 0)), 5) for b in feats["bins"][:n_bins]] for k in keys}},
            "meta": {"synthetic": False, "simulated": True,
                     "model": "Shiu et al. leaky integrate-and-fire whole-brain model (unchanged)",
                     "connectome": "FlyWire v783", "mapping": "docs/METHOD.md, pipeline/mapping.json",
                     "levelReference": "level = rate / rate under the random-noise control (gray control = 0)",
                     "pipelineVersion": "phase5", "createdAt": str(date.today())},
        }
        p = a.out / f"{clip}.json"
        p.write_text(json.dumps(doc, separators=(",", ":")))
        print(f"{clip:18s} score {total:3d} ({grade(total):14s}) ±{score['seedSpread']:.1f}  V {parts['visualDrive']:4.1f} E {parts['escape']:4.1f} "
              f"M {parts['motor']:4.1f}  escapes {len(events)}  GF active {gf_active:.2f}  {p.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
