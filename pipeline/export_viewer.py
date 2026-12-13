"""Export data for the 3D viewer in viewer/ (static page, no server-side code).

Reads what the earlier steps already produced; it does NOT run any simulation:
  results/sim/<clip>/seed0.npz        spikes of every model neuron, per 100 ms bin
  results/export/<clip>.json          region rates, escape events, provisional score, input features
  data/flywire/...annotations.tsv     neuron positions (FlyWire annotations, Schlegel et al. 2024)

Writes:
  viewer/data/brain.json + brain.bin  all 138,639 model neurons: 3D position, display group, "driven" flag
  viewer/data/index.json              list of clips
  viewer/data/clips/<clip>.json/.bin  per clip: summary + spike counts (seed 0) for the neurons that fired

Positions: the FlyWire annotation point of each neuron (`pos_x/y/z`, a point on the neuron, voxel units of
4 x 4 x 40 nm), converted to nm and scaled uniformly into [-1, 1]. Viewer axes: x = fly's left -> right,
y = up (dorsal), z = towards the back of the head (posterior).

Usage: python pipeline/export_viewer.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import cv2
except ImportError:          # only needed for the "what the eye receives" panel
    cv2 = None

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "viewer" / "data"
GROUPS = ["opticL", "opticR", "mushroom", "central", "lateral", "giant", "descending", "other"]
HIDDEN = 8  # model neurons without a FlyWire annotation row (14 of 138,639): not drawn

# Curated clips: (clip id, title, category, one-line description).
# Any other clip found in results/export/ is listed first, under "Your clips", with the title it was exported with.
# The replit_* sample clips are near-duplicates of the html_* ones and are left out.
SKIP_PREFIX = ("replit_", "fv_", "fvh_")     # near-duplicate samples; flyvis experiment runs
CLIPS = [
    ("wardogs_fps", "Wardogs", "Games", "First-person shooter gameplay"),
    ("eldenring_malenia", "Elden Ring", "Games", "Malenia boss fight"),
    ("cyberpunk2077_drive", "Cyberpunk 2077", "Games", "Night drive"),
    ("html_invaders", "Space shooter", "Synthetic samples", "Procedurally drawn clip"),
    ("html_racer", "Racing", "Synthetic samples", "Procedurally drawn clip"),
    ("html_pong", "Arcade paddle", "Synthetic samples", "Procedurally drawn clip"),
    ("html_puzzle", "Block puzzle", "Synthetic samples", "Procedurally drawn clip"),
    ("test_loom_dark", "Looming dark disc", "Controls and tests", "Five approaching dark discs"),
    ("test_loom_bright", "Looming bright disc", "Controls and tests", "Five approaching bright discs"),
    ("test_recede_dark", "Receding dark disc", "Controls and tests", "The dark loom played backwards"),
    ("test_bar_right", "Bar moving sideways", "Controls and tests", "Motion without approach"),
    ("test_bar_up", "Bar moving up", "Controls and tests", "Vertical motion"),
    ("control_drift", "Slow natural texture", "Controls and tests", "Slow drift, like calm nature footage"),
    ("control_noise", "Random noise", "Controls and tests", "Ceiling: flicker drives everything"),
    ("control_gray", "Blank gray screen", "Controls and tests", "Floor: the model stays silent"),
]


def export_brain():
    ann = pd.read_csv(ROOT / "data/flywire/Supplemental_file1_neuron_annotations.tsv", sep="\t", low_memory=False,
                      usecols=["root_id", "pos_x", "pos_y", "pos_z"])
    comp = pd.read_csv(ROOT / "brain_model/Drosophila_brain_model/Completeness_783.csv", index_col=0)
    n = len(comp)
    idx = pd.Series(np.arange(n), index=comp.index)
    ann = ann[ann.root_id.isin(idx.index)]
    mi = ann.root_id.map(idx).to_numpy()

    nm = np.full((n, 3), np.nan)
    nm[mi, 0] = ann.pos_x.to_numpy() * 4.0
    nm[mi, 1] = -ann.pos_y.to_numpy() * 4.0      # image y points down; flip so dorsal is up
    nm[mi, 2] = ann.pos_z.to_numpy() * 40.0
    known = ~np.isnan(nm[:, 0])
    lo, hi = nm[known].min(0), nm[known].max(0)
    centre, half = (lo + hi) / 2, (hi - lo).max() / 2
    unit = (nm - centre) / half                   # uniform scale, longest axis spans [-1, 1]
    unit[~known] = 0.0
    pos = np.round((unit + 1) / 2 * 65535).astype("<u2")

    group = np.full(n, GROUPS.index("other"), dtype=np.uint8)
    rd = pd.read_csv(ROOT / "results/mapping/readout_neurons.csv")
    group[rd.model_index.to_numpy()] = rd.group.map(GROUPS.index).to_numpy()
    gf = rd[rd.group == "giant"].model_index.to_numpy()      # DNp01 is also listed as descending: show it as giant
    group[gf] = GROUPS.index("giant")
    group[~known] = HIDDEN
    driven = np.zeros(n, dtype=np.uint8)
    inp = pd.read_csv(ROOT / "results/mapping/input_neurons.csv")
    driven[inp.model_index.to_numpy()] = 1

    (OUT / "brain.bin").write_bytes(pos.tobytes() + group.tobytes() + driven.tobytes())
    meta = {"n": n, "groups": GROUPS, "hiddenGroup": HIDDEN,
            "groupCounts": {g: int((group == i).sum()) for i, g in enumerate(GROUPS)},
            "nDriven": int(driven.sum()), "nHidden": int((~known).sum()),
            "layout": "uint16 xyz * n (0..65535 -> -1..1), uint8 group * n, uint8 driven * n",
            "extentNm": [float(v) for v in (hi - lo)],
            "centreNm": [float(v) for v in centre], "halfNm": float(half),   # unit = (nm - centre) / half, y already flipped
            "axes": "x: fly's left to right, y: up (dorsal), z: towards posterior",
            "positions": "FlyWire annotation point per neuron (a point on the neuron, not always the cell body)"}
    (OUT / "brain.json").write_text(json.dumps(meta, indent=1))
    print(f"brain: {n} neurons, {meta['nDriven']} driven, {meta['nHidden']} without position")
    return n


EYE_FPS = 20
NO_EYE = {"Games"}   # the 40x30 eye image is still derived from the footage, so it is not exported for games


def export_eye(clip, n_bins, bin_ms):
    """40x30 grayscale image the feature extraction starts from, at 20 frames per second (uint8)."""
    video = next(iter(sorted((ROOT / "clips").rglob(f"{clip}.mp4"))), None)
    if cv2 is None or video is None:
        return None
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    want = [int(round(k / EYE_FPS * fps)) for k in range(int(n_bins * bin_ms / 1000 * EYE_FPS))]
    frames, i = [], 0
    while len(frames) < len(want):
        ok, f = cap.read()
        if not ok:
            break
        while len(frames) < len(want) and want[len(frames)] == i:
            g = cv2.cvtColor(cv2.resize(f, (40, 30), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
            frames.append(g)
        i += 1
    if not frames:
        return None
    (OUT / "clips" / f"{clip}.eye.bin").write_bytes(np.stack(frames).astype(np.uint8).tobytes())
    return {"w": 40, "h": 30, "fps": EYE_FPS, "n": len(frames)}


def variants_of(clip):
    """Silencing runs of this clip: results/sim/<clip>__no-LPLC2-LC4/ etc."""
    out = []
    for d in sorted((ROOT / "results/sim").glob(f"{clip}__no-*")):
        if (d / "seed0.npz").exists() and (ROOT / "results/export" / f"{d.name}.json").exists():
            out.append(d.name)
    return sorted(out, key=lambda v: (v.count("-"), v))      # single groups first, combinations last


def export_clip(clip, title, category, blurb, variant_of=None):
    doc = json.loads((ROOT / "results/export" / f"{clip}.json").read_text())
    z = np.load(ROOT / "results/sim" / clip / "seed0.npz")
    n_bins = int(doc["nBins"])
    b, nrn, cnt = z["bin"].astype(np.int64), z["neuron"].astype(np.int64), z["count"]
    keep = b < n_bins
    b, nrn, cnt = b[keep], nrn[keep], cnt[keep]
    active = np.unique(nrn)                                   # model indices of neurons that fired at all
    dense = np.zeros((n_bins, len(active)), dtype=np.uint8)   # spikes per neuron per bin
    dense[b, np.searchsorted(active, nrn)] = np.minimum(cnt, 255)
    (OUT / "clips" / f"{clip}.bin").write_bytes(active.astype("<u4").tobytes() + dense.tobytes())

    doc.pop("neurons", None)
    doc["gfSpikes"] = sorted(round(float(t), 3) for t in z["gf_spikes"][:, 1])   # giant-fiber spike times, seed 0
    if variant_of:
        channels = clip.split("__no-")[1].split("-")
        inp = pd.read_csv(ROOT / "results/mapping/input_neurons.csv")
        doc["silenced"] = {"channels": channels, "nNeurons": int(inp[inp.channel.isin(channels)].model_index.nunique())}
    else:
        doc["variants"] = []
        for v in variants_of(clip):
            vd = export_clip(v, title, category, blurb, variant_of=clip)
            doc["variants"].append({"id": v, "channels": v.split("__no-")[1].split("-"), "score": vd["score"],
                                    "escapeEvents": vd["escapeEvents"]})
        if category not in NO_EYE:
            eye = export_eye(clip, n_bins, int(doc["binMs"]))
            if eye:
                doc["eye"] = eye
    doc.update({"title": title, "category": category, "blurb": blurb, "nActive": int(len(active)),
                "spikesFromSeed": int(z["seed"]),
                "spikeLayout": "uint32 neuron index * nActive, then uint8 spike count [nBins x nActive]"})
    (OUT / "clips" / f"{clip}.json").write_text(json.dumps(doc, separators=(",", ":")))
    s = doc["score"]
    print(f"{clip:32s} {n_bins:4d} bins  {len(active):6d} active neurons  score {s['score']:3d}")
    return {"id": clip, "title": title, "category": category, "blurb": blurb, "score": s["score"],
            "grade": s["grade"], "durationS": s["duration"], "escapeEvents": len(doc["escapeEvents"])}


def main():
    (OUT / "clips").mkdir(parents=True, exist_ok=True)
    n = export_brain()
    have = lambda c: (ROOT / "results/sim" / c / "seed0.npz").exists() and (ROOT / "results/export" / f"{c}.json").exists()
    curated = {c[0] for c in CLIPS}
    mine = []
    for f in sorted((ROOT / "results/export").glob("*.json")):
        c = f.stem
        if c not in curated and "__" not in c and not c.startswith(SKIP_PREFIX) and have(c):
            mine.append((c, json.loads(f.read_text())["title"], "Your clips", "Simulated on this machine"))
    # clips that ship with the repo but were not simulated here keep their existing entry
    old = {}
    if (OUT / "index.json").exists():
        old = {c["id"]: c for c in json.loads((OUT / "index.json").read_text())["clips"]}
    clips = []
    for c in mine + CLIPS:
        if have(c[0]):
            clips.append(export_clip(*c))
        elif c[0] in old and (OUT / "clips" / f"{c[0]}.bin").exists():
            clips.append(old[c[0]])
    kept = [c for c in old.values() if c.get("recordedLive") or c.get("category") in ("Recorded live", "Videos")]   # added by import_recording.py
    clips = [c for c in kept if c.get("category") == "Videos"] + clips + [c for c in kept if c.get("category") != "Videos"]
    (OUT / "index.json").write_text(json.dumps({"nNeurons": n, "clips": clips}, indent=1))
    size = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file()) / 1e6
    print(f"wrote {len(clips)} clips to {OUT.relative_to(ROOT)} ({size:.1f} MB)")


if __name__ == "__main__":
    main()
