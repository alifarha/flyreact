"""Experiment: drive every T4/T5 neuron by the motion at ITS OWN place in the visual field, and give the looming
detectors (LPLC2, LC4) no direct input at all. If the giant fiber then still tells an approaching object from
other motion, that selectivity comes from the connectome wiring, not from our looming detector.

Inputs: results/retinotopy/t4t5_positions.csv (from retinotopy.py) and a video clip.
  elevation  = position along the lobula plate's long (dorso-ventral) axis; dorsal = top of the screen
  azimuth    = position along its short (medio-lateral) axis. Which end looks forward is not known to us, so
               both orientations are written: "m" = medial end looks forward, "l" = lateral end looks forward.
As in the main pipeline, the left eye sees the left half of the screen and "forward" is the screen centre.
Per neuron: motion of its preferred direction (a front-to-back, b back-to-front, c up, d down; T4 = brightening
edges, T5 = darkening edges) from the same Reichardt detectors as extract_features.py, 3x3 cells around its
position; rate = 100 Hz * x / (x + x50). x50 is set so the average T4/T5 input rate over the reference clips
is the median response among neurons that see motion in the reference clips. L1/L2 are driven as before.

Usage: python pipeline/experiments/retino_rates.py [--gain 10] clips/tests/test_loom_dark.mp4 ...
Output: results/retinotopy/rates/rt{m,l}_<clip>.npz for simulate_clip.py --rates_npz
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "pipeline"))
import extract_features as ef  # noqa: E402

OUT = ROOT / "results" / "retinotopy"
REF = ["test_loom_dark", "test_bar_right"]          # clips used to set the half-maximum point x50
H, W, HALF = 30, 40, 20


def motion_maps(path):
    """Per 100 ms bin and grid cell: preferred-direction motion for the 8 subtypes, plus L1/L2 novelty features."""
    p = ef.Params()
    gen = ef.iter_frames(Path(path), p)
    next(gen)
    fx = ef.FeatureExtractor(p)
    acc, nov, cnt = {}, {}, {}
    for t, frame in gen:
        cur = ef.to_grid(frame, p)
        out = fx.step(cur)
        if out is None:
            continue
        b = int(t / 0.1)
        m = np.zeros((8, H, W), np.float32)
        for k, ch in enumerate(("on", "off")):                 # fx.lp / sig were just updated by step()
            hp = cur - fx.hp_slow
            sig = np.maximum(hp, 0) if ch == "on" else np.maximum(-hp, 0)
            d = fx.lp[ch]
            rx = np.zeros((H, W), np.float32); ry = np.zeros((H, W), np.float32)
            rx[:, :-1] = (d[:, :-1] * sig[:, 1:] - sig[:, :-1] * d[:, 1:]) * 1000
            ry[:-1, :] = (d[:-1, :] * sig[1:, :] - sig[:-1, :] * d[1:, :]) * 1000
            outward = rx.copy(); outward[:, :HALF] *= -1       # front-to-back = away from the screen centre
            m[k * 4 + 0] = np.maximum(outward, 0); m[k * 4 + 1] = np.maximum(-outward, 0)
            m[k * 4 + 2] = np.maximum(-ry, 0); m[k * 4 + 3] = np.maximum(ry, 0)
        acc[b] = acc.get(b, 0) + m; cnt[b] = cnt.get(b, 0) + 1
        nv = np.array([out[0][f"nov{o}{s}"] for o in ("On", "Off") for s in "LR"])
        nov[b] = nov.get(b, 0) + nv
    n = max(acc) + 1
    maps = np.stack([cv2.blur(acc[b][k] / cnt[b], (3, 3)) if b in acc else np.zeros((H, W), np.float32)
                     for b in range(n) for k in range(8)]).reshape(n, 8, H, W)
    novs = np.stack([nov[b] / cnt[b] if b in nov else np.zeros(4) for b in range(n)])
    return maps, novs


def main():
    pos = pd.read_csv(OUT / "t4t5_positions.csv")
    inp = pd.read_csv(ROOT / "results/mapping/input_neurons.csv")
    cfg = {c["name"]: c for c in json.loads((ROOT / "pipeline/mapping.json").read_text())["channels"]}
    sub = {f"T{f}{d}": (0 if f == "4" else 4) + "abcd".index(d) for f in "45" for d in "abcd"}
    pos["k"] = pos.channel.map(sub)
    rows, cols_m, cols_l = np.zeros(len(pos), int), np.zeros(len(pos), int), np.zeros(len(pos), int)
    for side, d in pos.groupby("side"):
        i = d.index.to_numpy()
        ax1 = np.array(json.loads(d.ax1.iloc[0])); ax2 = np.array(json.loads(d.ax2.iloc[0]))
        up = d.s1.to_numpy() * (-1 if ax1[1] > 0 else 1)             # FlyWire y points down (ventral)
        medial = d.s2.to_numpy() * np.sign(ax2[0]) * (1 if side == "L" else -1)   # fly's left has small x
        norm = lambda a: np.clip((a - np.percentile(a, 1)) / (np.percentile(a, 99) - np.percentile(a, 1)), 0, 1)
        e, f = norm(up), norm(medial)                                 # 1 = dorsal, 1 = medial
        rows[i] = np.round((1 - e) * (H - 1)).astype(int)
        for arr, front in ((cols_m, f), (cols_l, 1 - f)):
            arr[i] = np.round(front * (HALF - 1)).astype(int) if side == "L" else HALF + np.round((1 - front) * (HALF - 1)).astype(int)

    gain = 1.0                                       # --gain 10 divides x50 by 10: the same motion drives neurons harder
    args = sys.argv[1:]
    if "--gain" in args:
        gain = float(args[args.index("--gain") + 1]); del args[args.index("--gain"):args.index("--gain") + 2]
    gtag = "" if gain == 1 else f"g{gain:g}"
    clips = [Path(c) for c in args]
    data = {c.stem: motion_maps(c) for c in clips}
    ref = {c: data[c] if c in data else motion_maps(next((ROOT / "clips").rglob(f"{c}.mp4"))) for c in REF}
    sample = lambda maps, cols: maps[:, pos.k.to_numpy(), rows, cols]            # [bins, neurons]
    # x50 = the median response of the neurons that see motion at all in the reference clips (x > 1 % of the peak):
    # a neuron sitting on a typical moving edge then fires at half its maximum rate.
    x_ref = np.concatenate([sample(ref[c][0], cols_m).ravel() for c in REF])
    seen = x_ref[x_ref > 0.01 * x_ref.max()]
    x50 = float(np.median(seen)) / gain
    print(f"local x50 = {x50:.2f} (median over the {len(seen) / len(x_ref):.1%} of neuron-bins that see motion; peak {x_ref.max():.1f})")

    l12 = inp[inp.channel.isin(["L1", "L2"])]
    (OUT / "rates").mkdir(exist_ok=True)
    for clip, (maps, novs) in data.items():
        for tag, cols in (("m", cols_m), ("l", cols_l)):
            x = sample(maps, cols)
            r = [100 * x / (x + x50)]
            t = [pos.model_index.to_numpy()]
            for j, (ch, side) in enumerate((c, s) for c in ("L1", "L2") for s in "LR"):
                idx = l12[(l12.channel == ch) & (l12.side == side)].model_index.to_numpy()
                v = novs[:, j]
                r.append(np.repeat((cfg[ch]["maxHz"] * v / (v + cfg[ch]["x50"]))[:, None], len(idx), 1)); t.append(idx)
            t, r = np.concatenate(t), np.concatenate(r, 1).astype(np.float32)
            o = np.argsort(t)
            np.savez_compressed(OUT / "rates" / f"rt{tag}{gtag}_{clip}.npz", clip=f"rt{tag}{gtag}_{clip}", binMs=100.0, targets=t[o], rates=r[:, o])
        print(f"{clip}: {maps.shape[0]} bins, mean T4/T5 input {np.mean(100 * sample(maps, cols_m) / (sample(maps, cols_m) + x50)):.1f} Hz, "
              f"max {np.max(100 * x / (x + x50)):.0f} Hz")


if __name__ == "__main__":
    main()
