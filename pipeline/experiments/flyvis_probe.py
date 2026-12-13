"""Experiment: run clips through flyvis (Lappalainen et al., Nature 2024) instead of our own motion detectors.

Runs in its own environment (.venv-flyvis, `pip install flyvis opencv-python-headless`, then
`FLYVIS_ROOT_DIR=data_flyvis flyvis download-pretrained --skip_large_files`).

For each clip and each eye it saves the response of every T4a-d, T5a-d, L1 and L2 model cell (721 columns per
type), rectified against the cell's steady response to the first frame, as the mean per 100 ms bin.
Right eye = the frame as is; left eye = the frame mirrored left-right (flyvis models one eye).

Usage: FLYVIS_ROOT_DIR=data_flyvis .venv-flyvis/bin/python pipeline/experiments/flyvis_probe.py clips/tests/test_loom_dark.mp4 ...
Output: results/flyvis/<clip>.npz
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from flyvis import NetworkView
from flyvis.datasets.rendering import BoxEye

ROOT = Path(__file__).resolve().parents[2]
TYPES = ["T4a", "T4b", "T4c", "T4d", "T5a", "T5b", "T5c", "T5d", "L1", "L2"]
BIN_MS = 100


def frames(path):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    out = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255)
    return np.stack(out), fps


def main():
    net = NetworkView("flow/0000/000").init_network()      # best-performing model of the pretrained ensemble
    eye = BoxEye(extent=15, kernel_size=13)
    types = np.array([t.decode() for t in net.connectome.nodes["type"][:]])
    index = {t: np.nonzero(types == t)[0] for t in TYPES}
    out_dir = ROOT / "results" / "flyvis"
    out_dir.mkdir(parents=True, exist_ok=True)
    for path in map(Path, sys.argv[1:]):
        mov, fps = frames(path)
        dt = 1 / fps
        per_bin = int(round(BIN_MS / 1000 * fps))
        n_bins = len(mov) // per_bin
        save = {"binMs": BIN_MS, "fps": fps, "u": net.connectome.nodes["u"][:][index["T4a"]],
                "v": net.connectome.nodes["v"][:][index["T4a"]]}
        t0 = time.time()
        for side, m in (("R", mov), ("L", mov[:, :, ::-1].copy())):
            with torch.no_grad():
                x = eye(torch.from_numpy(m)[None])                       # (1, frames, 1, 721)
                x = x.to(torch.float32)
                state = net.fade_in_state(1.0, dt, x[0, :1])               # settle on the first frame
                rest = net.simulate(x[:, :1].repeat(1, 2, 1, 1), dt, initial_state=state)[0, -1]
                y = net.simulate(x, dt, initial_state=state)[0]           # (frames, cells), voltage-like, a.u.
            for t in TYPES:
                r = torch.relu(y[:, index[t]] - rest[index[t]]).numpy()
                save[t + side] = r[: n_bins * per_bin].reshape(n_bins, per_bin, -1).mean(1).astype(np.float32)
        np.savez_compressed(out_dir / f"{path.stem}.npz", **save)
        row = "  ".join(f"{t}:{np.mean([save[t + 'L'].mean(), save[t + 'R'].mean()]):.3f}" for t in TYPES)
        print(f"{path.stem:18s} {len(mov)} frames @ {fps:.0f} fps, {time.time() - t0:.1f} s | mean rectified response  {row}", flush=True)


if __name__ == "__main__":
    main()
