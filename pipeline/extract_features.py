"""Phase 2: video file -> per-timestep visual features for the fly brain simulation.

This is a port of the feature extraction in app/flyreact.html (`analyze()`). It only measures the video; it does not estimate brain activity. The features are
later turned into input rates for real visual neurons (Phase 3) and fed to the simulation.

Per analysis frame (default 60 per second, like the browser app on a 60 Hz display):
  1. Fit the frame to 4:3 by center-cropping ("cover", as the app does), shrink to 320x240,
     then to the 40x30 "compound eye" grid. Grayscale luma 0.299/0.587/0.114, scaled 0-1.
  2. Motion left/right  = mean |frame - previous frame| over each half of the grid.
  3. Novelty            = mean |frame - background|, background updates bg = 0.97*bg + 0.03*cur.
  4. Looming            = share of pixels darker than 0.22, smoothed darkS = 0.7*darkS + 0.3*dark;
                          loom = max(0, newDarkS - oldDarkS - 0.002); loomAcc = 0.85*loomAcc + loom.
Frames are then averaged into time bins (default 100 ms).

Extended features (added in Phase 3, computed per eye: L = left half of the screen, R = right half;
the fly is assumed to face the screen centre). They feed specific visual neuron types (docs/METHOD.md):
  5. Direction-selective motion from Hassenstein-Reichardt elementary motion detectors (the classic
     model of fly motion vision) between neighbouring cells of the 40x30 grid (~600 "ommatidia" per eye),
     computed separately for brightening (ON, like T4) and darkening (OFF, like T5) signals:
     t4prog/t5prog = front-to-back (away from the screen centre), *regr = back-to-front, *up, *down.
  6. expand = looming detector modelled on LPLC2 (Klapoetke et al. 2017): at every grid position, net
     motion is measured in four arms (rightward to the right, leftward to the left, up above, down below);
     the response is the geometric mean of the four, so it needs edges moving apart in all directions at
     once. Translation (one direction) and flicker (no net direction) give ~0; an approaching object, dark
     OR bright, gives a strong response. Value = mean response over the eye.
     expandOff = the same using darkening (OFF) edges only: dark approaching objects (LC4-like).
  7. onFrac = share of the frame-to-frame change that is brightening (ON) vs darkening (OFF).
  8. novOn / novOff = brightening / darkening relative to the slow background.
  9. loomAccL/R = the app's dark-looming signal (4.) computed separately for each half.

Note: the per-frame constants (0.97, 0.7, 0.85) make some features depend on the analysis rate,
which is why it is fixed (--fps) instead of following each video's own frame rate.

Usage:
  python pipeline/extract_features.py clips/mygame.mp4
  python pipeline/extract_features.py clips/*.mp4 --bin_ms 100 --max_s 20 --save_maps
Outputs (default results/features/):
  <name>.features.csv   one row per bin
  <name>.features.json  same data + metadata and parameters
  <name>.maps.npz       (with --save_maps) per-bin 30x40 motion maps for retinotopic mapping later
"""
import argparse
import json
import math
from dataclasses import dataclass, asdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class Params:
    grid_w: int = 40
    grid_h: int = 30
    stage_w: int = 320          # intermediate canvas size in the app
    stage_h: int = 240
    fps: float = 60.0           # analysis frames per second
    bin_ms: float = 100.0
    max_s: float = 60.0         # app analyses at most the first 60 s
    bg_keep: float = 0.97       # novelty background: bg = keep*bg + (1-keep)*cur
    dark_thresh: float = 0.22   # luma below this counts as "dark"
    dark_keep: float = 0.7      # darkS = keep*darkS + (1-keep)*dark
    loom_margin: float = 0.002  # growth of darkS must exceed this to count as looming
    loom_keep: float = 0.85     # loomAcc = keep*loomAcc + loom
    emd_hp_tau: float = 0.25    # s, high-pass filter on each cell's luminance (removes static scene)
    emd_lp_tau: float = 0.05    # s, delay low-pass of the Hassenstein-Reichardt correlator
    loom_arm: int = 5           # cells, length of each LPLC2-like arm
    loom_arm_width: int = 5     # cells, width of each arm
    resize: str = "area"        # "area": average all pixels per cell (default, like an ommatidium pooling light)
                                # "browser": bilinear like the app's canvas drawImage (aliases thin/small objects)


def to_grid(frame_bgr: np.ndarray, p: Params) -> np.ndarray:
    """Center-crop to the stage aspect ratio, shrink to stage size, then to the grid. Returns luma 0-1."""
    h, w = frame_bgr.shape[:2]
    target = p.stage_w / p.stage_h
    if w / h > target:                       # too wide: crop sides
        nw = int(round(h * target))
        x0 = (w - nw) // 2
        frame_bgr = frame_bgr[:, x0:x0 + nw]
    elif w / h < target:                     # too tall: crop top/bottom
        nh = int(round(w / target))
        y0 = (h - nh) // 2
        frame_bgr = frame_bgr[y0:y0 + nh, :]
    stage = cv2.resize(frame_bgr, (p.stage_w, p.stage_h), interpolation=cv2.INTER_AREA)
    interp = cv2.INTER_AREA if p.resize == "area" else cv2.INTER_LINEAR
    small = cv2.resize(stage, (p.grid_w, p.grid_h), interpolation=interp).astype(np.float32)
    b, g, r = small[..., 0], small[..., 1], small[..., 2]
    return (0.299 * r + 0.587 * g + 0.114 * b) / 255.0


def lplc2_like(fx, fy, arm, width):
    """Looming map: geometric mean of net outward motion in four arms around each grid position."""
    pad = arm + width
    Fx = np.pad(fx, pad); Fy = np.pad(fy, pad)
    bx = cv2.blur(Fx, (arm, width), borderType=cv2.BORDER_CONSTANT)   # box mean, horizontal arms
    by = cv2.blur(Fy, (width, arm), borderType=cv2.BORDER_CONSTANT)   # box mean, vertical arms
    o = arm // 2 + 1                                                     # offset of arm centre from the position
    H, W = fx.shape
    sl = lambda a, dy, dx: a[pad + dy:pad + dy + H, pad + dx:pad + dx + W]
    right = np.maximum(sl(bx, 0, o), 0)          # rightward motion to the right
    left = np.maximum(-sl(bx, 0, -o), 0)         # leftward motion to the left
    down = np.maximum(sl(by, o, 0), 0)           # downward motion below
    up = np.maximum(-sl(by, -o, 0), 0)           # upward motion above
    return np.sqrt(np.sqrt(right * left) * np.sqrt(up * down))


class FeatureExtractor:
    """Same state machine as analyze() in app/flyreact.html."""

    def __init__(self, p: Params):
        self.p = p
        self.prev = None
        self.bg = None
        self.dark_s = 0.0
        self.loom_acc = 0.0
        self.hp_slow = None                  # EMD state
        self.lp = {"on": None, "off": None}
        self.dark_side = [0.0, 0.0]          # per-half versions of dark_s / loom_acc
        self.loom_side = [0.0, 0.0]

    def _loom_update(self, dark_now, dark_s, loom_acc):
        p = self.p
        nd = dark_s * p.dark_keep + dark_now * (1 - p.dark_keep)
        loom = max(0.0, nd - dark_s - p.loom_margin)
        return nd, loom, loom_acc * p.loom_keep + loom

    def _emd(self, cur):
        """Hassenstein-Reichardt correlators on the grid, ON and OFF channels separately.
        Returns {channel: (Rx, Ry)} with Rx > 0 = rightward, Ry > 0 = downward (image coordinates)."""
        p = self.p
        dt = 1.0 / p.fps
        if self.hp_slow is None:
            self.hp_slow = cur.copy()
        self.hp_slow += (dt / p.emd_hp_tau) * (cur - self.hp_slow)
        hp = cur - self.hp_slow
        res = {}
        for ch, sig in (("on", np.maximum(hp, 0)), ("off", np.maximum(-hp, 0))):
            if self.lp[ch] is None:
                self.lp[ch] = np.zeros_like(sig)
            self.lp[ch] += (dt / p.emd_lp_tau) * (sig - self.lp[ch])
            d = self.lp[ch]
            rx = d[:, :-1] * sig[:, 1:] - sig[:, :-1] * d[:, 1:]
            ry = d[:-1, :] * sig[1:, :] - sig[:-1, :] * d[1:, :]
            res[ch] = (rx, ry)
        return res

    def step(self, cur):
        p = self.p
        half = p.grid_w // 2
        dark_px = cur < p.dark_thresh
        dark = float(dark_px.mean())
        dark_halves = [float(dark_px[:, :half].mean()), float(dark_px[:, half:].mean())]
        if self.prev is None:                # first frame only initialises state (as in the app)
            self.prev, self.bg, self.dark_s = cur.copy(), cur.copy(), dark
            self.dark_side = dark_halves
            self._emd(cur)
            return None
        # --- original app features ---
        signed = cur - self.prev
        diff = np.abs(signed)
        motion_l = float(diff[:, :half].mean())
        motion_r = float(diff[:, half:].mean())
        dbg = cur - self.bg
        novelty = float(np.abs(dbg).mean())
        self.bg = self.bg * p.bg_keep + cur * (1 - p.bg_keep)
        nd, loom, self.loom_acc = self._loom_update(dark, self.dark_s, self.loom_acc)
        self.dark_s = nd
        self.prev = cur
        out = {"motionL": motion_l, "motionR": motion_r, "novelty": novelty, "dark": dark,
               "darkSmooth": nd, "loom": loom, "loomAcc": self.loom_acc}
        # --- extended per-eye features ---
        emd = self._emd(cur)
        scale = 1000.0                       # correlator outputs are tiny; scale to readable numbers
        fx = np.zeros((p.grid_h, p.grid_w), np.float32); fy = np.zeros((p.grid_h, p.grid_w), np.float32)
        for rx, ry in emd.values():          # net motion field, ON + OFF
            fx[:, :-1] += rx * scale; fy[:-1, :] += ry * scale
        loom_map = lplc2_like(fx, fy, p.loom_arm, p.loom_arm_width)
        ox = np.zeros_like(fx); oy = np.zeros_like(fy)                       # OFF (darkening) edges only
        ox[:, :-1] = emd["off"][0] * scale; oy[:-1, :] = emd["off"][1] * scale
        loom_off_map = lplc2_like(ox, oy, p.loom_arm, p.loom_arm_width)
        for i, side in enumerate("LR"):
            sl_g = slice(0, half) if side == "L" else slice(half, None)
            sl_x = slice(0, half) if side == "L" else slice(half, None)          # Rx has grid_w-1 columns
            for ch, name in (("on", "t4"), ("off", "t5")):
                rx, ry = emd[ch]
                rx, ry = rx[:, sl_x] * scale, ry[:, sl_g] * scale
                outward = -rx if side == "L" else rx       # front-to-back = away from the screen centre
                out[f"{name}prog{side}"] = float(np.maximum(outward, 0).mean())
                out[f"{name}regr{side}"] = float(np.maximum(-outward, 0).mean())
                out[f"{name}up{side}"] = float(np.maximum(-ry, 0).mean())
                out[f"{name}down{side}"] = float(np.maximum(ry, 0).mean())
            out[f"expand{side}"] = float(loom_map[:, sl_g].mean())
            out[f"expandOff{side}"] = float(loom_off_map[:, sl_g].mean())
            sg = signed[:, sl_g]
            tot = float(np.abs(sg).sum())
            out[f"onFrac{side}"] = float(np.maximum(sg, 0).sum() / tot) if tot > 1e-9 else 0.5
            db = dbg[:, sl_g]
            out[f"novOn{side}"] = float(np.maximum(db, 0).mean())
            out[f"novOff{side}"] = float(np.maximum(-db, 0).mean())
            self.dark_side[i], _, self.loom_side[i] = self._loom_update(dark_halves[i], self.dark_side[i], self.loom_side[i])
            out[f"loomAcc{side}"] = self.loom_side[i]
        return out, diff


def iter_frames(path: Path, p: Params):
    """Yield (t, frame) sampled at p.fps from the video (repeating frames if the video is slower)."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video: {path}")
    native = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_native = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    info = {"native_fps": native, "native_frames": n_native,
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}
    yield info
    idx, frame = -1, None
    k = 0
    while True:
        t = k / p.fps
        if t >= p.max_s:
            break
        want = int(math.floor(t * native + 1e-6))
        while idx < want:
            ok, f = cap.read()
            if not ok:
                cap.release()
                return
            idx += 1
            frame = f
        yield t, frame
        k += 1
    cap.release()


def extract(path: Path, p: Params, save_maps: bool = False):
    gen = iter_frames(path, p)
    info = next(gen)
    fx = FeatureExtractor(p)
    rows, maps = [], []
    last_t = 0.0
    for t, frame in gen:
        last_t = t
        out = fx.step(to_grid(frame, p))
        if out is None:
            continue
        feats, diff = out
        rows.append({"t": t, **feats})
        if save_maps:
            maps.append((t, diff))
    duration = last_t + 1.0 / p.fps
    bin_s = p.bin_ms / 1000.0
    n_bins = max(1, int(math.ceil(duration / bin_s - 1e-9)))
    keys = [k for k in rows[0] if k != "t"] if rows else []
    acc = {k: np.zeros(n_bins) for k in keys}
    loom_max = np.zeros(n_bins)
    cnt = np.zeros(n_bins)
    for r in rows:
        b = min(n_bins - 1, int(r["t"] / bin_s))
        cnt[b] += 1
        for k in keys:
            acc[k][b] += r[k]
        loom_max[b] = max(loom_max[b], r["loomAcc"])
    safe = np.maximum(cnt, 1)
    bins = []
    for b in range(n_bins):
        row = {"t": round(b * bin_s, 4), "frames": int(cnt[b])}
        row.update({k: (acc[k][b] / safe[b]) if cnt[b] else 0.0 for k in keys})
        row["loomAccMax"] = float(loom_max[b])
        bins.append(row)
    map_arr = None
    if save_maps:
        map_arr = np.zeros((n_bins, p.grid_h, p.grid_w), np.float32)
        for t, d in maps:
            map_arr[min(n_bins - 1, int(t / bin_s))] += d
        map_arr /= safe[:, None, None]
    return {"video": info, "duration_s": duration, "frames_analyzed": len(rows) + 1,
            "bins": bins, "per_frame": rows}, map_arr


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("videos", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "features")
    ap.add_argument("--fps", type=float, default=Params.fps)
    ap.add_argument("--bin_ms", type=float, default=Params.bin_ms)
    ap.add_argument("--max_s", type=float, default=Params.max_s)
    ap.add_argument("--resize", choices=["area", "browser"], default=Params.resize,
                    help="40x30 downsampling: area average (default) or browser-like bilinear")
    ap.add_argument("--save_maps", action="store_true", help="also save per-bin 30x40 motion maps (.npz)")
    ap.add_argument("--per_frame", action="store_true", help="include per-frame values in the JSON")
    a = ap.parse_args()
    p = Params(fps=a.fps, bin_ms=a.bin_ms, max_s=a.max_s, resize=a.resize)
    a.out.mkdir(parents=True, exist_ok=True)
    for v in a.videos:
        res, maps = extract(v, p, a.save_maps)
        name = v.stem
        cols = list(res["bins"][0].keys())
        with open(a.out / f"{name}.features.csv", "w") as f:
            f.write(",".join(cols) + "\n")
            for r in res["bins"]:
                f.write(",".join(str(r[c]) if c in ("t", "frames") else f"{r[c]:.6g}" for c in cols) + "\n")
        doc = {"clip": name, "source": str(v), "binMs": p.bin_ms, "params": asdict(p),
               "video": res["video"], "durationS": round(res["duration_s"], 4),
               "framesAnalyzed": res["frames_analyzed"], "bins": res["bins"],
               "method": "Port of analyze() in app/flyreact.html plus per-eye flow features; see docstring of pipeline/extract_features.py"}
        if a.per_frame:
            doc["perFrame"] = res["per_frame"]
        (a.out / f"{name}.features.json").write_text(json.dumps(doc, indent=1))
        if maps is not None:
            np.savez_compressed(a.out / f"{name}.maps.npz", motion=maps.astype(np.float16), binMs=p.bin_ms)
        b = res["bins"]
        m = lambda k: np.mean([r[k] for r in b])
        print(f"{name}: {res['duration_s']:.1f}s, {len(b)} bins | mean motionL {m('motionL'):.4f} "
              f"motionR {m('motionR'):.4f} novelty {m('novelty'):.4f} loomAcc {m('loomAcc'):.4f} "
              f"-> {a.out / (name + '.features.csv')}")


if __name__ == "__main__":
    main()
