"""Synthetic test stimuli and control clips (320x240, 60 fps, 10 s, MP4).

Controls (baseline for the Fly Score, Phase 4 of the project plan):
  control_gray     uniform mid-gray screen
  control_noise    new random gray-level noise every frame (40x30 blocks)
  control_drift    slowly drifting texture with natural-image statistics (stand-in for slow nature footage)
Unit tests for the feature -> neuron mapping (each should drive one feature family):
  test_bar_right   dark vertical bar sweeping left -> right (left eye: back-to-front, right eye: front-to-back)
  test_bar_up      dark horizontal bar sweeping bottom -> top
  test_loom_dark   dark disc expanding at the centre, repeats every 2 s
  test_loom_bright bright disc expanding on a dark background (checks looming is not dark-only)
  test_recede_dark the dark loom played backwards (a shrinking disc: same edges, inward motion)

Usage: python pipeline/make_test_stimuli.py   -> clips/controls/*.mp4, clips/tests/*.mp4
"""
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
W, H, FPS, DUR = 320, 240, 60, 10.0


def write(path, frame_fn):
    if path.exists():                 # keep existing clips byte-identical; delete a file to regenerate it
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    for k in range(int(DUR * FPS)):
        g = np.clip(frame_fn(k / FPS), 0, 255).astype(np.uint8)
        vw.write(cv2.cvtColor(g, cv2.COLOR_GRAY2BGR))
    vw.release()
    print("wrote", path)


rng = np.random.default_rng(0)
yy, xx = np.mgrid[0:H, 0:W]


def gray(t):
    return np.full((H, W), 128.0)


def noise(t):
    return cv2.resize(rng.integers(0, 256, (30, 40)).astype(np.float32), (W, H), interpolation=cv2.INTER_NEAREST)


def bar_right(t):
    f = np.full((H, W), 200.0)
    x = (t % 2.5) / 2.5 * (W + 40) - 20
    f[:, max(0, int(x - 15)):max(0, int(x + 15))] = 30
    return f


def bar_up(t):
    f = np.full((H, W), 200.0)
    y = H + 20 - (t % 2.5) / 2.5 * (H + 40)
    f[max(0, int(y - 15)):max(0, int(y + 15)), :] = 30
    return f


def loom(bg, fg):
    def fn(t):
        p = (t % 2.0) / 2.0
        r = 4 + 150 * p ** 3          # accelerating approach
        f = np.full((H, W), float(bg))
        f[(xx - W / 2) ** 2 + (yy - H / 2) ** 2 < r * r] = fg
        return f
    return fn


def recede(bg, fg):
    """A loom played backwards: the disc shrinks. Same edges and contrast, inward motion."""
    def fn(t):
        p = 1 - (t % 2.0) / 2.0
        r = 4 + 150 * p ** 3
        f = np.full((H, W), float(bg))
        f[(xx - W / 2) ** 2 + (yy - H / 2) ** 2 < r * r] = fg
        return f
    return fn


def drift_texture():
    """Stand-in for slow nature footage: a texture with natural-image statistics (amplitude ~ 1/f),
    drifting slowly (about one grid cell per second) with a slow change in overall brightness."""
    r2 = np.random.default_rng(1)
    big_h, big_w = H * 2, W * 2
    fy, fx = np.fft.fftfreq(big_h)[:, None], np.fft.fftfreq(big_w)[None, :]
    f = np.sqrt(fx ** 2 + fy ** 2)
    f[0, 0] = 1
    img = np.real(np.fft.ifft2(np.fft.fft2(r2.standard_normal((big_h, big_w))) / f))
    img = (img - img.mean()) / img.std()
    tex = 128 + 38 * img

    def fn(t):
        dx, dy = int(8 * t), int(3 * t)                    # pixels; 8 px = one grid cell
        f = np.roll(np.roll(tex, -dx, axis=1), -dy, axis=0)[:H, :W]
        return f + 10 * np.sin(2 * np.pi * t / 8)
    return fn


write(ROOT / "clips/controls/control_gray.mp4", gray)
write(ROOT / "clips/controls/control_noise.mp4", noise)
write(ROOT / "clips/tests/test_bar_right.mp4", bar_right)
write(ROOT / "clips/tests/test_bar_up.mp4", bar_up)
write(ROOT / "clips/tests/test_loom_dark.mp4", loom(200, 20))
write(ROOT / "clips/tests/test_loom_bright.mp4", loom(20, 220))
write(ROOT / "clips/tests/test_recede_dark.mp4", recede(200, 20))
write(ROOT / "clips/controls/control_drift.mp4", drift_texture())
