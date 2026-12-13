"""Record docs/images/tour.gif from the viewer, frame by frame, with headless Chrome and ffmpeg.

Needs the viewer running (python flyreact.py view), Google Chrome and ffmpeg.
Usage: python pipeline/make_readme_gif.py [clip] [start_s] [seconds]
"""
import subprocess
import urllib.request
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
FPS, W, H = 12, 1600, 900          # wide enough for the dock to show the escape chip

clip = sys.argv[1] if len(sys.argv) > 1 else "test_loom_dark"
start = float(sys.argv[2]) if len(sys.argv) > 2 else 0.2
secs = float(sys.argv[3]) if len(sys.argv) > 3 else 4.0
out = ROOT / "docs" / "images" / "tour.gif"

try:
    urllib.request.urlopen("http://localhost:8765/", timeout=3)
except OSError:
    raise SystemExit("The viewer is not running. Start it first:  python flyreact.py view")


def shoot(tmp, k):
    url = f"http://localhost:8765/?t={start + k / FPS:.3f}&sway={k / FPS:.3f}#{clip}"      # the whole page, not the clean view
    png = Path(tmp) / f"f{k:03d}.png"
    png.unlink(missing_ok=True)
    subprocess.run([CHROME, "--headless=new", f"--user-data-dir={tmp}/chrome", "--hide-scrollbars",
                    f"--window-size={W},{H}", "--force-device-scale-factor=1", "--enable-unsafe-swiftshader",
                    "--virtual-time-budget=9000", f"--screenshot={png}", url],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120)
    return png.stat().st_size if png.exists() else 0


with tempfile.TemporaryDirectory() as tmp:
    n = int(secs * FPS)
    size = {}
    for k in range(n):
        size[k] = shoot(tmp, k)
        print(f"\rframe {k + 1}/{n}", end="", flush=True)
    # A frame taken while the page was still loading is almost black, so its PNG is far smaller than the rest.
    # Retake those until every frame is a real one; never write a GIF with a bad frame in it.
    for attempt in range(6):
        typical = sorted(size.values())[int(n * 0.75)]
        bad = [k for k in range(n) if size[k] < 0.6 * typical]
        if not bad:
            break
        print(f"\nretaking {len(bad)} frame(s) that caught the page loading (pass {attempt + 1})", end="", flush=True)
        for k in bad:
            size[k] = shoot(tmp, k)
    else:
        raise SystemExit(f"\nstill {len(bad)} bad frames after retries; no GIF written")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", f"{tmp}/f%03d.png", "-vf",
                    "scale=1000:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=bayer:bayer_scale=4",
                    str(out)], check=True)
    print(f"\nframe PNG sizes: min {min(size.values()) // 1000} kB, median {sorted(size.values())[n // 2] // 1000} kB")
print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")
