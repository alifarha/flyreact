#!/usr/bin/env python3
"""FlyReact in one command.

  python flyreact.py setup                  one-time: fetch the brain model and FlyWire annotations, build the
                                            neuron mapping, simulate the noise control (the score's ceiling)
  python flyreact.py run clips/mygame.mp4   video -> features -> whole-brain simulation -> viewer
  python flyreact.py view [clip]            open the viewer on the results that are already there

`run` only chains the scripts in pipeline/; each of them can still be run on its own.
"""
import argparse
import importlib.util
import socket
import subprocess
import sys
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PIPE = ROOT / "pipeline"
MODEL = ROOT / "brain_model" / "Drosophila_brain_model"
MODEL_URL = "https://github.com/philshiu/Drosophila_brain_model"
ANNOT = ROOT / "data" / "flywire" / "Supplemental_file1_neuron_annotations.tsv"
ANNOT_URL = ("https://github.com/flyconnectome/flywire_annotations/raw/main/supplemental_files/"
             "Supplemental_file1_neuron_annotations.tsv")
MAPPING = ROOT / "results" / "mapping" / "input_neurons.csv"
NOISE_CLIP = ROOT / "clips" / "controls" / "control_noise.mp4"
NOISE_SIM = ROOT / "results" / "sim" / "control_noise" / "seed0.npz"
PORT = 8765
WALL_PER_SIM_S = 2.5   # measured on a laptop, see docs/PHASE4_REPORT.md


def step(msg):
    print(f"\n\033[1m==> {msg}\033[0m", flush=True)


def py(script, *args):
    subprocess.run([sys.executable, str(PIPE / script), *map(str, args)], check=True, cwd=ROOT)


def missing_packages():
    need = {"brian2": "brian2", "cv2": "opencv-python-headless", "pandas": "pandas", "pyarrow": "pyarrow"}
    return [pip for mod, pip in need.items() if importlib.util.find_spec(mod) is None]


def check_packages():
    miss = missing_packages()
    if miss:
        sys.exit(f"Missing Python packages: {', '.join(miss)}.\n"
                 "Install them with:  pip install -r pipeline/requirements.txt   (Python 3.10 or newer)")


def prepare(seeds):
    """Local, repeatable preparation: mapping, control clips, noise control simulation."""
    if not MAPPING.exists():
        step("Resolving the video-to-neuron mapping against FlyWire")
        py("build_mapping.py")
    if not NOISE_CLIP.exists():
        step("Drawing the control and test clips")
        py("make_test_stimuli.py")
    if not NOISE_SIM.exists():
        step(f"Simulating the random-noise control (the score's ceiling), about {10 * WALL_PER_SIM_S * len(seeds) / 60:.0f} min")
        py("simulate_clip.py", NOISE_CLIP, "--seeds", *seeds)


def cmd_setup(a):
    check_packages()
    if not (MODEL / "Connectivity_783.parquet").exists():
        step(f"Cloning the Shiu et al. brain model (about 400 MB) from {MODEL_URL}")
        MODEL.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--depth", "1", MODEL_URL, str(MODEL)], check=True)
    if not ANNOT.exists():
        step("Downloading the FlyWire neuron annotations (31 MB)")
        ANNOT.parent.mkdir(parents=True, exist_ok=True)
        tmp = ANNOT.with_suffix(".part")
        urllib.request.urlretrieve(ANNOT_URL, tmp)
        tmp.rename(ANNOT)
    prepare(a.seeds)
    step("Setup complete. Next:  python flyreact.py run clips/yourclip.mp4")


def cmd_run(a):
    video = a.video.resolve()
    if not video.exists():
        sys.exit(f"No such file: {a.video}")
    check_packages()
    if not (MODEL / "Connectivity_783.parquet").exists() or not ANNOT.exists():
        sys.exit("The brain model or the FlyWire annotations are not here yet.\nRun first:  python flyreact.py setup")
    prepare(a.seeds)
    clip = video.stem

    step(f"Extracting fly-eye features from {video.name}")
    py("extract_features.py", video)

    import json
    bins = json.loads((ROOT / "results" / "features" / f"{clip}.features.json").read_text())
    dur = len(bins["bins"]) * bins["binMs"] / 1000
    if a.max_s:
        dur = min(dur, a.max_s)
    est = dur * WALL_PER_SIM_S * len(a.seeds)
    step(f"Simulating the whole brain: {dur:.1f} s of video x {len(a.seeds)} seed(s), roughly {est / 60:.1f} min")
    extra = ["--max_s", a.max_s] if a.max_s else []
    py("simulate_clip.py", video, "--seeds", *a.seeds, *extra)

    step("Exporting results")
    py("export_results.py", clip, *(["--title", a.title] if a.title else []))
    py("export_viewer.py")

    if a.no_open:
        step(f"Done. Open it with:  python flyreact.py view {clip}")
    else:
        serve(clip)


def port_busy():
    with socket.socket() as s:
        s.settimeout(0.3)
        return s.connect_ex(("127.0.0.1", PORT)) == 0


def serve(clip=None, no_open=False):
    url = f"http://localhost:{PORT}/" + (f"#{clip}" if clip else "")
    if port_busy():                      # most likely our own viewer from an earlier run
        step(f"Port {PORT} is already serving. Opening {url}")
        if not no_open:
            webbrowser.open(url)
        return
    step(f"Viewer at {url}   (Ctrl+C to stop)")
    if not no_open:
        webbrowser.open(url)
    import functools
    import http.server

    class Handler(http.server.SimpleHTTPRequestHandler):
        """Serve viewer/ and tell the browser to re-check files, so an edited script is never served stale."""
        def end_headers(self):
            self.send_header("Cache-Control", "no-cache")
            super().end_headers()

        def log_message(self, *args):
            pass

    try:
        http.server.ThreadingHTTPServer(("", PORT), functools.partial(Handler, directory=str(ROOT / "viewer"))).serve_forever()
    except KeyboardInterrupt:
        print()


def main():
    ap = argparse.ArgumentParser(description="Show video to a simulated fruit fly brain.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("setup", help="one-time downloads and controls")
    s.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    s.set_defaults(fn=cmd_setup)

    r = sub.add_parser("run", help="simulate a video and open the viewer")
    r.add_argument("video", type=Path)
    r.add_argument("--title", help="name shown in the viewer (default: the file name)")
    r.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="random seeds to simulate (default: 0 1 2)")
    r.add_argument("--max-s", dest="max_s", type=float, help="only use the first N seconds")
    r.add_argument("--no-open", action="store_true", help="do not start the viewer afterwards")
    r.set_defaults(fn=cmd_run)

    v = sub.add_parser("view", help="open the viewer")
    v.add_argument("clip", nargs="?")
    v.add_argument("--no-open", action="store_true", help="serve only, do not open a browser window")
    v.set_defaults(fn=lambda a: serve(a.clip, a.no_open))

    a = ap.parse_args()
    try:
        a.fn(a)
    except subprocess.CalledProcessError as e:
        sys.exit(f"\nStopped: {Path(e.cmd[1]).name} failed (exit code {e.returncode}).")


if __name__ == "__main__":
    main()
