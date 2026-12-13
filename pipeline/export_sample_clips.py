"""Phase 2: export the apps' procedural sample clips as video files.

Renders each sample frame-by-frame in a headless Chromium (Playwright), at fixed time steps
(not real time, so every export is identical), using the exact drawing code from the apps
(pipeline/sample_clips.js). Also records, for every frame, the features computed in the browser
with the app's own analyze() logic, so the Python extractor can be checked against it.

Setup (once):  pip install playwright && playwright install chromium
Usage:         python pipeline/export_sample_clips.py            # all 8 clips
               python pipeline/export_sample_clips.py --set replit
Outputs:       clips/samples/<set>_<id>.mp4   (320x240, 60 fps, 10 s, H.264 via ffmpeg if available)
               results/features/browser_reference/<set>_<id>.browser.json
"""
import argparse
import base64
import json
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
SETS = {
    "replit": ("REPLIT_DEMOS", ["space", "racing", "arcade", "blocks"]),
    "html": ("HTML_DEMOS", ["invaders", "racer", "pong", "puzzle"]),
}
W, H, DUR = 320, 240, 10.0

# Feature code copied from analyze() in app/flyreact.html (activity formulas left out).
PAGE = """<!doctype html><html><body style="margin:0;background:#000">
<canvas id="src" width="320" height="240"></canvas>
<script>%s</script>
<script>
const GW=40,GH=30,N=GW*GH;
const src=document.getElementById('src'),sctx=src.getContext('2d');
const an=document.createElement('canvas');an.width=GW;an.height=GH;const actx=an.getContext('2d',{willReadFrequently:true});
let cur,prev,bg,hasPrev,darkS,loomAcc;
window.resetFx=()=>{cur=new Float32Array(N);prev=new Float32Array(N);bg=new Float32Array(N);hasPrev=false;darkS=0;loomAcc=0;};
window.frame=(set,id,t)=>{
  const D=window[set]; if(set==='HTML_DEMOS') D[id](sctx,t); else D[id](sctx,320,240,t);
  actx.drawImage(src,0,0,GW,GH);const d=actx.getImageData(0,0,GW,GH).data;let dark=0;
  for(let i=0;i<N;i++){cur[i]=(.299*d[i*4]+.587*d[i*4+1]+.114*d[i*4+2])/255;if(cur[i]<.22)dark++;}dark/=N;
  let f=null;
  if(!hasPrev){prev.set(cur);bg.set(cur);darkS=dark;hasPrev=true;}
  else{let mL=0,mR=0,nov=0;
    for(let y=0;y<GH;y++)for(let x=0;x<GW;x++){const i=y*GW+x,dd=Math.abs(cur[i]-prev[i]);nov+=Math.abs(cur[i]-bg[i]);if(x<GW/2)mL+=dd;else mR+=dd;bg[i]=bg[i]*.97+cur[i]*.03;}
    mL/=N/2;mR/=N/2;nov/=N;
    const nd=darkS*.7+dark*.3,loom=Math.max(0,nd-darkS-.002);darkS=nd;loomAcc=loomAcc*.85+loom;prev.set(cur);
    f={t,motionL:mL,motionR:mR,novelty:nov,dark,loom,loomAcc};}
  return {png:src.toDataURL('image/png'),f};
};
</script></body></html>"""


def writer(path: Path, fps: float):
    if shutil.which("ffmpeg"):
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
               "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "12",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        return (lambda img: proc.stdin.write(img.tobytes())), (lambda: (proc.stdin.close(), proc.wait()))
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    return vw.write, vw.release


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=[*SETS, "all"], default="all")
    ap.add_argument("--fps", type=float, default=60.0)
    a = ap.parse_args()
    js = (ROOT / "pipeline" / "sample_clips.js").read_text()
    out_v = ROOT / "clips" / "samples"
    out_f = ROOT / "results" / "features" / "browser_reference"
    out_v.mkdir(parents=True, exist_ok=True)
    out_f.mkdir(parents=True, exist_ok=True)
    n = int(round(DUR * a.fps))
    with sync_playwright() as pw:
        br = pw.chromium.launch()
        page = br.new_page(viewport={"width": W, "height": H})
        page.set_content(PAGE % js)
        for set_name in (SETS if a.set == "all" else [a.set]):
            glob, ids = SETS[set_name]
            for cid in ids:
                name = f"{set_name}_{cid}"
                page.evaluate("resetFx()")
                write, close = writer(out_v / f"{name}.mp4", a.fps)
                feats = []
                for k in range(n):
                    r = page.evaluate("([s,i,t])=>frame(s,i,t)", [glob, cid, k / a.fps])
                    img = cv2.imdecode(np.frombuffer(base64.b64decode(r["png"].split(",", 1)[1]), np.uint8), cv2.IMREAD_COLOR)
                    write(img)
                    if r["f"]:
                        feats.append(r["f"])
                close()
                (out_f / f"{name}.browser.json").write_text(json.dumps(
                    {"clip": name, "fps": a.fps, "frames": n, "perFrame": feats}))
                print(f"wrote {out_v / (name + '.mp4')} ({n} frames)")
        br.close()


if __name__ == "__main__":
    main()
