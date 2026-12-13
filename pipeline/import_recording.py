"""Add a live recording to the viewer's shipped clips.

"Record 20 s" in live mode saves a <name>.flyreact.json file: the simulated reaction (spikes, rates, score) to
whatever was shown, from one in-browser run. It contains no picture. This script puts it into viewer/data/ so it
appears in the clip list for everyone. A recording whose name matches an entry in pipeline/videos.json (for example
"Rickroll") gets that entry's title and description and goes into the "Videos" group at the top of the list; any other
recording goes under "Recorded live".

Usage: python pipeline/import_recording.py ~/Downloads/live_rickroll_abc123.flyreact.json [--title "Rickroll"]
       python pipeline/import_recording.py --all [FOLDER]      every *.flyreact.json in FOLDER (default: ~/Downloads)
       python pipeline/import_recording.py --remove live_rickroll_abc123
"""
import argparse
import base64
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "viewer" / "data"
CATALOGUE = json.loads((ROOT / "pipeline" / "videos.json").read_text())
LIVE_NOTE = "Recorded live in the browser, one run"


def norm(text):
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def known_video(title):
    """The catalogue entry this recording's name refers to, if any."""
    t = norm(title)
    for v in CATALOGUE["videos"]:
        if t in [norm(n) for n in v["names"] + [v["title"], v["key"]]]:
            return v
    return None


def add(path, index, title=None):
    rec = json.loads(path.read_text())
    doc = rec.get("doc", {})
    if not doc.get("meta", {}).get("recordedLive"):
        raise SystemExit(f"{path.name}: this is not a live recording file.")
    if title:
        doc["title"] = title
    v = known_video(doc["title"])
    if v:                                                    # one entry per famous video: a new take replaces the old one
        doc["title"], doc["blurb"], doc["category"] = v["title"], f"{v['blurb']}. {LIVE_NOTE}", CATALOGUE["category"]
        for old in [c for c in index["clips"] if c.get("video") == v["key"] and c["id"] != doc["clip"]]:
            remove(old["id"], index)
    else:
        doc["category"] = "Recorded live"
    idx, counts = base64.b64decode(rec["spikes"]["idx"]), base64.b64decode(rec["spikes"]["counts"])
    assert len(idx) == 4 * doc["nActive"] and len(counts) == doc["nActive"] * doc["nBins"], f"{path.name} is damaged"
    (OUT / "clips" / f"{doc['clip']}.bin").write_bytes(idx + counts)
    (OUT / "clips" / f"{doc['clip']}.json").write_text(json.dumps(doc, separators=(",", ":")))
    s = doc["score"]
    entry = {"id": doc["clip"], "title": doc["title"], "category": doc["category"], "blurb": doc["blurb"], "score": s["score"],
             "grade": s["grade"], "durationS": s["duration"], "escapeEvents": len(doc["escapeEvents"]), "recordedLive": True}
    if v:
        entry["video"] = v["key"]
    index["clips"] = [c for c in index["clips"] if c["id"] != doc["clip"]] + [entry]
    print(f"added \"{doc['title']}\" to {doc['category']}: Fly Score {s['score']} ({s['grade']}), {len(doc['escapeEvents'])} escape bursts, "
          f"{doc['nBins'] / 10:.0f} s, {(len(idx) + len(counts)) / 1e6:.1f} MB")


def remove(clip_id, index):
    index["clips"] = [c for c in index["clips"] if c["id"] != clip_id]
    for ext in ("json", "bin"):
        (OUT / "clips" / f"{clip_id}.{ext}").unlink(missing_ok=True)
    print("removed", clip_id)


def ordered(clips):
    """Videos first, in catalogue order; everything else keeps its place."""
    rank = {v["key"]: i for i, v in enumerate(CATALOGUE["videos"])}
    videos = sorted((c for c in clips if c.get("category") == CATALOGUE["category"]), key=lambda c: rank.get(c.get("video"), 999))
    return videos + [c for c in clips if c.get("category") != CATALOGUE["category"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file", nargs="?", type=Path)
    ap.add_argument("--title")
    ap.add_argument("--all", nargs="?", const=str(Path.home() / "Downloads"), metavar="FOLDER")
    ap.add_argument("--remove", metavar="CLIP_ID")
    a = ap.parse_args()
    index = json.loads((OUT / "index.json").read_text())
    if a.remove:
        remove(a.remove, index)
    elif a.all:
        files = sorted(Path(a.all).expanduser().glob("*.flyreact.json"), key=lambda p: p.stat().st_mtime)
        if not files:
            raise SystemExit(f"No .flyreact.json files in {a.all}")
        for f in files:                                      # oldest first, so the newest take of a video wins
            add(f, index)
    elif a.file:
        add(a.file, index, a.title)
    else:
        ap.error("give a recording file, --all or --remove")
    index["clips"] = ordered(index["clips"])
    (OUT / "index.json").write_text(json.dumps(index, indent=1))


if __name__ == "__main__":
    main()
