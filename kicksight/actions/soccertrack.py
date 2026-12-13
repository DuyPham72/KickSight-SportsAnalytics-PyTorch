"""Convert SoccerTrack-v2 ground truth into the stage-2 source format.

One output folder per half:  outputs/soccertrack/<match>_<1st|2nd>/
  src.npz           p_frame, p_tid, p_x, p_y   person pitch positions (metres, centred)
                    b_frame, b_x, b_y          ball pitch positions
                    num_frames
  Labels-ball.json  12-class events of that half, 0-based "frame", "position" in ms

The game-state JSON is ~2.7 GB per half, so it is streamed with ijson.
Frames are converted from the dataset's 1-based index to 0-based.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import ijson, numpy as np

from kicksight.paths import ROOT, SOCCERTRACK, ST_FEATURES
SRC = SOCCERTRACK
DST = ST_FEATURES
PERSON_ROLES = {"player", "goalkeeper", "referee"}


def convert_half(match: str, half: str):
    out = DST / f"{match}_{half}"
    if (out / "src.npz").exists():
        print(f"[skip] {out.name}"); return
    out.mkdir(parents=True, exist_ok=True)
    fr, tid, xs, ys = [], [], [], []
    with open(SRC / "gsr" / match / f"{match}_{half}.json", "rb") as f:
        for a in ijson.items(f, "annotations.item", use_float=True):
            if a.get("supercategory") != "object":
                continue
            if a.get("attributes", {}).get("role") not in PERSON_ROLES:
                continue
            bp = a.get("bbox_pitch")
            if not bp:
                continue
            fr.append(int(a["image_id"][-6:]) - 1); tid.append(int(a["track_id"]))
            xs.append(bp["x_bottom_middle"]); ys.append(bp["y_bottom_middle"])
    b = np.load(SRC / "ball" / f"{match}_{half}_ball.npz")
    ok = (b["status"] >= 0) & np.isfinite(b["x"]) & np.isfinite(b["y"])
    n = int(max(max(fr), int(b["frame"].max()) - 1)) + 1
    np.savez_compressed(out / "src.npz",
                        p_frame=np.array(fr, np.int32), p_tid=np.array(tid, np.int32),
                        p_x=np.array(xs, np.float32), p_y=np.array(ys, np.float32),
                        b_frame=(b["frame"][ok] - 1).astype(np.int32),
                        b_x=b["x"][ok].astype(np.float32), b_y=b["y"][ok].astype(np.float32),
                        num_frames=np.int64(n))
    ev = json.load(open(SRC / "bas" / match / f"{match}_12_class_events.json"))
    hn = "1" if half == "1st" else "2"
    anns = [{"label": a["label"], "frame": int(a["frame"]) - 1,
             "position": str(int(round((int(a["frame"]) - 1) * 40))), "gameTime": a["gameTime"]}
            for a in ev["actions"] if a["gameTime"].strip().startswith(hn + " ")]
    json.dump({"annotations": anns, "fps": 25.0}, open(out / "Labels-ball.json", "w"))
    print(f"[done] {out.name}: frames={n} person rows={len(fr)} events={len(anns)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--matches", nargs="*", default=None)
    args = ap.parse_args()
    matches = args.matches or sorted(p.name for p in (SRC / "gsr").iterdir() if p.is_dir())
    for m in matches:
        for half in ("1st", "2nd"):
            if (SRC / "gsr" / m / f"{m}_{half}.json").exists():
                convert_half(m, half)


if __name__ == "__main__":
    main()
