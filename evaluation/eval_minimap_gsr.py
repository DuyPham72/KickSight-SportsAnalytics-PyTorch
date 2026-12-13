"""Pitch localisation error in metres (proposal eq. 8) on SoccerNet-GSR.

SoccerNet Game State Reconstruction clips carry ground-truth pitch positions for
every player, referee and ball box. The ground-truth image boxes are projected
with our homography, so the number isolates the calibration stage:

    e = || H * (bottom-middle of GT box) - GT pitch position ||   [metres]

  python -m evaluation.eval_minimap_gsr run   --limit 0      # calibrate + refine every clip (cached)
  python -m evaluation.eval_minimap_gsr score                # table + outputs/gsr/minimap_error.json
"""
from __future__ import annotations
import argparse, json, subprocess, sys
from pathlib import Path
import numpy as np

from kicksight.paths import DETECTOR, GSR, GSR_OUT, KEYPOINTS, ROOT
GSR = GSR
OUT = GSR_OUT
IMG = "img1/%06d.jpg"                                   # cv2 reads the folder as a video; frame k = image k+1


def sequences(limit=0):
    s = sorted(p.name for p in GSR.iterdir() if (p / "Labels-GameState.json").exists())
    return s[:limit] if limit else s


def write_tracks(seqs, stride):
    """Player boxes from our detector on the sampled frames: the refit masks players out of the line pixels."""
    from ultralytics import YOLO
    model = None
    for s in seqs:
        out = OUT / "_tracks" / s / "tracks.csv"
        if out.exists(): continue
        model = model or YOLO(str(DETECTOR))
        ims = sorted((GSR / s / "img1").glob("*.jpg"))[::stride]
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w") as fp:
            fp.write("frame,track_id,class_id,x1,y1,x2,y2,conf" + chr(10))
            for i in range(0, len(ims), 8):
                for im, r in zip(ims[i:i + 8], model.predict([str(x) for x in ims[i:i + 8]], imgsz=1280, conf=0.3, half=True, verbose=False)):
                    for b, c, cf in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy()):
                        fp.write(f"{int(im.stem) - 1},-1,{int(c)},{b[0]:.1f},{b[1]:.1f},{b[2]:.1f},{b[3]:.1f},{cf:.3f}" + chr(10))


def cmd_run(args):
    py = sys.executable
    write_tracks(sequences(args.limit), args.stride)
    for i, s in enumerate(sequences(args.limit)):
        if not (OUT / s / "vit_raw.npz").exists():             # ViTPose-S keypoints, as the pipeline runs them
            subprocess.run([py, "-m", "kicksight.calibration.keypoint_calib", "--game", s, "--video-root", str(GSR),
                            "--video-name", IMG, "--out", str(OUT), "--end-sec", "0", "--stride", str(args.stride), "--no-pnl-refine",
                            "--tag", "vit_raw", "--kp-model", str(KEYPOINTS), "--no-lines", "--kp-threshold", "0.5"],
                           check=True, capture_output=True, cwd=ROOT)
        if not (OUT / s / "dense_H_vit.npz").exists():
            r = subprocess.run([py, "-m", "kicksight.calibration.ptz_refit", "--game", s, "--root", str(OUT), "--tag", "vit_raw",
                                "--out-tag", "_vit", "--kp-th", "0.3", "--video-root", str(GSR), "--video-name", IMG,
                                "--tracks-root", str(OUT / "_tracks")],
                               capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=ROOT)
            if r.returncode: print(f"  {s}: refine failed: {(r.stderr or '').strip().splitlines()[-1:]}")
        print(f"[{i + 1}] {s} done", flush=True)


def load_gt(seq):
    """-> frame (0-based), is_ball, image foot point (2), pitch position (2)"""
    d = json.load(open(GSR / seq / "Labels-GameState.json"))
    idx = {im["image_id"]: int(Path(im["file_name"]).stem) - 1 for im in d["images"]}
    rows = []
    for a in d["annotations"]:
        bp = a.get("bbox_pitch"); bi = a.get("bbox_image")
        if a.get("category_id") not in (1, 2, 3, 4) or not bp or not bi: continue
        rows.append((idx[a["image_id"]], a["category_id"] == 4, bi["x_center"], bi["y"] + bi["h"],
                     bp["x_bottom_middle"], bp["y_bottom_middle"]))
    r = np.array(rows, np.float64).reshape(-1, 6)
    return r[:, 0].astype(int), r[:, 1].astype(bool), r[:, 2:4], r[:, 4:6]


def project(H, pts):
    q = np.einsum("nij,nj->ni", H, np.c_[pts, np.ones(len(pts))])
    return q[:, :2] / np.where(np.abs(q[:, 2:3]) < 1e-9, 1e-9, q[:, 2:3])


def summarise(name, what, err, n_total):
    if not len(err):
        return {"homography": name, "object": what, "gt_boxes": int(n_total), "covered_%": 0.0}
    return {"homography": name, "object": what, "gt_boxes": int(n_total),
            "covered_%": round(100.0 * len(err) / max(n_total, 1), 1),
            "mean_m": round(float(err.mean()), 2), "median_m": round(float(np.median(err)), 2),
            "p90_m": round(float(np.percentile(err, 90)), 2),
            "within_1m_%": round(100.0 * float((err < 1).mean()), 1),
            "within_2m_%": round(100.0 * float((err < 2).mean()), 1)}


def cmd_score(args):
    V = ("raw", "raw_kept", "refined")
    acc = {(v, b): [] for v in V for b in (False, True)}
    tot = {k: 0 for k in acc}
    per_seq = []; used = 0
    for s in sequences(args.limit):
        if not (OUT / s / "pnl_raw.npz").exists(): continue
        used += 1
        fr, ball, foot, gt = load_gt(s)
        raw = np.load(OUT / s / "pnl_raw.npz"); rf = raw["frames"].astype(int)
        F = int(fr.max()) + 1
        Hs = {"raw": (np.zeros((F, 3, 3)), np.zeros(F, bool), np.zeros(F, bool))}
        m = rf < F
        Hs["raw"][0][rf[m]] = np.nan_to_num(raw["H"][m]); Hs["raw"][1][rf[m]] = raw["valid"][m]; Hs["raw"][2][rf[m]] = True
        Hd = np.zeros((F, 3, 3)); vd = np.zeros(F, bool)
        if (OUT / s / args.dense).exists():
            d = np.load(OUT / s / args.dense); k = np.arange(len(d["valid"])) + int(d["f0"]); mm = k < F
            Hd[k[mm]] = d["H"][mm]; vd[k[mm]] = d["valid"][mm]
        Hs["raw_kept"] = (Hs["raw"][0], Hs["raw"][1] & vd, Hs["raw"][2])   # raw, only where the refit also answers
        Hs["refined"] = (Hd, vd, np.ones(F, bool))
        row = {"sequence": s}
        for v, (H, valid, evaluated) in Hs.items():
            for b in (False, True):
                sel = (ball == b) & evaluated[fr]               # raw is only computed on strided frames
                ok = sel & valid[fr]
                e = np.linalg.norm(project(H[fr[ok]], foot[ok]) - gt[ok], axis=1) if ok.any() else np.zeros(0)
                acc[(v, b)].append(e); tot[(v, b)] += int(sel.sum())
                if not b: row[f"{v}_median_m"] = round(float(np.median(e)), 2) if len(e) else None; row[f"{v}_covered_%"] = round(100.0 * ok.sum() / max(sel.sum(), 1), 1)
        per_seq.append(row)
    names = {"raw": "PnLCalib per-frame (raw)", "raw_kept": "raw, frames the refit keeps", "refined": "refined (ours)"}
    rows = [summarise(names[v], "ball" if b else "players + referees", np.concatenate(acc[(v, b)]), tot[(v, b)])
            for v in V for b in (False, True)]
    cols = list(rows[0].keys())
    print(f"\nSoccerNet-GSR valid, {used} clips\n")
    print("| " + " | ".join(cols) + " |"); print("|" + "---|" * len(cols))
    for r in rows: print("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
    json.dump({"clips": used, "rows": rows, "per_sequence": per_seq}, open(OUT / args.json, "w"), indent=2)


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("run"); a.add_argument("--limit", type=int, default=0); a.add_argument("--stride", type=int, default=5); a.set_defaults(fn=cmd_run)
    b = sub.add_parser("score"); b.add_argument("--limit", type=int, default=0); b.add_argument("--dense", default="dense_H_vit.npz"); b.add_argument("--json", default="minimap_error.json"); b.set_defaults(fn=cmd_score)
    args = ap.parse_args(); args.fn(args)


if __name__ == "__main__":
    main()
