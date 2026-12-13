"""SoccerNet calibration-2023 -> YOLO-pose dataset with PnLCalib's 57 pitch keypoints.

Keypoints are generated with PnLCalib's own label code (KeypointsDB: line intersections, circle tangents,
homography-completed points), so a YOLO26-pose model trained on this predicts the same keypoint ids that
PnLCalib's HRNet keypoint network predicts and can replace it in keypoint_calib.py. Same filtering as PnLCalib's
training targets: in frame and projection error <= 5 px. One "pitch" object per image with a full-image box.

  python -m kicksight.calibration.build_keypoint_dataset [--limit N]      -> data/pitch_pose57/{images,labels}/{train,valid,test}
"""
import argparse, json, os, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np, torch

from kicksight.paths import CALIB_2023, PITCH_POSE57, PNLCALIB, ROOT
sys.path.insert(0, str(PNLCALIB))
from utils.utils_keypoints import KeypointsDB

SRC = CALIB_2023
DST = PITCH_POSE57
W, H, NK = 960, 540, 57
DUMMY = torch.zeros(3, H, W)


def keypoints57(data):
    """-> (57, 3) array x, y (pixels at 960x540), visibility 0/2."""
    if "Goal left post left" in data: data["Goal left post left "] = data.pop("Goal left post left")
    db = KeypointsDB(data, DUMMY); db.get_full_keypoints()
    out = np.zeros((NK, 3), np.float32)
    for k, v in db.keypoints_final.items():
        if not (1 <= k <= NK) or not v.get("in_frame"): continue
        if v.get("proj_err", 0.0) > db.proj_err_th: continue
        if 0 <= v["x"] < W and 0 <= v["y"] < H: out[k - 1] = (v["x"], v["y"], 2)
    return out


def label_of(p):
    try: return keypoints57(json.load(open(p.with_suffix(".json"))))
    except Exception: return None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--all-cameras", action="store_true")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = ap.parse_args()
    for split in ("train", "valid", "test"):
        d = SRC / f"{split}_x" / split; info = json.load(open(d / "match_info.json"))
        imgs = sorted(d.glob("*.jpg"))
        if not a.all_cameras:                                     # PnLCalib trains on the main camera only (no replays)
            imgs = [p for p in imgs if int(info[p.name]["ms_time"]) == int(info[p.name]["replay_time"])]
        if a.limit: imgs = imgs[:a.limit]
        (DST / "images" / split).mkdir(parents=True, exist_ok=True); (DST / "labels" / split).mkdir(parents=True, exist_ok=True)
        nvis, kept = [], 0
        with Pool(a.workers) as pool:                             # label generation is CPU-bound: one process per core
            kps = pool.map(label_of, imgs, chunksize=16)
        for p, kp in zip(imgs, kps):
            if kp is None: continue
            v = int((kp[:, 2] > 0).sum()); nvis.append(v)
            if v < 4: continue                                    # too few points to calibrate from: skip as a training image
            dst = DST / "images" / split / p.name
            if not dst.exists():
                try: os.link(p, dst)                              # hard link, no copy
                except OSError: import shutil; shutil.copy2(p, dst)
            kpn = kp.copy(); kpn[:, 0] /= W; kpn[:, 1] /= H
            (DST / "labels" / split / f"{p.stem}.txt").write_text("0 0.5 0.5 1 1 " + " ".join(f"{x:.6f} {y:.6f} {int(c)}" for x, y, c in kpn) + "\n")
            kept += 1
        print(f"{split}: {len(imgs)} images, kept {kept} with >= 4 keypoints; visible keypoints per image median {np.median(nvis):.0f}", flush=True)
    flip = list(range(NK))                                        # no horizontal-flip pairs defined: flipping is disabled in training
    (DST / "data.yaml").write_text(f"path: {DST.as_posix()}\ntrain: images/train\nval: images/valid\ntest: images/test\n"
                                   f"nc: 1\nnames: [pitch]\nkpt_shape: [{NK}, 3]\nflip_idx: {flip}\n")


if __name__ == "__main__":
    main()
