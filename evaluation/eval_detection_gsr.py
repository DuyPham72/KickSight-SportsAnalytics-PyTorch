"""Upstream detection metrics on SoccerNet-GSR valid (data the detector never saw).

One frame per second from every clip, same settings as stage 1 (imgsz 1280).
  people (player + goalkeeper + referee, class-agnostic): match = IoU >= 0.5
  ball: match = predicted centre within one ball size of the GT centre
Reports AP and precision/recall at the pipeline's operating confidence (0.3).

  python -m evaluation.eval_detection_gsr            -> outputs/gsr/detection.json
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
from ultralytics import YOLO

from kicksight.paths import DETECTOR, GSR, GSR_OUT, ROOT
GSR = GSR
OUT = GSR_OUT


def iou(b, B):
    x1 = np.maximum(b[0], B[:, 0]); y1 = np.maximum(b[1], B[:, 1])
    x2 = np.minimum(b[2], B[:, 2]); y2 = np.minimum(b[3], B[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    return inter / ((b[2] - b[0]) * (b[3] - b[1]) + (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1]) - inter + 1e-9)


def ball_hit(b, B):
    """1 where the predicted centre is within one GT ball size, else 0"""
    c = np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]); C = np.c_[(B[:, 0] + B[:, 2]) / 2, (B[:, 1] + B[:, 3]) / 2]
    size = np.maximum(B[:, 2] - B[:, 0], B[:, 3] - B[:, 1])
    return (np.linalg.norm(C - c, axis=1) <= size).astype(float)


def match(pred, conf, gt, score, thr):
    """greedy, most confident first -> hit flag per prediction (in the given order)"""
    used = np.zeros(len(gt), bool); hit = np.zeros(len(pred), bool)
    for i in np.argsort(-conf):
        if not len(gt): break
        s = score(pred[i], gt); s[used] = -1; j = int(s.argmax())
        if s[j] >= thr: used[j] = True; hit[i] = True
    return hit


def summarise(conf, hit, n_gt, op=0.3):
    o = np.argsort(-conf); tp = np.cumsum(hit[o]); fp = np.cumsum(~hit[o])
    rec = tp / max(n_gt, 1); prec = tp / np.maximum(tp + fp, 1)
    env = np.maximum.accumulate(prec[::-1])[::-1]                    # all-point interpolated AP
    ap = float(np.sum(np.diff(np.r_[0, rec]) * env))
    m = conf >= op; t = int(hit[m].sum())
    return {"gt": int(n_gt), "AP": round(100 * ap, 1), "precision@0.3": round(t / max(int(m.sum()), 1), 3),
            "recall@0.3": round(t / max(n_gt, 1), 3), "recall@0.05": round(int(hit.sum()) / max(n_gt, 1), 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, default=DETECTOR)
    ap.add_argument("--every", type=int, default=25); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--imgsz", type=int, default=1280); ap.add_argument("--json", default="detection.json")
    ap.add_argument("--coco", action="store_true", help="COCO-pretrained weights: person = class 0, sports ball = class 32")
    ap.add_argument("--temporal", action="store_true", help="input = grey frames [t-2, t, t+2] as channels (build_sn_det_temporal.py models)")
    args = ap.parse_args()
    model = YOLO(str(args.weights))
    import time, cv2; spent = n_img = 0
    acc = {k: [[], [], 0] for k in ("people", "ball")}                # conf, hit, n_gt
    by_size = []                                                       # failure analysis: (ball box height px, found at conf 0.05, found at conf 0.3)
    seqs = sorted(p for p in GSR.iterdir() if (p / "Labels-GameState.json").exists())
    for s in (seqs[:args.limit] if args.limit else seqs):
        d = json.load(open(s / "Labels-GameState.json"))
        gt = {}
        for a in d["annotations"]:
            b = a.get("bbox_image")
            if b and a.get("category_id") in (1, 2, 3, 4):
                gt.setdefault(a["image_id"], []).append((a["category_id"] == 4, b["x"], b["y"], b["x"] + b["w"], b["y"] + b["h"]))
        ims = [im for im in d["images"] if (int(Path(im["file_name"]).stem) - 1) % args.every == 0]
        paths = [str(s / "img1" / im["file_name"]) for im in ims]; t0 = time.time()
        if args.temporal:
            nmax = len(list((s / "img1").glob("*.jpg")))
            g_ = lambda k: cv2.imread(str(s / "img1" / f"{min(max(k, 1), nmax):06d}.jpg"), cv2.IMREAD_GRAYSCALE)
            paths = [np.dstack([g_(int(Path(p).stem) + d) for d in (-2, 0, 2)]) for p in paths]
        res = [(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy())
               for r in model.predict(paths, imgsz=args.imgsz, conf=0.05, half=True, verbose=False, batch=4)]
        spent += time.time() - t0; n_img += len(paths)
        for im, (xy, cf, cl) in zip(ims, res):
            g = np.array(gt.get(im["image_id"], []), float).reshape(-1, 5)
            if args.coco: k_ = (cl == 0) | (cl == 32); xy, cf, cl = xy[k_], cf[k_], np.where(cl[k_] == 32, 0, 2)
            for k, pm, gm, fn, thr in (("people", cl != 0, g[:, 0] == 0, iou, 0.5), ("ball", cl == 0, g[:, 0] == 1, ball_hit, 1.0)):
                acc[k][0].append(cf[pm]); acc[k][1].append(match(xy[pm], cf[pm], g[gm, 1:], fn, thr)); acc[k][2] += int(gm.sum())
            bp = cl == 0
            for gb in g[g[:, 0] == 1, 1:]:
                hit = [ball_hit(p, gb[None])[0] >= 1.0 for p in xy[bp]] if bp.any() else []
                by_size.append((gb[3] - gb[1], any(hit), any(h and c >= 0.3 for h, c in zip(hit, cf[bp]))))
    out = {k: summarise(np.concatenate(c), np.concatenate(h), n) for k, (c, h, n) in acc.items()}
    bs = np.array(by_size, float).reshape(-1, 3); edges = [0, 8, 12, 16, 24, 40, 2000]
    out["ball_recall_by_height_px"] = {f"{a}-{b}": dict(n=int(((bs[:, 0] >= a) & (bs[:, 0] < b)).sum()),
                                                     recall_005=round(float(bs[(bs[:, 0] >= a) & (bs[:, 0] < b), 1].mean()), 3) if ((bs[:, 0] >= a) & (bs[:, 0] < b)).any() else None,
                                                     recall_03=round(float(bs[(bs[:, 0] >= a) & (bs[:, 0] < b), 2].mean()), 3) if ((bs[:, 0] >= a) & (bs[:, 0] < b)).any() else None)
                                       for a, b in zip(edges[:-1], edges[1:])}
    out["images_per_s_incl_decode"] = round(n_img / spent, 1)
    print(json.dumps(out, indent=2))
    OUT.mkdir(exist_ok=True); json.dump(out, open(OUT / args.json, "w"), indent=2)


if __name__ == "__main__":
    main()
