"""Who is who, on SoccerNet-GSR valid (labelled role and team per box, data the detector never saw).

Every 5th frame of each 30 s clip, detector at conf 0.3, imgsz 1280 (as stage 1); predictions matched to labels at IoU >= 0.5.
  role:  labelled player / goalkeeper / referee vs predicted class, and ball recall (centre within one ball size)
  team:  the export's split (export_results.kit_feature + 2-means per clip) on matched outfield players, scored
         against the labelled left/right team up to a swap of the two clusters; per box and with a majority vote per
         labelled track (what a tracker's IDs give when they hold); goalkeepers by nearest team centroid in the image
  python -m evaluation.eval_roles_gsr   -> outputs/gsr/roles.json
"""
import json, sys
from pathlib import Path
import cv2, numpy as np
from sklearn.cluster import KMeans
from ultralytics import YOLO

from kicksight.paths import DETECTOR, GSR, GSR_OUT, ROOT
from evaluation.eval_detection_gsr import GSR, iou, ball_hit
from kicksight.export_results import kit_feature

ROLES = {"player": 2, "goalkeeper": 1, "referee": 3}          # detector classes; 0 = ball


def main(every=5):
    model = YOLO(str(DETECTOR))
    conf_m = np.zeros((3, 4), int)                              # labelled role x predicted (player, goalkeeper, referee, missed)
    ball_n = ball_hit_n = 0; clips = []; conf_v = np.zeros((3, 3), int)
    for s in sorted(p for p in GSR.iterdir() if (p / "Labels-GameState.json").exists()):
        d = json.load(open(s / "Labels-GameState.json"))
        lab = {}
        for a in d["annotations"]:
            b = a.get("bbox_image")
            if b and a.get("category_id") in (1, 2, 3, 4):
                at = a.get("attributes") or {}
                bp = a.get("bbox_pitch") or {}
                lab.setdefault(a["image_id"], []).append((at.get("role"), at.get("team"), a["track_id"], b["x"], b["y"], b["x"] + b["w"], b["y"] + b["h"],
                                                          bp.get("x_bottom_middle", np.nan)))
        feats, team_gt, tids, gk, pxs, cls_seen = [], [], [], [], [], []   # gk: (frame key, foot x, foot y, team, pitch x, track)
        frame_feet = {}
        for im in d["images"]:
            if (int(Path(im["file_name"]).stem) - 1) % every or im["image_id"] not in lab: continue
            img = cv2.imread(str(s / "img1" / im["file_name"]))
            r = model.predict(img, imgsz=1280, conf=0.3, verbose=False)[0]
            P = r.boxes.xyxy.cpu().numpy(); C = r.boxes.cls.cpu().numpy().astype(int)
            G = lab[im["image_id"]]
            pb = P[C == 0]
            for g in (g for g in G if g[0] == "ball"):          # any predicted ball centre within one labelled ball size
                B = np.array([g[3:7]], float); ball_n += 1
                ball_hit_n += int(any(ball_hit(p, B)[0] for p in pb))
            pi = np.flatnonzero(C != 0); used = set()
            for g in sorted((g for g in G if g[0] in ROLES), key=lambda g: -(g[6] - g[4])):
                cand = [j for j in pi if j not in used]
                if not cand: conf_m[list(ROLES).index(g[0]), 3] += 1; continue
                o = iou(np.array(g[3:7], float), P[cand]); k = int(o.argmax())
                if o[k] < 0.5: conf_m[list(ROLES).index(g[0]), 3] += 1; continue
                j = cand[k]; used.add(j); c = C[j]
                conf_m[list(ROLES).index(g[0]), {2: 0, 1: 1, 3: 2}[c]] += 1; cls_seen.append((g[2], list(ROLES).index(g[0]), {2: 0, 1: 1, 3: 2}[c]))
                x1, y1, x2, y2 = P[j]
                if g[0] == "player" and c == 2 and g[1] in ("left", "right"):
                    f = kit_feature(img, x1, y1, x2, y2)
                    if f is not None:
                        feats.append(f); team_gt.append(g[1] == "right"); tids.append(g[2]); pxs.append(g[7])
                        frame_feet.setdefault(im["image_id"], []).append(((x1 + x2) / 2, y2, len(feats) - 1))
                if g[0] == "goalkeeper" and g[1] in ("left", "right"):
                    gk.append((im["image_id"], (x1 + x2) / 2, y2, g[1] == "right", g[7], g[2]))
        if len(feats) < 20: continue
        lab_k = KMeans(2, n_init=5, random_state=0).fit_predict(np.array(feats)); team_gt = np.array(team_gt); tids = np.array(tids)
        swap = (lab_k == team_gt).mean() < 0.5; pred = lab_k.astype(bool) ^ swap
        vote = np.array([np.bincount(pred[tids == t].astype(int), minlength=2).argmax() for t in tids]).astype(bool)
        gk_ok = gk_n = 0
        for fk, x, y, t, _, _ in gk:
            ff = frame_feet.get(fk, [])
            cen = [np.mean([(a, b) for a, b, i in ff if pred[i] == k], 0) if any(pred[i] == k for _, _, i in ff) else None for k in (False, True)]
            if cen[0] is None or cen[1] is None: continue
            p = np.linalg.norm(np.r_[x, y] - cen[1]) < np.linalg.norm(np.r_[x, y] - cen[0]); gk_n += 1; gk_ok += int(p == t)
        # fix 1: keeper team by pitch side. The cluster with the lower mean pitch x defends the left goal; a keeper's
        # side is the median x of his track (labelled pitch positions stand in for our homography, 0.47 m median apart)
        pxs = np.array(pxs); mx = [np.nanmean(pxs[pred == k]) for k in (False, True)]; left_is_true = mx[1] < mx[0]
        side_ok = side_n = 0
        for tr in {g[5] for g in gk}:
            xs = [g[4] for g in gk if g[5] == tr]; n = len(xs); xm = np.nanmedian(xs)
            p = (xm < 0) == left_is_true                           # predicted cluster True?
            side_n += n; side_ok += sum(int(p == g[3]) for g in gk if g[5] == tr)
        # fix 2: class by majority vote per track (labelled track ids stand in for the tracker's ids)
        for tr in {c[0] for c in cls_seen}:
            v = [c for c in cls_seen if c[0] == tr]; m = np.bincount([c[2] for c in v], minlength=3).argmax()
            for c in v: conf_v[c[1], m] += 1
        clips.append(dict(clip=s.name, boxes=len(feats), per_box=round(float((pred == team_gt).mean()), 3), gk_side=side_n, gk_side_ok=side_ok,
                          per_track=round(float((vote == team_gt).mean()), 3), gk=gk_n, gk_ok=gk_ok))
        print(clips[-1], flush=True)
    pb = np.array([c["per_box"] for c in clips]); pt = np.array([c["per_track"] for c in clips])
    w = np.array([c["boxes"] for c in clips])
    out = dict(
        role_confusion={"rows": list(ROLES), "cols": ["pred player", "pred goalkeeper", "pred referee", "missed"], "counts": conf_m.tolist()},
        role_accuracy_track_vote={r: round(conf_v[i, i] / max(conf_v[i].sum(), 1), 3) for i, r in enumerate(ROLES)}, role_confusion_track_vote=conf_v.tolist(),
        role_accuracy_of_matched={r: round(conf_m[i, i] / max(conf_m[i, :3].sum(), 1), 3) for i, r in enumerate(ROLES)},
        ball=dict(labelled=ball_n, found=ball_hit_n, recall=round(ball_hit_n / max(ball_n, 1), 3)),
        team=dict(clips=len(clips), boxes=int(w.sum()), per_box_weighted=round(float((pb * w).sum() / w.sum()), 3),
                  per_track_weighted=round(float((pt * w).sum() / w.sum()), 3), clips_per_track_ge_0_9=int((pt >= 0.9).sum()),
                  clips_per_track_lt_0_7=[c["clip"] for c in clips if c["per_track"] < 0.7],
                  goalkeeper_pitch_side=round(sum(c["gk_side_ok"] for c in clips) / max(sum(c["gk_side"] for c in clips), 1), 3),
                  goalkeeper=round(sum(c["gk_ok"] for c in clips) / max(sum(c["gk"] for c in clips), 1), 3)),
        clips=clips)
    (GSR_OUT).mkdir(exist_ok=True); (GSR_OUT / "roles.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "clips"}, indent=1))


if __name__ == "__main__":
    main()
