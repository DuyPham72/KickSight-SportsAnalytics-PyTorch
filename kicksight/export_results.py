"""Export the final system's output on the test games so it can be inspected by eye.

Per game, into exports/<game>/:
  results_spotting.json   predictions in SoccerNet format (PASS / SHOT / GOAL)
  events.csv              every prediction and every labelled event: time, class, score, hit / false alarm / missed
  clip.mp4                3-minute overlay from the cached detections: team-coloured ellipses under the players
                          (referee yellow), ball, minimap, prediction banners
                          (green = matches a label within 1 s, red = false alarm, yellow = labelled event we missed)
  pitch.mp4, pitch.gif    with --pitch-only: the same clip without broadcast pixels: camera view (pitch model through H,
                          landmarks, players) beside the top-down pitch; this is what demo/ shows, since SoccerNet
                          video may not be published
No detector or calibration network runs here; only the small action models.

  python -m kicksight.export_results
  python -m kicksight.export_results --pitch-only --clip-sec 30
  python -m kicksight.export_results --broadcast --clip-sec 30 --games "2019-10-01 - Reading - Fulham"
                          broadcast.mp4, broadcast.gif: the pitch-only layout drawn on the broadcast frame
                          (demo/ has one 30 s clip of this, published with SoccerNet's permission)
"""
from __future__ import annotations
import argparse, csv, json, subprocess, shutil, sys
from pathlib import Path
import cv2, numpy as np, pandas as pd, torch

from kicksight.paths import ACTIONS, CALIB, EXPORTS, ROOT, SNBAS, TRACKS
from kicksight.actions import features as D
from kicksight.actions.model import ActionHead
from kicksight.actions import evaluate as E
CKPTS = [f"fold_{i}" for i in range(5)]       # the five action models (weights/action_head/fold_<i>)
TEST = ["2019-10-01 - Reading - Fulham", "2019-10-01 - Stoke City - Huddersfield Town"]
NAMES = ["PASS", "SHOT", "GOAL"]
GREEN, RED, YELLOW, WHITE = (80, 220, 80), (60, 60, 235), (40, 220, 240), (255, 255, 255)


def tc(f): return f"{int(f / 25) // 60:02d}:{int(f / 25) % 60:02d}.{int(f % 25 * 4):02d}"


LM = (255, 220, 0)                                                      # cyan: keypoint landmarks (pitch model on broadcast)
TEAM = [(147, 20, 255), (255, 191, 0), (71, 99, 255), (0, 215, 255)]    # team A, team B, unknown, referee (same palette as outputs/demo)


def kit_feature(im, x1, y1, x2, y2):
    """Hue/saturation histogram of the shirt area, grass pixels ignored."""
    w, h = x2 - x1, y2 - y1
    c = im[max(0, int(y1 + 0.15 * h)):int(y1 + 0.55 * h), max(0, int(x1 + 0.25 * w)):int(x1 + 0.75 * w)]
    if c.size < 30: return None
    hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    hsv = hsv[~((hsv[:, 0] > 35) & (hsv[:, 0] < 85) & (hsv[:, 1] > 60))]
    if len(hsv) < 10: return None
    col = hsv[hsv[:, 1] >= 50]                                    # coloured pixels by hue, the rest by brightness
    hist = np.r_[np.bincount(col[:, 0] // 15, minlength=12), np.bincount(hsv[hsv[:, 1] < 50][:, 2] // 64, minlength=4)].astype(np.float32)
    return hist / hist.sum()


def team_of_tracks(video, t, f0, f1, every=5):
    """track_id -> team 0/1. Shortcut: colour-histogram k-means on this clip only, majority vote per track;
    fails when the two kits share a hue."""
    from sklearn.cluster import KMeans
    by = {int(f): d for f, d in t[t.class_id == 2].groupby("frame")}
    cap = cv2.VideoCapture(str(video)); cap.set(cv2.CAP_PROP_POS_FRAMES, f0); feats, tids = [], []
    for f in range(f0, f1):
        if not cap.grab(): break
        if (f - f0) % every or f not in by: continue
        im = cap.retrieve()[1]
        for r in by[f].itertuples():
            k = kit_feature(im, r.x1, r.y1, r.x2, r.y2)
            if k is not None: feats.append(k); tids.append(int(r.track_id))
    cap.release()
    if len(feats) < 20: return {}
    lab = KMeans(2, n_init=5, random_state=0).fit_predict(np.array(feats)); tids = np.array(tids)
    return {tid: int(np.bincount(lab[tids == tid], minlength=2).argmax()) for tid in np.unique(tids)}


def vote_class(t):
    """One class per track, its majority over the clip: a player flickers to 'referee' on about 5% of single frames
    (eval_roles_gsr.py). Boxes without a track keep their own class."""
    t = t.copy(); v = t.track_id >= 0
    t.loc[v, "class_id"] = t[v].groupby("track_id").class_id.transform(lambda c: c.value_counts().idxmax())
    return t


def keeper_teams(t, team, Hs, Hv, hf0):
    """track_id -> team for goalkeepers. A keeper stays at his own goal: the team with the lower mean pitch x defends
    the left goal, and each keeper track joins the team on its side (median pitch x of the track). Keeper tracks never
    on a calibrated frame are left out (the caller falls back to the nearest team in the image)."""
    k = t.frame.values - hf0; ok = (k >= 0) & (k < len(Hv)); ok[ok] = Hv[k[ok]]
    s = t[ok]
    if not len(s): return {}
    x = D._project(Hs[s.frame.values - hf0].astype(np.float64), np.c_[(s.x1 + s.x2) / 2, s.y2])[:, 0]
    tm = s.track_id.map(team).values; c = s.class_id.values
    mx = [x[(c == 2) & (tm == j)].mean() if ((c == 2) & (tm == j)).any() else np.nan for j in (0, 1)]
    if np.isnan(mx).any(): return {}
    left = int(mx[1] < mx[0])
    g = pd.Series(x[c == 1]).groupby(s.track_id.values[c == 1]).median()
    return {int(tid): left if xm < 0 else 1 - left for tid, xm in g.items()}


def minimap(xy, teams, ball, valid, w=320):
    h = int(w * D.PH / D.PW); m = np.full((h, w, 3), (50, 120, 50), np.uint8)
    def px(x, y): return int((x / D.PW + 0.5) * (w - 1)), int((y / D.PH + 0.5) * (h - 1))
    for a, b in (((-52.5, -34), (52.5, 34)), ((-52.5, -20.16), (-36, 20.16)), ((36, -20.16), (52.5, 20.16))):
        cv2.rectangle(m, px(*a), px(*b), WHITE, 1)
    cv2.line(m, px(0, -34), px(0, 34), WHITE, 1); cv2.circle(m, px(0, 0), int(9.15 / D.PW * w), WHITE, 1)
    if not valid:
        cv2.putText(m, "no calibration", (w // 2 - 62, h // 2 + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1, cv2.LINE_AA)
        return m
    for (x, y), tm in zip(xy, teams):
        if abs(x) < 58 and abs(y) < 39: cv2.circle(m, px(x, y), 7, TEAM[tm], -1, cv2.LINE_AA); cv2.circle(m, px(x, y), 7, (0, 0, 0), 1, cv2.LINE_AA)
    if ball is not None and abs(ball[0]) < 58 and abs(ball[1]) < 39: cv2.circle(m, px(*ball), 5, WHITE, -1, cv2.LINE_AA); cv2.circle(m, px(*ball), 5, (0, 0, 0), 1, cv2.LINE_AA)
    return m


def pitch_lines(n=40):
    """Pitch markings (metres, centre origin) as densified polylines, so they bend correctly through a homography."""
    L, W = D.PW / 2, D.PH / 2
    seg = [[(-L, -W), (L, -W)], [(L, -W), (L, W)], [(L, W), (-L, W)], [(-L, W), (-L, -W)], [(0, -W), (0, W)]]
    for s in (-1, 1):
        seg += [[(s * L, -20.16), (s * 36, -20.16), (s * 36, 20.16), (s * L, 20.16)],
                [(s * L, -9.16), (s * 47, -9.16), (s * 47, 9.16), (s * L, 9.16)]]
        a = np.arccos(5.5 / 9.15); t = np.linspace(-a, a, n) + (np.pi if s > 0 else 0)   # penalty arc outside the box
        seg.append(list(zip(s * 41.5 + 9.15 * np.cos(t), 9.15 * np.sin(t))))
    t = np.linspace(0, 2 * np.pi, 2 * n); seg.append(list(zip(9.15 * np.cos(t), 9.15 * np.sin(t))))
    out = []
    for poly in seg:
        q = np.array(poly, float); d = [q[0]]
        for a_, b_ in zip(q[:-1], q[1:]): d += list(np.linspace(a_, b_, 12)[1:])
        out.append(np.array(d))
    return out


LINES = pitch_lines()


def image_polylines(H, wh=(1280, 720)):
    """The pitch markings drawn back into the image through H^-1 (native pixels), cut where they pass behind the camera."""
    G = np.linalg.inv(H); c = H @ [wh[0] / 2, wh[1] / 2, 1.0]; sgn = np.sign((G @ (c / c[2]))[2])
    runs = []
    for line in LINES:
        q = np.c_[line, np.ones(len(line))] @ G.T; ok = q[:, 2] * sgn > 1e-9
        xy = q[:, :2] / np.where(ok, q[:, 2], 1)[:, None]; ok &= (np.abs(xy) < 4000).all(1)
        run = []
        for v, pt in zip(ok, xy):
            if v: run.append(pt)
            elif run: runs.append(np.array(run)); run = []
        if run: runs.append(np.array(run))
    return [r for r in runs if len(r) > 1]


def camera_view(H, feet, teams, ball, landmarks, scale=0.5, frame=None):
    """The camera's view: pitch model through H, keypoint landmarks, players and ball where they stand. Drawn on the
    broadcast frame when one is given, otherwise on plain green (no broadcast pixels)."""
    size = (int(1280 * scale), int(720 * scale))
    im = cv2.resize(frame, size, interpolation=cv2.INTER_AREA) if frame is not None else np.full((size[1], size[0], 3), (46, 84, 52), np.uint8)
    if H is None:
        cv2.putText(im, "no calibration (close-up or replay)", (im.shape[1] // 2 - 150, im.shape[0] // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 1, cv2.LINE_AA)
    else:
        for r in image_polylines(H): cv2.polylines(im, [np.int32(r * scale)], False, (230, 230, 230) if frame is None else LM, 1, cv2.LINE_AA)
    lm = LM if frame is None else WHITE                              # on the broadcast frame the model lines are cyan, landmarks white
    for x, y in landmarks: cv2.drawMarker(im, (int(x * scale), int(y * scale)), lm, cv2.MARKER_CROSS, 11, 2, cv2.LINE_AA)
    if frame is not None: return im                                  # players and ball are already ringed on the frame
    for (x, y), tm in zip(feet, teams):
        cv2.circle(im, (int(x * scale), int(y * scale)), 6, TEAM[tm], -1, cv2.LINE_AA); cv2.circle(im, (int(x * scale), int(y * scale)), 6, (0, 0, 0), 1, cv2.LINE_AA)
    if ball is not None: cv2.circle(im, (int(ball[0] * scale), int(ball[1] * scale)), 4, WHITE, -1, cv2.LINE_AA)
    return im


def render(g, rows, f0, f1, video, tracks_dir, dense_h, out, pitch_only=False, broadcast=False):
    t = pd.read_csv(tracks_dir / "tracks.csv"); t = t[(t.frame >= f0) & (t.frame < f1) & t.class_id.isin([1, 2, 3])]
    t = vote_class(t); team = team_of_tracks(video, t, f0, f1)
    boxes = {int(f): d[["class_id", "x1", "y1", "x2", "y2", "track_id"]].values for f, d in t.groupby("frame")}
    b = pd.read_csv(tracks_dir / "ball.csv")
    b = b[D.select_ball_track(b.frame.values, np.c_[(b.x1 + b.x2) / 2, (b.y1 + b.y2) / 2], b.conf.values)]
    ball = {int(r.frame): ((r.x1 + r.x2) / 2, (r.y1 + r.y2) / 2) for r in b.itertuples()}
    dh = np.load(dense_h); hf0 = int(dh["f0"]); Hs, Hv = dh["H"], dh["valid"]
    team.update(keeper_teams(t, team, Hs, Hv, hf0))
    banners = [r for r in rows if f0 - 40 <= r["frame"] < f1]
    ema = {}                                                     # track id (or "ball") -> (smoothed pitch xy, last frame)
    def smooth(key, xy, f, alpha=0.3, reset_m=4.0):
        """The dots are box bottoms and wobble frame to frame: exponential smoothing per track, reset on a gap or a jump."""
        old = ema.get(key)
        if old is not None and f - old[1] <= 5 and np.linalg.norm(xy - old[0]) < reset_m: xy = old[0] + alpha * (xy - old[0])
        ema[key] = (xy, f); return xy
    cap = cv2.VideoCapture(str(video)); cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    PW = 556; size = (640 + 12 + PW, 40 + 26 + 360) if pitch_only else (1280, 720)   # pitch-only: camera view | pitch
    kp = np.load(dense_h.parent / "vit_raw.npz") if pitch_only and (dense_h.parent / "vit_raw.npz").exists() else None
    def landmarks(f):                                            # keypoints are found every 5th frame: nearest one within 2
        if kp is None: return np.zeros((0, 2))
        i = int(np.clip(np.searchsorted(kp["frames"], f), 0, len(kp["frames"]) - 1))
        i = min((i, max(i - 1, 0)), key=lambda j: abs(int(kp["frames"][j]) - f))
        return kp["kp_xyp"][kp["kp_i"] == i][:, :2] if abs(int(kp["frames"][i]) - f) <= 2 else np.zeros((0, 2))
    tmp = out.with_suffix(".tmp.mp4"); vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), 25, size)
    for f in range(f0, f1):
        ok, im = cap.read()
        if not ok: break
        bx = boxes.get(f, np.zeros((0, 6)))
        feet = np.c_[(bx[:, 1] + bx[:, 3]) / 2, bx[:, 4]]
        tm = np.array([3 if c == 3 else team.get(int(tid), 2 if c == 2 else -1) for c, tid in zip(bx[:, 0], bx[:, 5])], int)
        cen = [feet[tm == k].mean(0) if (tm == k).any() else None for k in (0, 1)]
        for i in np.flatnonzero(tm == -1):                       # keeper with no calibrated frame: nearest team centroid
            tm[i] = 2 if cen[0] is None or cen[1] is None else int(np.linalg.norm(feet[i] - cen[1]) < np.linalg.norm(feet[i] - cen[0]))
        for (x, y), k, w in zip(feet, tm, bx[:, 3] - bx[:, 1]):
            rx = int(np.clip(0.45 * w, 22, 140))                 # grows with the box, so a close-up stride is still covered
            cv2.ellipse(im, (int(x), int(y)), (rx, max(8, int(0.3 * rx))), 0, 0, 360, TEAM[k], 2 if rx < 40 else 3, cv2.LINE_AA)
        if f in ball:
            cv2.circle(im, (int(ball[f][0]), int(ball[f][1])), 8, (0, 215, 255), 2, cv2.LINE_AA)
        k = f - hf0; valid = 0 <= k < len(Hv) and bool(Hv[k])
        xy, bm = np.zeros((0, 2)), None
        if valid:
            H = Hs[k].astype(np.float64)
            xy = D._project(np.repeat(H[None], len(feet), 0), feet) if len(feet) else xy
            xy = np.array([smooth(int(tid), q, f) if tid >= 0 else q for q, tid in zip(xy, bx[:, 5])]).reshape(-1, 2)
            if f in ball: bm = smooth("ball", D._project(H[None], np.array([ball[f]]))[0], f, alpha=0.5, reset_m=8.0)
        if pitch_only:                                           # camera view (plain or on the broadcast frame) | top-down pitch
            cam = camera_view(Hs[k].astype(np.float64) if valid else None, feet, tm, ball.get(f), landmarks(f) if valid else [],
                              frame=im if broadcast else None)
            im = np.full((size[1], size[0], 3), 255, np.uint8); im[:40] = 0
            mm = minimap(xy, tm, bm, valid, w=PW); im[66:66 + 360, :640] = cam; im[66:66 + mm.shape[0], 652:652 + PW] = mm
            for x, txt in ((4, "Broadcast: pitch model through H, landmarks, players" if broadcast else "Camera view: pitch model through H, landmarks, players"), (656, "Same moment on the pitch (metres)")):
                cv2.putText(im, txt, (x, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (60, 60, 60), 1, cv2.LINE_AA)
            cv2.drawMarker(im, (812, 18), WHITE if broadcast else LM, cv2.MARKER_CROSS, 11, 2, cv2.LINE_AA)       # key: landmark, referee, ball
            cv2.circle(im, (930, 18), 6, TEAM[3], -1, cv2.LINE_AA); cv2.circle(im, (1036, 18), 4, WHITE, -1, cv2.LINE_AA)
            for x, txt in ((824, "landmark"), (942, "referee"), (1046, "ball")):
                cv2.putText(im, txt, (x, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1, cv2.LINE_AA)
        else:
            mm = minimap(xy, tm, bm, valid); roi = im[10:10 + mm.shape[0], 1280 - 10 - mm.shape[1]:1270]
            cv2.addWeighted(mm, 0.5, roi, 0.5, 0, dst=roi)            # 50% transparent
        cv2.rectangle(im, (0, 0), (430, 34), (0, 0, 0), -1)
        cv2.putText(im, f"{tc(f)}  green=correct red=false alarm yellow=missed", (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1, cv2.LINE_AA)
        y = 102 if pitch_only else 70
        for r in banners:
            if 0 <= f - r["frame"] < 40:
                col = {"hit": GREEN, "false alarm": RED, "missed": YELLOW}[r["result"]]
                txt = f"{r['class']} {r['score']:.2f}" if r["result"] != "missed" else f"missed {r['class']}"
                cv2.rectangle(im, (8, y - 26), (20 + 17 * len(txt), y + 8), (0, 0, 0), -1)
                cv2.putText(im, txt, (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, 2, cv2.LINE_AA); y += 40
        vw.write(im)
    vw.release(); cap.release()
    if shutil.which("ffmpeg"):                                   # H.264 plays everywhere and is ~5x smaller
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp), "-c:v", "libx264", "-crf", "24", "-pix_fmt", "yuv420p", str(out)], check=True)
        tmp.unlink()
        if pitch_only:                                           # GIF for the README (8 fps, 256-colour palette)
            vf = ("fps=6,scale=900:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96:stats_mode=diff[p];"   # real frames: ~8 MB
                  "[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle") if broadcast else "fps=8,split[a][b];[a]palettegen[p];[b][p]paletteuse"
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(out), "-vf", vf, str(out.with_suffix(".gif"))], check=True)
    else:
        tmp.replace(out)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--clip-sec", type=int, default=180); ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", type=Path, default=EXPORTS)
    ap.add_argument("--pitch-only", action="store_true", help="draw the clip without broadcast pixels: camera view + top-down pitch (pitch.mp4 + pitch.gif)")
    ap.add_argument("--broadcast", action="store_true", help="like --pitch-only, but the camera view is drawn on the broadcast frame (broadcast.mp4 + broadcast.gif)")
    ap.add_argument("--games", nargs="+", default=TEST, help="test games to export (default: both)")
    ap.add_argument("--minimap-dense", default=None, help="homography file used for the minimap only, e.g. dense_H_gate.npz (default: the same file the events come from, dense_H_vit_gate.npz)"); a = ap.parse_args()
    cfg = [r for r in json.load(open(ACTIONS / "snbas_eval.json"))["rows"] if r["postproc"] == "tuned on val"][0]["cfg"]
    models = []
    for n in CKPTS:
        ck = torch.load(ACTIONS / n / "best.pt", map_location=a.device, weights_only=False)
        m = ActionHead(num_fg_classes=3, **ck["arch"]).to(a.device); m.load_state_dict(ck["model"]); models.append(m.eval())
    ga = argparse.Namespace(tracks_root=TRACKS, calib_root=CALIB, dense_name="dense_H_vit_gate.npz")   # final system #12 (ViTPose-S)
    summary = []
    for name in a.games:
        g = E.load_game(name, "pitch", ga); od = a.out / name; od.mkdir(parents=True, exist_ok=True)
        p = np.mean([D.frame_probs(m, g, a.device) for m in models], 0); p[:, 2] = D.goal_rule_score(g.feats)
        rows, preds = [], []
        for c in range(3):
            pk = dict(D.pick_peaks(p[:, c], *cfg[c]))
            pr, hit, gt, used = D.match_flags(list(pk), [f for f, cc in g.events if cc == c])
            rows += [dict(frame=int(f), time=tc(f), **{"class": NAMES[c]}, score=round(float(pk[f]), 3), result="hit" if h else "false alarm") for f, h in zip(pr, hit)]
            rows += [dict(frame=int(f), time=tc(f), **{"class": NAMES[c]}, score=0.0, result="missed") for f, u in zip(gt, used) if not u]
            preds += [{"gameTime": f"1 - {int(f / 25) // 60:02d}:{int(f / 25) % 60:02d}", "label": NAMES[c], "position": str(int(f * 40)),
                       "half": "1", "confidence": float(s)} for f, s in pk.items()]
            tp, fp, fn = sum(hit), len(hit) - sum(hit), len(used) - sum(used)
            summary.append((name, NAMES[c], tp, fp, fn, D.prf(tp, fp, fn)[2]))
        rows.sort(key=lambda r: r["frame"])
        json.dump({"predictions": sorted(preds, key=lambda r: int(r["position"]))}, open(od / "results_spotting.json", "w"), indent=1)
        with open(od / "events.csv", "w", newline="") as fp:
            w = csv.DictWriter(fp, fieldnames=["time", "frame", "class", "score", "result"]); w.writeheader(); w.writerows(rows)
        goal = [r["frame"] for r in rows if r["class"] == "GOAL" and r["result"] == "hit"]
        f0 = max(0, (goal[0] if goal else g.num_frames // 3) - int(a.clip_sec * 25 * 2 / 3)); f1 = min(g.num_frames, f0 + a.clip_sec * 25)
        render(g, rows, f0, f1, E.SNBAS / name / "720p.mp4", ga.tracks_root / name, ga.calib_root / name / (a.minimap_dense or ga.dense_name),
               od / ("broadcast.mp4" if a.broadcast else "pitch.mp4" if a.pitch_only else "clip.mp4"),
               pitch_only=a.pitch_only or a.broadcast, broadcast=a.broadcast)
        print(f"{name}: clip {tc(f0)}-{tc(f1)} -> {od}", flush=True)
    with open(a.out / "summary.md", "w") as fp:
        fp.write("# Final system on the test games\n\n| game | class | found | false alarms | missed | F1 |\n|---|---|---|---|---|---|\n")
        for n, c, tp, fp_, fn, f1 in summary: fp.write(f"| {n[13:]} | {c} | {tp} | {fp_} | {fn} | {f1:.3f} |\n")
    print(open(a.out / "summary.md").read())


if __name__ == "__main__":
    main()
