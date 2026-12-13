"""Stage-2 data, schema v2. One feature builder for both domains.

Differences from the v1 builders (features_pitch / features_calibrated):
  * absolute, contiguous timeline: row k is video frame k; frames without usable
    geometry are kept and flagged in `support` instead of being dropped
  * ball gaps are linearly interpolated over at most 25 absolute frames
  * velocities are central differences of median-smoothed positions (per second)
  * players are ordered nearest-to-ball first
  * bounding-box size features are zeroed: they are not comparable between the
    panoramic training footage and broadcast footage
  * labels follow the proposal: pass = PASS/HIGH PASS/CROSS/THROW IN,
    kick = SHOT, goal = GOAL
"""
from __future__ import annotations
import json
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

SCHEMA_VERSION = 3   # 3: ball-track selection + ball speed clipped at 40 m/s
FG_CLASSES = ["pass", "kick", "goal"]
LABEL_MAP = {"PASS": 0, "HIGH PASS": 0, "CROSS": 0, "THROW IN": 0, "SHOT": 1, "GOAL": 2}
OFFICIAL_NAME = {"pass": "PASS", "kick": "SHOT", "goal": "GOAL"}
MAX_PLAYERS, PLAYER_DIM, BALL_DIM, PITCH_DIM = 24, 9, 6, 4
PW, PH, FPS = 105.0, 68.0, 25.0
MAX_BALL_SPEED = 40.0   # m/s


def load_events(labels_json, num_frames, fps=FPS):
    """-> sorted list of (frame, class_idx) under the proposal's 3-class mapping."""
    ev = []
    for a in json.load(open(labels_json, encoding="utf-8"))["annotations"]:
        c = LABEL_MAP.get(a["label"].upper())
        if c is None:
            continue
        f = int(a["frame"]) if "frame" in a else int(round(int(a["position"]) * fps / 1000.0))
        if 0 <= f < num_frames:
            ev.append((f, c))
    return sorted(ev)


def _fill_short_gaps(v, max_gap):
    """Linear interpolation of NaN runs no longer than max_gap (interior only)."""
    ok = np.isfinite(v)
    if ok.sum() < 2:
        return v
    idx = np.arange(len(v)); good = idx[ok]
    j = np.searchsorted(good, idx)
    prev = good[np.clip(j - 1, 0, len(good) - 1)]; nxt = good[np.clip(j, 0, len(good) - 1)]
    fill = ~ok & (j > 0) & (j < len(good)) & (nxt - prev - 1 <= max_gap)
    out = v.copy(); out[fill] = np.interp(idx[fill], good, v[ok])
    return out


def _central_diff(v, lag):
    """Per-frame-index central difference; NaN where a neighbour is missing."""
    d = np.full_like(v, np.nan)
    d[lag:-lag] = (v[2 * lag:] - v[:-2 * lag]) / (2.0 * lag)
    return d


def build_features(num_frames, p_frame, p_tid, p_x, p_y, b_frame, b_x, b_y,
                   support=None, max_ball_gap=25, vel_lag=2):
    """Positions in pitch-centred metres. Returns the tensors the model consumes."""
    F = int(num_frames)
    support = np.ones(F, bool) if support is None else np.asarray(support, bool)

    # ---- ball ----
    bx = np.full(F, np.nan); by = np.full(F, np.nan)
    m = (b_frame >= 0) & (b_frame < F)
    m &= support[np.clip(b_frame, 0, F - 1)] & np.isfinite(b_x) & np.isfinite(b_y)
    bx[b_frame[m]] = b_x[m]; by[b_frame[m]] = b_y[m]
    bx = _fill_short_gaps(bx, max_ball_gap); by = _fill_short_gaps(by, max_ball_gap)
    bs = pd.DataFrame({"x": bx, "y": by}).rolling(5, center=True, min_periods=1).median()
    present = np.isfinite(bx)
    bx = np.where(present, bs.x.values, np.nan); by = np.where(present, bs.y.values, np.nan)
    bnx, bny = (bx + PW / 2) / PW, (by + PH / 2) / PH
    bvx = np.nan_to_num(_central_diff(bnx, vel_lag)) * FPS
    bvy = np.nan_to_num(_central_diff(bny, vel_lag)) * FPS
    k = np.minimum(1.0, MAX_BALL_SPEED / np.maximum(np.hypot(bvx * PW, bvy * PH), 1e-9))   # no ball is faster
    bvx, bvy = bvx * k, bvy * k
    ball_feat = np.zeros((F, BALL_DIM), np.float32)
    ball_feat[present] = np.c_[bnx, bny, np.full(F, 0.01), np.full(F, 0.01), bvx, bvy][present]

    # ---- players ----
    df = pd.DataFrame({"frame": np.asarray(p_frame, np.int64), "tid": np.asarray(p_tid, np.int64),
                       "x": np.asarray(p_x, np.float64), "y": np.asarray(p_y, np.float64)})
    df = df[(df.frame >= 0) & (df.frame < F) & np.isfinite(df.x) & np.isfinite(df.y)]
    df = df[support[df.frame.values]]
    df = df.drop_duplicates(["tid", "frame"]).sort_values(["tid", "frame"]).reset_index(drop=True)
    g = df.groupby("tid", sort=False)
    sm = g[["x", "y"]].rolling(5, center=True, min_periods=1).median().reset_index(level=0, drop=True)
    df["x"] = (sm.x.loc[df.index].values + PW / 2) / PW
    df["y"] = (sm.y.loc[df.index].values + PH / 2) / PH
    g = df.groupby("tid", sort=False)
    L = vel_lag
    contiguous = (g.frame.shift(-L) - g.frame.shift(L)) == 2 * L
    df["vx"] = np.where(contiguous, (g.x.shift(-L) - g.x.shift(L)) / (2.0 * L), 0.0) * FPS
    df["vy"] = np.where(contiguous, (g.y.shift(-L) - g.y.shift(L)) / (2.0 * L), 0.0) * FPS
    fb = df.frame.values
    hasb = present[fb]
    df["ox"] = np.where(hasb, df.x.values - np.nan_to_num(bnx[fb]), 0.0)
    df["oy"] = np.where(hasb, df.y.values - np.nan_to_num(bny[fb]), 0.0)
    df["dist"] = np.hypot(df.ox, df.oy)
    df["rank_key"] = np.where(hasb, df.dist, 1e3 + (df.tid % 1000))
    df = df.sort_values(["frame", "rank_key"])
    df["slot"] = df.groupby("frame").cumcount()
    df = df[df.slot < MAX_PLAYERS]
    player_feat = np.zeros((F, MAX_PLAYERS, PLAYER_DIM), np.float32)
    player_mask = np.zeros((F, MAX_PLAYERS), bool)
    z = np.zeros(len(df))
    player_feat[df.frame.values, df.slot.values] = np.c_[df.x, df.y, z, z, df.vx, df.vy, df.ox, df.oy, df.dist]
    player_mask[df.frame.values, df.slot.values] = True

    pitch_feat = np.zeros((F, PITCH_DIM), np.float32)
    pitch_feat[present] = np.c_[np.hypot(bnx, bny - 0.5), np.hypot(bnx - 1.0, bny - 0.5), bnx, bny][present]
    return {"player_feat": player_feat, "player_mask": player_mask, "ball_feat": ball_feat,
            "ball_mask": present.copy(), "pitch_feat": pitch_feat, "pitch_mask": present.copy(),
            "support": support}


# ---------- sources ----------
def soccertrack_source(half_dir):
    """outputs/soccertrack/<match>_<half>/ written by kicksight/actions/soccertrack.py"""
    s = np.load(Path(half_dir) / "src.npz")
    n = int(s["num_frames"])
    return dict(num_frames=n, p_frame=s["p_frame"], p_tid=s["p_tid"], p_x=s["p_x"], p_y=s["p_y"],
                b_frame=s["b_frame"], b_x=s["b_x"], b_y=s["b_y"], support=np.ones(n, bool))


def _project(H, pts):
    """H (n,3,3), pts (n,2) -> (n,2)"""
    q = np.einsum("nij,nj->ni", H, np.c_[pts, np.ones(len(pts))])
    return q[:, :2] / np.where(np.abs(q[:, 2:3]) < 1e-9, 1e-9, q[:, 2:3])


def select_ball_track(frame, xy, conf, max_gap=10, px_per_frame=60.0, slack=25.0, restart=1.5, min_len=5):
    """Pick at most one ball candidate per frame so that the path is physically
    continuous (longest-path DP over detections; score = sum of confidences).
    A jump the ball cannot make costs `restart`, so isolated false detections lose
    to the consistent chain. -> boolean keep mask over the input rows."""
    o = np.lexsort((-conf, frame)); f = frame[o]; xy_ = xy[o]; c = conf[o]; n = len(f)
    best = np.zeros(n); prev = np.full(n, -1); linked = np.zeros(n, bool)
    starts = np.searchsorted(f, f, side="left")               # first row of each row's frame
    pre_best, pre_arg = -np.inf, -1                            # best chain ending before the current frame
    run_best, run_arg, cur = -np.inf, -1, -1
    for j in range(n):
        if f[j] != cur:
            if run_best > pre_best: pre_best, pre_arg = run_best, run_arg
            cur = f[j]
        b, a, lk = 0.0, -1, False
        if pre_arg >= 0 and pre_best - restart > b: b, a = pre_best - restart, pre_arg
        lo = np.searchsorted(f, f[j] - max_gap, side="left"); hi = starts[j]
        if hi > lo:
            dt = f[j] - f[lo:hi]; d = np.hypot(*(xy_[lo:hi] - xy_[j]).T)
            sc = np.where(d <= px_per_frame * dt + slack, best[lo:hi] - 0.002 * d, -np.inf)
            k = int(np.argmax(sc))
            if sc[k] > b: b, a, lk = sc[k], lo + k, True
        best[j] = b + c[j]; prev[j] = a; linked[j] = lk
        if best[j] > run_best: run_best, run_arg = best[j], j
    keep = np.zeros(n, bool); j = int(np.argmax(best)); seg = []
    while j >= 0:
        seg.append(j)
        if not linked[j]:                                      # chain start: keep it only if long enough
            if len(seg) >= min_len: keep[seg] = True
            seg = []
        j = prev[j]
    out = np.zeros(n, bool); out[o] = keep
    return out


def _drop_speed_outliers(fr, xy, vmax=MAX_BALL_SPEED):
    """Remove pitch positions that imply > vmax m/s to both neighbours (aerial balls
    projected through the ground homography, residual false detections)."""
    if len(fr) < 3: return np.ones(len(fr), bool)
    d = np.hypot(*np.diff(xy, axis=0).T) / np.maximum(np.diff(fr), 1) * FPS
    fast = d > vmax
    return ~(np.r_[True, fast] & np.r_[fast, True])


def snbas_source(tracks_dir, num_frames, mode="pitch", dense_h=None, sparse_h=None, img_wh=(1280, 720)):
    """SN-BAS detections -> pitch-metre source dict.

    mode "pitch":  dense_h = dense_H.npz from kicksight/calibration/ptz_refit.py (per-frame H + validity)
    mode "sparse": sparse_h = legacy homographies.npz keyframes; nearest keyframe within 50 frames
    mode "image":  no calibration; image coordinates stretched over the pitch rectangle
    """
    tracks_dir = Path(tracks_dir); F = int(num_frames); W, Hh = img_wh
    t = pd.read_csv(tracks_dir / "tracks.csv"); t = t[t.class_id.isin([1, 2, 3]) & (t.frame < F)]
    b = pd.read_csv(tracks_dir / "ball.csv"); b = b[b.frame < F]
    b = b[select_ball_track(b.frame.values, np.c_[(b.x1 + b.x2) / 2, (b.y1 + b.y2) / 2], b.conf.values)]
    b = b.sort_values("frame")
    pf = t.frame.values.astype(np.int64); pxy = np.c_[(t.x1 + t.x2) / 2, t.y2].astype(np.float64)
    bf = b.frame.values.astype(np.int64); bxy = np.c_[(b.x1 + b.x2) / 2, (b.y1 + b.y2) / 2].astype(np.float64)
    if mode == "image":
        support = np.ones(F, bool)
        conv = lambda fr, xy: np.c_[(xy[:, 0] / W - 0.5) * PW, (xy[:, 1] / Hh - 0.5) * PH]
    else:
        Hs = np.zeros((F, 3, 3)); support = np.zeros(F, bool)
        if mode == "pitch":
            d = np.load(dense_h); k = np.arange(len(d["valid"])) + int(d["f0"]); m = (k >= 0) & (k < F)
            Hs[k[m]] = d["H"][m]; support[k[m]] = d["valid"][m]
        elif mode == "sparse":
            d = np.load(sparse_h); o = np.argsort(d["frames"]); kf = d["frames"][o].astype(np.int64); kH = d["H"][o]
            j = np.clip(np.searchsorted(kf, np.arange(F)), 1, len(kf) - 1)
            near = np.where(np.abs(kf[j - 1] - np.arange(F)) <= np.abs(kf[j] - np.arange(F)), j - 1, j)
            support = np.abs(kf[near] - np.arange(F)) <= 50
            Hs = kH[near].astype(np.float64)
        else:
            raise ValueError(mode)
        conv = lambda fr, xy: _project(Hs[fr], xy)
    pm = support[pf]; bm = support[bf]
    P = conv(pf[pm], pxy[pm]); B = conv(bf[bm], bxy[bm])
    inside = (np.abs(P[:, 0]) < PW / 2 + 5) & (np.abs(P[:, 1]) < PH / 2 + 5)
    bin_ = (np.abs(B[:, 0]) < PW / 2 + 5) & (np.abs(B[:, 1]) < PH / 2 + 5)
    if mode != "image":
        for _ in range(3):
            ok = _drop_speed_outliers(bf[bm][bin_], B[bin_]); bin_[np.flatnonzero(bin_)[~ok]] = False
    return dict(num_frames=F, p_frame=pf[pm][inside], p_tid=t.track_id.values[pm][inside],
                p_x=P[inside, 0], p_y=P[inside, 1],
                b_frame=bf[bm][bin_], b_x=B[bin_, 0], b_y=B[bin_, 1], support=support)


# ---------- dataset ----------
@dataclass
class Game:
    name: str
    feats: dict
    events: list
    targets: np.ndarray
    num_frames: int


def make_game(name, source, labels_json, sigma=3.0):
    feats = build_features(**source)
    F = source["num_frames"]
    events = load_events(labels_json, F)
    y = np.zeros((F, len(FG_CLASSES)), np.float32)
    for f, c in events:
        lo, hi = max(0, f - int(4 * sigma)), min(F, f + int(4 * sigma) + 1)
        idx = np.arange(lo, hi)
        y[lo:hi, c] = np.maximum(y[lo:hi, c], np.exp(-((idx - f) ** 2) / (2 * sigma ** 2)))
    return Game(name, feats, events, y, F)


class WindowDataset(Dataset):
    """Event-centred + random background windows with broadcast-style augmentation."""

    def __init__(self, games, window=75, samples_per_event=None, bg_ratio=1.0, augment=False, seed=0):
        self.games, self.window, self.augment = games, window, augment
        spe = samples_per_event or {"pass": 1, "kick": 8, "goal": 30}
        rng = np.random.default_rng(seed); self.rng = np.random.default_rng(seed + 1)
        self.samples = []
        for gi, g in enumerate(games):
            n = 0
            for f, c in g.events:
                for _ in range(spe[FG_CLASSES[c]]):
                    s = f - window // 2 + int(rng.integers(-window // 4, window // 4 + 1))
                    self.samples.append((gi, int(np.clip(s, 0, g.num_frames - window)))); n += 1
            for _ in range(int(n * bg_ratio)):
                self.samples.append((gi, int(rng.integers(0, max(1, g.num_frames - window)))))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        gi, s = self.samples[i]; g = self.games[gi]; e = s + self.window; ft = g.feats
        pf = ft["player_feat"][s:e].copy(); pm = ft["player_mask"][s:e].copy()
        bf = ft["ball_feat"][s:e].copy(); bm = ft["ball_mask"][s:e].copy()
        pt = ft["pitch_feat"][s:e].copy(); y = g.targets[s:e]
        if self.augment:
            r = self.rng
            if r.random() < 0.8:                       # limited field of view around the ball
                hw = r.uniform(15, 35) / PW
                pm &= (np.abs(pf[..., 6]) <= hw) | ~bm[:, None]
            if r.random() < 0.5:                       # calibration / detection noise
                n = r.normal(0, 0.3, pf.shape[:2] + (2,)).astype(np.float32) / np.array([PW, PH], np.float32)
                pf[..., 0:2] += n; pf[..., 6:8] += n
                pf[..., 8] = np.hypot(pf[..., 6], pf[..., 7])
                pf[..., 4:6] += r.normal(0, 0.01, pf.shape[:2] + (2,)).astype(np.float32)
            if r.random() < 0.3:                       # ball detection drop-out
                a = int(r.integers(0, self.window)); b = a + int(r.integers(3, 20))
                bm[a:b] = False; bf[a:b] = 0; pt[a:b] = 0; pf[a:b, :, 6:9] = 0
            if r.random() < 0.5:                       # mirror along the pitch
                pf[..., 0] = 1 - pf[..., 0]; pf[..., 4] *= -1; pf[..., 6] *= -1
                bf[..., 0] = np.where(bm, 1 - bf[..., 0], 0); bf[..., 4] *= -1
                pt[..., [0, 1]] = pt[..., [1, 0]]; pt[..., 2] = np.where(bm, 1 - pt[..., 2], 0)
            if r.random() < 0.5:                       # mirror across the pitch
                pf[..., 1] = 1 - pf[..., 1]; pf[..., 5] *= -1; pf[..., 7] *= -1
                bf[..., 1] = np.where(bm, 1 - bf[..., 1], 0); bf[..., 5] *= -1
                pt[..., 3] = np.where(bm, 1 - pt[..., 3], 0)
            pf[~pm] = 0
        return {"player_feat": torch.from_numpy(pf), "player_mask": torch.from_numpy(pm),
                "ball_feat": torch.from_numpy(bf), "ball_mask": torch.from_numpy(bm),
                "pitch_feat": torch.from_numpy(pt), "target": torch.from_numpy(y.copy())}


# ---------- inference + scoring ----------
@torch.no_grad()
def frame_probs(model, game, device, window=75, stride=25, batch=64):
    """Overlap-averaged sigmoid probabilities (F, 3); zero where no geometry nearby."""
    model.eval(); ft = game.feats; F = game.num_frames
    acc = np.zeros((F, len(FG_CLASSES)), np.float64); cnt = np.zeros(F)
    starts = list(range(0, max(1, F - window + 1), stride))
    if starts[-1] != max(0, F - window):
        starts.append(max(0, F - window))
    for i in range(0, len(starts), batch):
        ss = starts[i:i + batch]
        def st(k): return torch.from_numpy(np.stack([ft[k][s:s + window] for s in ss])).to(device)
        p = torch.sigmoid(model(st("player_feat"), st("player_mask"), st("ball_feat"), st("ball_mask"),
                                st("pitch_feat"), st("pitch_mask"))).cpu().numpy()
        for s, pr in zip(ss, p):
            acc[s:s + window] += pr; cnt[s:s + window] += 1
    probs = acc / np.maximum(cnt, 1)[:, None]
    return (probs * near_support(ft["support"])[:, None]).astype(np.float32)


def near_support(support):
    """Frames within half a second of a frame that has usable geometry."""
    return pd.Series(np.asarray(support, float)).rolling(25, center=True, min_periods=1).max().values > 0


def goal_rule_score(feats):
    """Geometric goal detector (broadcast). Too few goals exist to learn the class, and a
    goal differs from a saved shot only by what follows, so score three pieces of evidence:
      0.3  the ball stays inside the goal mouth beyond the goal line (ball in the net)
      0.3  the main camera is then left for replays/celebration (little H support for 60 s)
      0.4  a kick-off restart follows within 20-130 s (ball at rest on the centre spot)
    -> (F,) score, non-zero only at candidate frames."""
    bm, sup = feats["ball_mask"], feats["support"].astype(np.float64); F = len(bm)
    bx = feats["ball_feat"][:, 0] * PW - PW / 2; by = feats["ball_feat"][:, 1] * PH - PH / 2
    sp = np.hypot(feats["ball_feat"][:, 4] * PW, feats["ball_feat"][:, 5] * PH)
    def onsets(m, win, need):
        r = np.convolve(m, np.ones(win), "same") >= need
        return np.flatnonzero(r & ~np.r_[False, r[:-1]])
    kick_offs = onsets(bm & (np.hypot(bx, by) < 2.5) & (sp < 3), 25, 15)
    ing = bm & (np.abs(bx) >= PW / 2) & (np.abs(bx) <= PW / 2 + 6) & (np.abs(by) <= 4.5)
    out = np.zeros(F, np.float32); last = -10 ** 9
    for c in onsets(ing, 12, 5):
        if c - last <= 250: continue
        last = c
        stay = min(ing[c:c + 100].sum() / 25.0, 1.0)
        away = 1.0 - sup[c + 50:c + 1550].mean() if c + 50 < F else 0.0
        ko = np.any((kick_offs > c + 500) & (kick_offs < c + 3250))
        out[min(c + 6, F - 1)] = 0.3 * stay + 0.3 * away + 0.4 * ko
    return out


def event_scores(model, game, device, goal_rule=True, **kw):
    """Per-frame class scores (F, 3): learned pass/kick, rule-based goal by default."""
    p = frame_probs(model, game, device, **kw)
    if goal_rule:
        p[:, 2] = goal_rule_score(game.feats)
    return p


def pick_peaks(p, thresh, nms):
    """Local maxima above thresh, greedy temporal NMS. -> list of (frame, score)."""
    c = np.flatnonzero((p >= thresh) & (p >= np.r_[p[1:], -1]) & (p > np.r_[-1, p[:-1]]))
    kept = []
    for f in c[np.argsort(-p[c])]:
        if all(abs(f - k) >= nms for k, _ in kept):
            kept.append((int(f), float(p[f])))
    return sorted(kept)


def match_flags(pred_frames, gt_frames, tol=25):
    """One-to-one matching in chronological order within +-tol.
    -> (sorted preds, matched flag per pred, sorted gts, matched flag per gt)"""
    gt = sorted(gt_frames); pr = sorted(pred_frames)
    used = [False] * len(gt); hit = [False] * len(pr)
    for i, f in enumerate(pr):
        best, bd = -1, tol + 1
        for j, gf in enumerate(gt):
            if not used[j] and abs(gf - f) < bd:
                best, bd = j, abs(gf - f)
        if best >= 0:
            used[best] = True; hit[i] = True
    return pr, hit, gt, used


def match_events(pred_frames, gt_frames, tol=25):
    """-> tp, fp, fn"""
    _, hit, _, used = match_flags(pred_frames, gt_frames, tol)
    return sum(hit), len(hit) - sum(hit), len(used) - sum(used)


def prf(tp, fp, fn):
    p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1)
    return p, r, (2 * p * r / (p + r) if p + r > 0 else 0.0)


def _selfcheck():
    F = 200
    src = dict(num_frames=F, p_frame=np.r_[np.arange(F), np.arange(F)], p_tid=np.r_[np.zeros(F), np.ones(F)].astype(int),
               p_x=np.r_[np.linspace(-10, 10, F), np.full(F, 40.0)], p_y=np.zeros(2 * F),
               b_frame=np.r_[np.arange(0, 50), np.arange(60, 100), np.arange(150, F)],
               b_x=np.r_[np.arange(0, 50), np.arange(60, 100), np.arange(150, F)] * 0.1 - 10, b_y=np.zeros(140),
               support=np.r_[np.ones(180, bool), np.zeros(20, bool)])
    ft = build_features(**src)
    assert ft["ball_mask"][55] and not ft["ball_mask"][120], "10-frame gap filled, 50-frame gap not"
    assert not ft["player_mask"][190].any() and not ft["ball_mask"][190], "unsupported frames are empty"
    assert ft["player_mask"][10, :2].all() and ft["player_feat"][10, 0, 8] < ft["player_feat"][10, 1, 8], "nearest first"
    v = ft["player_feat"][100, 0, 4]; assert abs(v - (20 / 199) * FPS / PW) < 1e-4, v
    assert match_events([10, 12, 100], [11, 101, 300]) == (2, 1, 1)
    assert [f for f, _ in pick_peaks(np.array([0, .9, 0, .8, 0, 0, 0, .7, 0]), .5, 3)] == [1, 7]
    fr = np.r_[np.arange(30), [10, 11, 12]]; xy = np.r_[np.c_[np.arange(30) * 5.0, np.zeros(30)], [[900, 500]] * 3]
    k = select_ball_track(fr, xy, np.r_[np.full(30, .5), np.full(3, .9)])
    assert k[:30].all() and not k[30:].any(), "consistent chain beats confident teleport"
    print("selfcheck ok")


if __name__ == "__main__":
    _selfcheck()
