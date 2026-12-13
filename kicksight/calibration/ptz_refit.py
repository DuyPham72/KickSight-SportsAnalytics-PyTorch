"""Stage 1 calibration, step 2: turn per-frame PnLCalib output into a reliable,
temporally stable homography track.

  1. Shot cuts from the per-frame HSV histogram signature.
  2. Fixed camera position: a broadcast camera sits on a tripod, so its position
     is estimated once (median over well-registered frames) instead of per frame.
  3. Per-frame refit of pan / tilt / focal only (3 DoF instead of 8) against the
     raw keypoint + line detections. A touchline and a circle arc are enough.
  4. Reliability gate: enough inlier evidence, low residual, and a small
     propagated uncertainty of the ground position (metres).
  5. Per-shot outlier rejection, smoothing of (pan, tilt, log f) and
     interpolation across short gaps. Nothing crosses a shot cut.

Reads  outputs/calibration/<game>/pnl_raw.npz  (kicksight/calibration/keypoint_calib.py)
Writes outputs/calibration/<game>/dense_H.npz        f0, H, valid, source  (every frame)
       outputs/calibration/<game>/homographies.npz   frames, H, nkp        (stage-2 features)
       outputs/calibration/<game>/calib_refined.npz  camera parameters + diagnostics
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares

from kicksight.paths import CALIB, PNLCALIB, ROOT, SNBAS, TRACKS
sys.path.insert(0, str(PNLCALIB))
from utils.utils_calib import (keypoint_world_coords_2D, keypoint_aux_world_coords_2D,
                               line_world_coords_3D, rotation_matrix_to_pan_tilt_roll,
                               pan_tilt_roll_to_orientation)

ELEVATED_KP = (12, 15, 16, 19)                      # crossbar corners, z = -2.44
KP_W = np.array([[x, y, -2.44 if i + 1 in ELEVATED_KP else 0.0]
                 for i, (x, y) in enumerate(keypoint_world_coords_2D + keypoint_aux_world_coords_2D)])
LINE_W = np.array(line_world_coords_3D)             # (23, 2, 3)

SRC_INVALID, SRC_FIT, SRC_INTERP, SRC_RAW = 0, 1, 2, 3


# ---------- geometry ----------
def P_from(C, pan, tilt, roll, f, pp):
    R = pan_tilt_roll_to_orientation(pan, tilt, roll).T
    K = np.array([[f, 0, pp[0]], [0, f, pp[1]], [0, 0, 1.0]])
    return K @ R @ np.c_[np.eye(3), -np.asarray(C).reshape(3, 1)]


def H_from_P(P):
    """image -> pitch homography for the plane z=0."""
    return np.linalg.inv(P[:, [0, 1, 3]])


def project_ground(H, pts):
    q = np.c_[pts, np.ones(len(pts))] @ H.T
    return q[:, :2] / q[:, 2:3]


def feature_residuals(P, kp_xy, kp_w, ln_xy, ln_w):
    """Pixel residuals: keypoint reprojection (2 per kp) and distance of both
    detected line extremities to the projected model line (2 per line)."""
    out = []
    if len(kp_xy):
        q = np.c_[kp_w, np.ones(len(kp_w))] @ P.T
        w = q[:, 2:3]
        r = q[:, :2] / np.where(np.abs(w) < 1e-9, 1e-9, w) - kp_xy
        r[w[:, 0] <= 0] = 1e3                      # behind the camera
        out.append(r.ravel())
    if len(ln_xy):
        a = np.c_[ln_w[:, 0], np.ones(len(ln_w))] @ P.T
        b = np.c_[ln_w[:, 1], np.ones(len(ln_w))] @ P.T
        l = np.cross(a, b)
        n = np.maximum(np.hypot(l[:, 0], l[:, 1]), 1e-12)
        d1 = (l[:, 0] * ln_xy[:, 0] + l[:, 1] * ln_xy[:, 1] + l[:, 2]) / n
        d2 = (l[:, 0] * ln_xy[:, 2] + l[:, 1] * ln_xy[:, 3] + l[:, 2]) / n
        out.append(np.c_[d1, d2].ravel())
    return np.concatenate(out) if out else np.zeros(0)


def detections_from_peaks(d, kp_th, line_th):
    """Re-threshold the stored raw heatmap peaks (lower thresholds give evidence
    on low-information views; the reliability gate filters what is wrong).
    Returns the same ragged arrays keypoint_calib.py stores, native pixels."""
    import torch
    from utils.utils_heatmap import coords_to_dict, complete_keypoints
    W, Hh = [float(v) for v in d["img_wh"]]
    kp_i, kp_id, kp_xyp, ln_i, ln_id, ln_xy = [], [], [], [], [], []
    kraw, lraw = torch.from_numpy(d["kp_raw"]), torch.from_numpy(d["ln_raw"])
    for i in range(len(kraw)):
        kd = coords_to_dict(kraw[i][None, :, None, :], threshold=kp_th)[0]
        ld = coords_to_dict(lraw[i][None], threshold=line_th)[0]
        kd, ld = complete_keypoints(kd, ld, w=960, h=540, normalize=True)
        for k, v in kd.items():
            kp_i.append(i); kp_id.append(k); kp_xyp.append([v["x"] * W, v["y"] * Hh, v.get("p", 1.0)])
        for k, v in ld.items():
            ln_i.append(i); ln_id.append(k); ln_xy.append([v["x_1"] * W, v["y_1"] * Hh, v["x_2"] * W, v["y_2"] * Hh])
    return dict(frames=d["frames"], kp_i=np.array(kp_i, np.int32), kp_id=np.array(kp_id, np.int16),
                kp_xyp=np.array(kp_xyp, np.float32).reshape(-1, 3), ln_i=np.array(ln_i, np.int32),
                ln_id=np.array(ln_id, np.int16), ln_xy=np.array(ln_xy, np.float32).reshape(-1, 4))


class Detections:
    """Per-frame access to the ragged detection arrays of pnl_raw.npz."""
    def __init__(self, d):
        n = len(d["frames"])
        self.kp_lo = np.searchsorted(d["kp_i"], np.arange(n + 1))
        self.ln_lo = np.searchsorted(d["ln_i"], np.arange(n + 1))
        self.kp_id, self.kp_xyp = d["kp_id"], d["kp_xyp"].astype(np.float64)
        self.ln_id, self.ln_xy = d["ln_id"], d["ln_xy"].astype(np.float64)

    def get(self, i, ground_only=False):
        a, b = self.kp_lo[i], self.kp_lo[i + 1]
        kid, kxy = self.kp_id[a:b], self.kp_xyp[a:b, :2]
        a, b = self.ln_lo[i], self.ln_lo[i + 1]
        lid, lxy = self.ln_id[a:b], self.ln_xy[a:b]
        if ground_only:
            m = ~np.isin(kid, ELEVATED_KP); kid, kxy = kid[m], kxy[m]
            m = ~((lid >= 7) & (lid <= 12)); lid, lxy = lid[m], lxy[m]
        return kxy, KP_W[kid - 1], lxy, LINE_W[lid - 1]


# ---------- image evidence: every painted marking, including circles ----------
MAP_RES, MAP_MARGIN = 0.1, 6.0                       # metres per cell, border around the pitch


def pitch_distance_map():
    """Distance (m) from any ground point to the nearest painted marking:
    touchlines, goal lines, halfway line, both boxes, centre circle, penalty arcs."""
    import cv2
    w = int((105 + 2 * MAP_MARGIN) / MAP_RES); h = int((68 + 2 * MAP_MARGIN) / MAP_RES)
    img = np.full((h, w), 255, np.uint8)
    def px(x, y): return (int(round((x + 52.5 + MAP_MARGIN) / MAP_RES)), int(round((y + 34 + MAP_MARGIN) / MAP_RES)))
    def seg(x0, y0, x1, y1): cv2.line(img, px(x0, y0), px(x1, y1), 0, 1)
    for sx in (-1, 1):
        seg(sx * 52.5, -34, sx * 52.5, 34)
        seg(sx * 36, -20.16, sx * 36, 20.16); seg(sx * 52.5, -20.16, sx * 36, -20.16); seg(sx * 52.5, 20.16, sx * 36, 20.16)
        seg(sx * 47, -9.16, sx * 47, 9.16); seg(sx * 52.5, -9.16, sx * 47, -9.16); seg(sx * 52.5, 9.16, sx * 47, 9.16)
        a = np.linspace(-np.pi, np.pi, 720); ax, ay = sx * 41.5 + 9.15 * np.cos(a), 9.15 * np.sin(a)
        keep = np.abs(ax) < 36                           # only the part outside the box is painted
        for x, y in zip(ax[keep], ay[keep]): cv2.circle(img, px(x, y), 0, 0, -1)
    seg(-52.5, -34, 52.5, -34); seg(-52.5, 34, 52.5, 34); seg(0, -34, 0, 34)
    cv2.circle(img, px(0, 0), int(round(9.15 / MAP_RES)), 0, 1)
    return (cv2.distanceTransform(img, cv2.DIST_L2, 5) * MAP_RES).astype(np.float32)


_PITCH_DT = None


def marking_distance(ground_pts, cap=1.5):
    """Bilinear lookup of the distance map; points off the map get `cap`."""
    global _PITCH_DT
    if _PITCH_DT is None: _PITCH_DT = pitch_distance_map()
    m = _PITCH_DT; h, w = m.shape
    u = (ground_pts[:, 0] + 52.5 + MAP_MARGIN) / MAP_RES; v = (ground_pts[:, 1] + 34 + MAP_MARGIN) / MAP_RES
    ok = np.isfinite(u) & np.isfinite(v) & (u >= 0) & (u < w - 1) & (v >= 0) & (v < h - 1)
    out = np.full(len(u), cap)
    u0 = np.floor(u[ok]).astype(int); v0 = np.floor(v[ok]).astype(int); a = u[ok] - u0; b = v[ok] - v0
    out[ok] = np.minimum(cap, (1 - a) * (1 - b) * m[v0, u0] + a * (1 - b) * m[v0, u0 + 1]
                         + (1 - a) * b * m[v0 + 1, u0] + a * b * m[v0 + 1, u0 + 1])
    return out


def line_pixels(bgr, boxes=None, max_pts=400, rng=None):
    """Pixels of thin bright markings on grass (native coordinates), people masked out."""
    return finish_line_pixels(*line_mask(bgr), bgr.shape[:2], boxes, max_pts, rng)


def line_mask(bgr):
    """Marking pixels on the 640x360 grid before people are masked out: (ys, xs) in row-major order. Needs no tracks,
    so the refit computes it while detection still runs (extract_line_pixels)."""
    import cv2
    sm = cv2.resize(bgr, (640, 360), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(sm, cv2.COLOR_BGR2HSV)
    grass = cv2.inRange(hsv, (30, 40, 40), (90, 255, 255))
    grass = cv2.morphologyEx(grass, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(grass, connectivity=8)
    if n < 2:
        return np.zeros(0, np.int16), np.zeros(0, np.int16)
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[big, cv2.CC_STAT_AREA] < 0.15 * grass.size:       # not a pitch view
        return np.zeros(0, np.int16), np.zeros(0, np.int16)
    grass = (lab == big).astype(np.uint8) * 255
    grass = cv2.morphologyEx(grass, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    grass = cv2.erode(grass, np.ones((7, 7), np.uint8))
    v = hsv[..., 2]
    th = cv2.morphologyEx(v, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    ys, xs = np.nonzero((th > 28) & (grass > 0) & (hsv[..., 1] < 140))
    return ys.astype(np.int16), xs.astype(np.int16)


def finish_line_pixels(ys, xs, shape, boxes=None, max_pts=400, rng=None):
    """line_mask output -> line pixels in native coordinates: drop the pixels under person boxes (with the same
    2-pixel margin as before), then keep at most max_pts at random."""
    H0, W0 = shape
    if boxes is not None and len(boxes) and len(xs):
        sx, sy = 640.0 / W0, 360.0 / H0; keep = np.ones(len(xs), bool)
        for x1, y1, x2, y2 in boxes:
            keep &= ~((ys >= max(0, int(y1 * sy) - 2)) & (ys < int(y2 * sy) + 3) & (xs >= max(0, int(x1 * sx) - 2)) & (xs < int(x2 * sx) + 3))
        ys, xs = ys[keep], xs[keep]
    if len(xs) > max_pts:
        k = (rng or np.random.default_rng(0)).choice(len(xs), max_pts, replace=False); xs, ys = xs[k], ys[k]
    return np.c_[xs * (W0 / 640.0), ys * (H0 / 360.0)].astype(np.float32)


def person_boxes(tracks_csv):
    """{frame: (n, 4) person boxes x1 y1 x2 y2} from tracks.csv. Sort and split: a pandas groupby over a full
    game's 1.5 M rows took 44 s."""
    import pandas as pd
    if tracks_csv is None or not Path(tracks_csv).exists(): return {}
    t = pd.read_csv(tracks_csv, usecols=["frame", "class_id", "x1", "y1", "x2", "y2"])
    t = t[t.class_id.isin([1, 2, 3])].sort_values("frame", kind="stable")
    f = t.frame.to_numpy(); xy = t[["x1", "y1", "x2", "y2"]].to_numpy()
    u, start = np.unique(f, return_index=True)
    return dict(zip(u.tolist(), np.split(xy, start[1:])))


def line_masks(video, frames):
    """line_mask of every processed frame -> ([(frame, ys, xs)], frame shape). Reads the video; no tracks needed."""
    import cv2
    cap = cv2.VideoCapture(str(video)); cap.set(cv2.CAP_PROP_POS_FRAMES, int(frames[0]))
    want = set(int(f) for f in frames); out, shape = [], None
    for f in range(int(frames[0]), int(frames[-1]) + 1):
        if not cap.grab(): break
        if f not in want: continue
        ok, bgr = cap.retrieve()
        if ok: out.append((f, *line_mask(bgr))); shape = bgr.shape[:2]
    cap.release()
    return out, shape


def extract_line_pixels(video, frames, tracks_csv=None, masks=None):
    """Line pixels for every processed frame -> (lo index array, points array). masks: line_masks() output computed
    earlier (e.g. while waiting for tracks.csv); identical result either way."""
    masks, shape = masks or line_masks(video, frames)
    boxes = person_boxes(tracks_csv); pts, lo = [], [0]; rng = np.random.default_rng(0)
    for f, ys, xs in masks:
        p = finish_line_pixels(ys, xs, shape, boxes.get(f), rng=rng); pts.append(p); lo.append(lo[-1] + len(p))
    while len(lo) < len(frames) + 1: lo.append(lo[-1])
    return np.array(lo, np.int64), (np.concatenate(pts) if pts else np.zeros((0, 2), np.float32))


def drop_static(lo, pts, cell=8, thresh=0.25):
    """Remove line pixels that sit in the same image cell in a large share of
    frames: broadcast graphics (score bug, channel logo), not pitch markings."""
    n = len(lo) - 1
    if n < 50 or len(pts) == 0:
        return lo, pts
    fi = np.repeat(np.arange(n), np.diff(lo))
    key = (pts[:, 1] // cell).astype(np.int64) * 100000 + (pts[:, 0] // cell).astype(np.int64)
    uniq = np.unique(np.c_[fi, key], axis=0)                 # one hit per frame per cell
    cells, counts = np.unique(uniq[:, 1], return_counts=True)
    static = cells[counts > thresh * n]
    keep = ~np.isin(key, static)
    new_lo = np.r_[0, np.cumsum(np.bincount(fi[keep], minlength=n))]
    return new_lo.astype(np.int64), pts[keep]


CHAMFER_PX_PER_M, CHAMFER_EQUIV = 10.0, 30.0


def chamfer_residuals(P, lp):
    """Unlabelled image line pixels -> distance to the nearest pitch marking on the
    ground, in pixel-equivalent units, scaled to weigh like ~30 labelled residuals."""
    try:
        g = project_ground(H_from_P(P), lp)
    except np.linalg.LinAlgError:
        return np.full(len(lp), 1.5 * CHAMFER_PX_PER_M)
    return marking_distance(g) * CHAMFER_PX_PER_M * np.sqrt(CHAMFER_EQUIV / max(len(lp), 1))


# ---------- steps ----------
def detect_cuts(sig, thresh=0.30):
    """Shot id per processed frame from half-L1 distance of HSV histograms."""
    s = sig.astype(np.float32)
    d = 0.5 * np.abs(s[1:] - s[:-1]).sum(1)
    return np.r_[0, np.cumsum(d > thresh)].astype(np.int32)


def decompose(R):
    return np.array(rotation_matrix_to_pan_tilt_roll(R))


def main_camera(pos, rep_err, valid, tol=20.0):
    """Robust position of the dominant camera."""
    good = valid & (rep_err < 3.0) & (pos[:, 2] < -3) & (np.abs(pos).max(1) < 300)
    if good.sum() < 20:
        return None
    C = np.median(pos[good], 0)
    near = good & (np.linalg.norm(pos - C, axis=1) < tol)
    return np.median(pos[near], 0)


def bundle_camera(C0, roll0, idx, theta0, det, pp, max_frames=120):
    """Jointly refine the shared camera position and roll over many frames
    (each frame re-solves its own pan/tilt/focal). The per-frame median is
    biased because position and focal length trade off within one frame."""
    sel = idx[np.linspace(0, len(idx) - 1, min(max_frames, len(idx))).astype(int)]
    feats = [det.get(i) for i in sel]
    def cost(g):
        out = []
        for i, f in zip(sel, feats):
            _, r, _, _ = fit_ptz(theta0[i], g[:3], g[3], pp, f)
            out.append(np.sqrt(np.mean(np.minimum(r ** 2, 400.0))))
        return np.array(out)
    g0 = np.r_[C0, roll0]
    res = least_squares(cost, g0, x_scale=[1, 1, 1, 0.01], diff_step=[1e-2, 1e-2, 1e-2, 1e-3], max_nfev=25)
    return res.x[:3], float(res.x[3]), float(cost(g0).mean()), float(cost(res.x).mean())


def fit_ptz(theta0, C, roll, pp, feats, lp=None):
    """3-DoF fit. Returns (theta, labelled-detection residuals, jacobian,
    line-pixel distances to the model in metres or None)."""
    n_det = 2 * len(feats[0]) + 2 * len(feats[2])
    use_lp = lp is not None and len(lp) >= 20
    def fun(t):
        P = P_from(C, t[0], t[1], roll, np.exp(t[2]), pp)
        r = feature_residuals(P, *feats)
        return np.r_[r, chamfer_residuals(P, lp)] if use_lp else r
    res = least_squares(fun, theta0, loss="soft_l1", f_scale=4.0,
                        x_scale=[0.01, 0.01, 0.05], max_nfev=40)
    r = fun(res.x)
    if use_lp:
        dm = r[n_det:] / (CHAMFER_PX_PER_M * np.sqrt(CHAMFER_EQUIV / len(lp)))
        return res.x, r[:n_det], res.jac, dm
    return res.x, r, res.jac, None


def ground_sigma(theta, J, C, roll, pp, probe, px_sigma=2.0):
    """1-sigma uncertainty (m) of the pitch position of image point `probe`,
    propagated from `px_sigma` pixel noise through the fit."""
    JtJ = J.T @ J
    if np.linalg.cond(JtJ) > 1e12:
        return np.inf
    cov = px_sigma ** 2 * np.linalg.inv(JtJ)
    def g(t):
        return project_ground(H_from_P(P_from(C, t[0], t[1], roll, np.exp(t[2]), pp)), probe[None])[0]
    g0 = g(theta); G = np.zeros((2, 3))
    for k, e in enumerate((1e-5, 1e-5, 1e-4)):
        t = theta.copy(); t[k] += e
        G[:, k] = (g(t) - g0) / e
    return float(np.sqrt(np.trace(G @ cov @ G.T)))


def smooth_track(fr, th, query, sigma=2.5, half=6, max_gap=25):
    """Local weighted quadratic regression of theta over accepted frames `fr`,
    evaluated at `query` frames. Returns (theta_q, ok_q, exact_q). A query frame
    is ok if accepted frames exist within max_gap on both sides."""
    out = np.full((len(query), 3), np.nan); ok = np.zeros(len(query), bool); exact = np.zeros(len(query), bool)
    if len(fr) == 0:
        return out, ok, exact
    for qi, q in enumerate(query):
        j = np.searchsorted(fr, q)
        left = fr[j - 1] if j > 0 else None
        right = fr[j] if j < len(fr) else None
        if right is not None and right == q:
            left = q
        if left is None or right is None or q - left > max_gap or right - q > max_gap:
            continue
        exact[qi] = (left == q)
        span = max(half, q - left, right - q)
        m = np.abs(fr - q) <= span
        x = (fr[m] - q).astype(np.float64)
        w = np.exp(-0.5 * (x / max(sigma, span / 2.0)) ** 2)
        deg = 2 if m.sum() >= 5 else (1 if m.sum() >= 2 else 0)
        A = np.vander(x, deg + 1, increasing=True) * w[:, None]
        coef, *_ = np.linalg.lstsq(A, th[m] * w[:, None], rcond=None)
        out[qi] = coef[0]; ok[qi] = True
    return out, ok, exact




# ---------- per-shot refit (independent per shot, so it runs in a process pool) ----------
_SH = {}


def load_shared(sh):
    """pool_map's worker side: the shared dict, read from the file pool_map wrote."""
    if isinstance(sh, str):
        import pickle
        with open(sh, "rb") as f: sh = pickle.load(f)
    return sh


def pool_map(fn, tasks, init, sh, workers):
    """ProcessPoolExecutor map whose shared data goes through a temp file: a full game's data passed as initargs
    arrives truncated in Windows spawn pipes (UnpicklingError), which the 5-minute timing window never hit."""
    import os, pickle, tempfile
    from concurrent.futures import ProcessPoolExecutor
    fd, path = tempfile.mkstemp(suffix=".pkl")
    with os.fdopen(fd, "wb") as f: pickle.dump(sh, f, protocol=pickle.HIGHEST_PROTOCOL)
    try:
        with ProcessPoolExecutor(min(workers, len(tasks)), initializer=init, initargs=(path,)) as ex:
            return list(ex.map(fn, tasks, chunksize=1))
    finally:
        os.unlink(path)


def _init_shared(sh):
    _SH.update(load_shared(sh))


def default_workers():
    """3/4 of the logical CPUs, rounded up (leaves room for the OS and the GPU feeder)."""
    import math, os
    return max(1, math.ceil((os.cpu_count() or 1) * 3 / 4))


def _shot_setup(s, sh):
    """Camera position and roll for shot s, or C=None (unknown camera: keep the raw PnLCalib frames that pass the gate)."""
    g = sh; args, det, lp_lo, lp_pts = g["args"], g["det"], g["lp_lo"], g["lp_pts"]
    shot, valid, err, pos, C0, chunk_cam, frames = g["shot"], g["valid"], g["err"], g["pos"], g["C0"], g["chunk_cam"], g["frames"]
    roll0, ptr, foc, pp, probe, stride = g["roll0"], g["ptr"], g["foc"], g["pp"], g["probe"], g["stride"]
    idx = np.flatnonzero(shot == s)

    v = idx[valid[idx] & (err[idx] < 5.0)]
    C = None
    if len(v) >= 3:
        Cs = np.median(pos[v], 0)
        if C0 is not None and np.linalg.norm(Cs - C0) < args.main_tol:
            C = C0
        elif len(v) >= args.min_shot_frames and np.median(np.linalg.norm(pos[v] - Cs, axis=1)) < 15:
            C = Cs
    is_main = C is C0
    if is_main and chunk_cam:                                 # camera estimate of the nearest time chunk
        ci = int(frames[idx[len(idx) // 2]] // args.bundle_chunk); kk = min(chunk_cam, key=lambda k: abs(k - ci))
        C, roll_main = chunk_cam[kk]
    else:
        roll_main = roll0
    if C is None:
        # unknown camera: keep raw PnLCalib frames that pass the error gate
        return dict(s=s, idx=idx, raw_v=v, C=None)
    roll = roll_main if is_main else float(np.median(ptr[v, 2]))
    return dict(s=s, idx=idx, C=C, roll=roll, is_main=is_main)


def _shot_pass(task):
    """One tracking pass over a shot (backward=0 forward, 1 backward). The two passes are independent until _shot_finish,
    so they run as separate pool tasks: a long shot no longer holds the refit for both passes (identical output)."""
    s, backward = task; g = _SH; st = _shot_setup(s, g)
    args, det, lp_lo, lp_pts, valid, frames = g["args"], g["det"], g["lp_lo"], g["lp_pts"], g["valid"], g["frames"]
    ptr, foc, pp, probe, stride = g["ptr"], g["foc"], g["pp"], g["probe"], g["stride"]
    idx, C, roll = st["idx"], st["C"], st["roll"]
    reject, why = {}, {}
    # A frame's fit starts from PnLCalib's own solution for that frame (when it has one) and from the previous accepted frame.
    order = range(len(idx)) if backward == 0 else range(len(idx) - 1, -1, -1)
    out = {}
    prev, prev_k = None, None
    prev2, prev2_k = None, None
    for k in order:
        i = idx[k]
        feats = det.get(i)
        n_det = 2 * len(feats[0]) + 2 * len(feats[2])
        lp = lp_pts[lp_lo[i]:lp_lo[i + 1]] if lp_lo is not None else None
        has_lp = lp is not None and len(lp) >= args.min_line_px
        if n_det < 4 and not has_lp:
            continue
        inits = []
        if prev is not None:
            inits.append(prev)
            if prev2 is not None and abs(k - prev_k) <= 3 and abs(prev_k - prev2_k) <= 3:
                inits.append(prev + (prev - prev2) * (k - prev_k) / (prev_k - prev2_k))   # constant pan rate
            if abs(k - prev_k) * stride > 10:          # long gap: the camera may have panned
                for dp in (-8, -4, 4, 8):
                    inits.append(prev + [np.deg2rad(dp), 0, 0])
            elif stride > 1:                            # sparse sampling: a pan covers more per step
                for dp in (-2, 2):
                    inits.append(prev + [np.deg2rad(dp), 0, 0])
        has_raw = bool(valid[i] and np.isfinite(foc[i]) and foc[i] > 0)
        if has_raw:
            inits.append(np.array([ptr[i, 0], ptr[i, 1], np.log(foc[i])]))
        cand = None
        for t0 in inits:
            try:
                t, r, J, dm = fit_ptz(t0, C, roll, pp, feats, lp if has_lp else None)
            except Exception:
                continue
            inl = np.abs(r) < args.inlier_px
            c = float(np.sum(np.minimum(np.abs(r), 3 * args.inlier_px)))
            if dm is not None:
                c += 300.0 * float(np.mean(np.minimum(dm, 1.0)))
            if cand is None or c < cand[0]:
                cand = (c, t, r, J, inl, dm)
        if cand is None:
            continue
        c, t, r, J, inl, dm = cand
        expl = float(np.mean(dm < 0.5)) if dm is not None else np.nan
        det_ok = (inl.sum() >= 4 and inl.mean() >= args.min_inlier_frac
                  and np.sqrt(np.mean(r[inl] ** 2)) < args.max_rms)
        if dm is None:
            ok = det_ok
        elif n_det >= 4:
            ok = det_ok and expl >= args.min_explained
        else:                                           # image evidence only
            ok = expl >= args.min_explained_only
        ok = ok and 300 < np.exp(t[2]) < 60000
        Jg = J if dm is not None else J[inl]
        sg = ground_sigma(t, Jg, C, roll, pp, probe) if ok else np.inf
        if not ok:
            reject[i] = 1
            w = ('few inliers' if inl.sum() < 4 or inl.mean() < args.min_inlier_frac else 'rms' if n_det >= 4 and not det_ok
                 else 'lines unexplained' if dm is not None and expl < args.min_explained else 'focal')
            why[w] = why.get(w, 0) + 1
        elif sg >= args.max_sigma_m: reject[i] = 2
        if ok and sg < args.max_sigma_m:
            prev2, prev2_k = prev, prev_k
            prev, prev_k = t, k
            rm = float(np.sqrt(np.mean(r[inl] ** 2))) if inl.sum() else np.nan
            out[k] = (c / max(inl.sum() + (30 if dm is not None else 0), 1), t, sg, rm, int(inl.sum()),
                      has_raw and det_ok, expl)
    return out, reject, why


def _shot_finish(st, passes, sh):
    """Merge the forward and backward passes of a shot, then reject temporal outliers."""
    args, frames, stride = sh["args"], sh["frames"], sh["stride"]; N = len(frames)
    s, idx, C, roll, is_main = st["s"], st["idx"], st["C"], st["roll"], st["is_main"]
    theta = np.full((N, 3), np.nan); acc = np.zeros(N, bool); rms = np.full(N, np.nan); sig_m = np.full(N, np.nan)
    nfeat = np.zeros(N, np.int32); expl_a = np.full(N, np.nan); reject = np.zeros(N, np.int8); why = {}
    agree_tol = np.array([np.deg2rad(0.6), np.deg2rad(0.35), 0.035])
    for _, rj, wy in passes:                                  # as the serial code: the backward pass overwrites
        for i, r in rj.items(): reject[i] = r
        for k, v in wy.items(): why[k] = why.get(k, 0) + v
    passes = [p[0] for p in passes]
    for k in range(len(idx)):
        fw, bw = passes[0].get(k), passes[1].get(k)
        both = fw is not None and bw is not None and np.all(np.abs(fw[1] - bw[1]) < agree_tol)
        cands = [x for x in (fw, bw) if x is not None and (both or x[5])]
        if not cands:
            if fw is not None or bw is not None: reject[idx[k]] = 3     # tracked only, passes disagree
            continue
        cst, t, sg, rm, ni, _, ex = min(cands, key=lambda x: x[0])
        i = idx[k]
        theta[i] = t; acc[i] = True; sig_m[i] = sg; rms[i] = rm; nfeat[i] = ni; expl_a[i] = ex
    # temporal outlier rejection against the local median
    a = idx[acc[idx]]
    if len(a) >= 3:
        tol = np.array([np.deg2rad(args.out_pan_deg), np.deg2rad(args.out_tilt_deg), args.out_logf])
        for i in a:
            nb = a[(np.abs(frames[a] - frames[i]) <= 8 * stride) & (a != i)]
            if len(nb) < 2: continue
            if stride == 1:
                ref = np.median(theta[nb], 0)
            else:                                           # sparse sampling: the camera moves between samples,
                nb = nb[np.argsort(np.abs(frames[nb] - frames[i]))[:6]]     # so compare with a local linear trend
                x = (frames[nb] - frames[i]).astype(float)
                ref = np.median(theta[nb], 0) if np.ptp(x) == 0 or len(nb) < 3 and x.min() * x.max() > 0 else                         np.array([np.polyval(np.polyfit(x, theta[nb, j], 1), 0.0) for j in range(3)])
            if np.any(np.abs(theta[i] - ref) > tol):
                acc[i] = False
    elif len(a):
        acc[a] = False
    return dict(s=s, idx=idx, C=C, roll=roll, is_main=is_main, theta=theta[idx], acc=acc[idx], rms=rms[idx], sig=sig_m[idx],
                nfeat=nfeat[idx], expl=expl_a[idx], reject=reject[idx], why=why)





def _fit_shot(s):
    """Serial path (--workers 1): setup, both passes, merge."""
    st = _shot_setup(s, _SH)
    if st["C"] is None: return st
    return _shot_finish(st, [_shot_pass((s, 0)), _shot_pass((s, 1))], _SH)


def refine(d, args, log=print):
    frames = d["frames"].astype(np.int64); N = len(frames)
    early = None                                              # line masks need no tracks: read the video during the
    if not args.no_image and not (args.game_dir / f"linepx_{args.tag}.npz").exists():   # camera-position fit
        from concurrent.futures import ThreadPoolExecutor
        early_ex = ThreadPoolExecutor(1); early = early_ex.submit(line_masks, args.video_root / args.game / args.video_name, frames)
    pos = d["pos"]; Rr = d["R"]; foc = d["focal"]; err = d["rep_err"]
    valid = d["valid"] & (foc > 0)        # PnLCalib sometimes returns a mirrored camera (focal < 0): log(f) is NaN
    W, Hh = [float(v) for v in d["img_wh"]]; pp = np.array([W / 2, Hh / 2])
    px = W / 1280.0 if getattr(args, "scale_px", False) else 1.0   # pixel gates were tuned at 1280x720
    err = err / px; args = argparse.Namespace(**{**vars(args), "inlier_px": args.inlier_px * px, "max_rms": args.max_rms * px})
    probe = np.array([W / 2, Hh * 0.65])
    lowth = args.kp_th is not None and "kp_raw" in d.files
    det = Detections(detections_from_peaks(d, args.kp_th, args.line_th) if lowth else d)
    det_strict = Detections(d)                            # standard thresholds: camera-position estimate
    shot = detect_cuts(d["sig"], args.cut_thresh) if "sig" in d.files else np.zeros(N, np.int32)
    ptr = np.full((N, 3), np.nan)                         # raw pan, tilt, roll
    for i in np.flatnonzero(valid):
        ptr[i] = decompose(Rr[i])
    C0 = main_camera(pos, err, valid)
    log(f"shots={shot.max() + 1}  main camera position (median)={None if C0 is None else np.round(C0, 1)}")
    roll0 = None; chunk_cam = {}
    if C0 is not None:
        good = np.flatnonzero(valid & (err < 3.0) & (np.linalg.norm(pos - C0, axis=1) < args.main_tol))
        roll0 = float(np.median(ptr[good, 2]))
        if len(good) >= 30 and not args.no_bundle:
            th0 = {i: np.array([ptr[i, 0], ptr[i, 1], np.log(foc[i])]) for i in good}
            Cm, rm = C0, roll0
            C0, roll0, before, after = bundle_camera(Cm, rm, good, th0, det_strict, pp)
            log(f"bundle: position={np.round(C0, 2)} roll={np.rad2deg(roll0):.2f}deg  fit rms {before:.2f} -> {after:.2f} px")
            if args.bundle_chunk > 0:
                # Position and focal length trade off, so one estimate over a whole game can sit a few metres off
                # for parts of it (Blackburn: 49.4 m vs 51.6 m cost 14 points of coverage). Re-estimate per time chunk.
                for ci in np.unique(frames[good] // args.bundle_chunk):
                    gc = good[frames[good] // args.bundle_chunk == ci]
                    if len(gc) >= 30:
                        Cc, rc, b0, b1 = bundle_camera(Cm, rm, gc, th0, det_strict, pp)
                        if np.linalg.norm(Cc - C0) < args.main_tol: chunk_cam[int(ci)] = (Cc, rc)
                log("bundle per chunk: " + " ".join(f"{k}:{np.round(v[0], 1)}" for k, v in sorted(chunk_cam.items())))

    stride = int(d["stride"]) if "stride" in d.files else 1
    lp_lo = lp_pts = None
    if not args.no_image:
        cache = args.game_dir / f"linepx_{args.tag}.npz"
        if cache.exists():
            z = np.load(cache); lp_lo, lp_pts = z["lo"], z["pts"].astype(np.float64)
        else:
            tc = args.tracks_root / args.game / "tracks.csv"
            if args.wait_tracks > 0:                          # started before detection finished (pipeline.py)
                import time
                t_end = time.time() + args.wait_tracks
                while not tc.exists():
                    if time.time() > t_end: raise SystemExit(f"{tc} did not appear within {args.wait_tracks} s")
                    time.sleep(1)
            lp_lo, lp_pts = extract_line_pixels(args.video_root / args.game / args.video_name, frames, tc, early.result())
            np.savez_compressed(cache, lo=lp_lo, pts=lp_pts.astype(np.float32)); lp_pts = lp_pts.astype(np.float64)
        n_before = len(lp_pts)
        lp_lo, lp_pts = drop_static(lp_lo, lp_pts)
        log(f"line pixels: median {int(np.median(np.diff(lp_lo)))} per frame "
            f"({100 * (1 - len(lp_pts) / max(n_before, 1)):.1f}% removed as static graphics)")
    expl_a = np.full(N, np.nan)
    theta = np.full((N, 3), np.nan); acc = np.zeros(N, bool)
    rms = np.full(N, np.nan); sig_m = np.full(N, np.nan); nfeat = np.zeros(N, np.int32)
    camC = np.full((N, 3), np.nan); camroll = np.full(N, np.nan)
    raw_ok = np.zeros(N, bool); reject = np.zeros(N, np.int8)
    n_main = 0; why = {}
    sh = dict(args=args, det=det, lp_lo=lp_lo, lp_pts=lp_pts, shot=shot, valid=valid, err=err, pos=pos, C0=C0, chunk_cam=chunk_cam,
              frames=frames, roll0=roll0, ptr=ptr, foc=foc, pp=pp, probe=probe, stride=stride)
    shots = sorted(range(shot.max() + 1), key=lambda s: -int(np.sum(shot == s)))     # longest first: better load balance
    workers = getattr(args, "workers", 0) or default_workers()
    if workers > 1 and len(shots) > 1:
        st = {s: _shot_setup(s, sh) for s in shots}
        tasks = [(s, b) for s in shots if st[s]["C"] is not None for b in (0, 1)]      # shots longest first
        out = dict(zip(tasks, pool_map(_shot_pass, tasks, _init_shared, sh, workers)))
        results = [st[s] if st[s]["C"] is None else _shot_finish(st[s], [out[(s, 0)], out[(s, 1)]], sh) for s in shots]
    else:
        _init_shared(sh); results = [_fit_shot(s) for s in shots]
    for res in results:
        idx = res["idx"]
        if res["C"] is None:
            raw_ok[res["raw_v"]] = True; continue
        n_main += bool(res["is_main"]); camC[idx] = res["C"]; camroll[idx] = res["roll"]
        theta[idx] = res["theta"]; acc[idx] = res["acc"]; rms[idx] = res["rms"]; sig_m[idx] = res["sig"]
        nfeat[idx] = res["nfeat"]; expl_a[idx] = res["expl"]; reject[idx] = res["reject"]
        for k, v in res["why"].items(): why[k] = why.get(k, 0) + v
    nofeat = int(((det.kp_lo[1:] - det.kp_lo[:-1]) * 2 + (det.ln_lo[1:] - det.ln_lo[:-1]) * 2 < 4).sum())
    log(f"frames with <4 constraints={nofeat}  rejected: bad fit={int(((reject == 1) & ~acc).sum())} "
        f"ill-conditioned={int(((reject == 2) & ~acc).sum())} unconfirmed track={int(((reject == 3) & ~acc).sum())}")
    log(f"bad-fit causes (both passes): {why}")
    log(f"main-camera shots={n_main}  accepted fits={int(acc.sum())}/{N}  raw-gated frames={int(raw_ok.sum())}")

    # ---------- dense output at every video frame ----------
    f0, f1 = int(frames[0]), int(frames[-1])
    M = f1 - f0 + 1
    H = np.zeros((M, 3, 3), np.float32); outv = np.zeros(M, bool); src = np.zeros(M, np.int8)
    o_theta = np.full((M, 3), np.nan); o_C = np.full((M, 3), np.nan); o_roll = np.full(M, np.nan)
    o_shot = np.full(M, -1, np.int32)
    for s in range(shot.max() + 1):
        idx = np.flatnonzero(shot == s)
        q = np.arange(frames[idx[0]], frames[idx[-1]] + 1)
        o_shot[q - f0] = s
        a = idx[acc[idx]]
        if len(a):
            th, ok, exact = smooth_track(frames[a], theta[a], q, sigma=2.5 * stride, half=6 * stride, max_gap=max(args.max_gap, 2 * stride))
            C, roll = camC[a[0]], camroll[a[0]]
            for j in np.flatnonzero(ok):
                Hm = H_from_P(P_from(C, th[j, 0], th[j, 1], roll, np.exp(th[j, 2]), pp))
                k = q[j] - f0
                H[k] = Hm / Hm[2, 2]; outv[k] = True
                src[k] = SRC_FIT if exact[j] else SRC_INTERP
                o_theta[k] = th[j]; o_C[k] = C; o_roll[k] = roll
        r = idx[raw_ok[idx]]
        if len(r) >= 3:
            ctr = np.array([project_ground(d["H"][i], probe[None])[0] for i in r])
            for n, i in enumerate(r):
                nb = (np.abs(frames[r] - frames[i]) <= 4 * stride) & (r != i)
                if nb.sum() >= 2 and np.linalg.norm(ctr[n] - np.median(ctr[nb], 0)) < 3.0:
                    k = frames[i] - f0
                    H[k] = d["H"][i] / d["H"][i][2, 2]; outv[k] = True; src[k] = SRC_RAW
    return dict(f0=np.int64(f0), H=H, valid=outv, source=src), dict(
        f0=np.int64(f0), theta=o_theta, C=o_C, roll=o_roll, shot=o_shot, pp=pp,
        frames=frames, fit_rms=rms, fit_sigma_m=sig_m, fit_nfeat=nfeat, fit_acc=acc, fit_explained=expl_a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", required=True)
    ap.add_argument("--root", type=Path, default=CALIB)
    ap.add_argument("--tag", default="pnl_raw")
    ap.add_argument("--out-tag", default="", help="suffix for output files (experiments)")
    ap.add_argument("--no-image", action="store_true", help="labelled detections only, no line-pixel alignment")
    ap.add_argument("--video-root", type=Path, default=SNBAS)
    ap.add_argument("--video-name", default="720p.mp4")
    ap.add_argument("--tracks-root", type=Path, default=TRACKS)
    ap.add_argument("--min-line-px", type=int, default=60)
    ap.add_argument("--min-explained", type=float, default=0.35, help="share of line pixels within 0.5 m of the model")
    ap.add_argument("--min-explained-only", type=float, default=0.7, help="same, when there is no labelled evidence")
    ap.add_argument("--cut-thresh", type=float, default=0.30)
    ap.add_argument("--kp-th", type=float, default=0.0966, help="re-threshold raw keypoint peaks (PnLCalib benchmark setting)")
    ap.add_argument("--line-th", type=float, default=0.3441)
    ap.add_argument("--main-tol", type=float, default=20.0, help="m, shot camera vs main camera")
    ap.add_argument("--min-shot-frames", type=int, default=8)
    ap.add_argument("--scale-px", action="store_true", help="scale pixel gates with image width (experiment)")
    ap.add_argument("--bundle-chunk", type=int, default=0, help="frames per chunk for a separate camera-position estimate (0 = one for the game)")
    ap.add_argument("--no-bundle", action="store_true", help="skip joint camera-position refinement")
    ap.add_argument("--inlier-px", type=float, default=8.0)
    ap.add_argument("--min-inlier-frac", type=float, default=0.6)
    ap.add_argument("--max-rms", type=float, default=5.0)
    ap.add_argument("--max-sigma-m", type=float, default=1.5)
    ap.add_argument("--max-gap", type=int, default=25, help="frames, interpolation limit")
    ap.add_argument("--out-pan-deg", type=float, default=1.5)
    ap.add_argument("--out-tilt-deg", type=float, default=0.7)
    ap.add_argument("--out-logf", type=float, default=0.06)
    ap.add_argument("--wait-tracks", type=float, default=0, help="seconds to wait for tracks.csv before the line-pixel step (0 = do not wait)")
    ap.add_argument("--workers", type=int, default=0, help="processes for the per-shot refit (0 = 3/4 of the logical CPUs, rounded up; 1 = serial)")
    args = ap.parse_args()

    gd = args.root / args.game
    args.game_dir = gd
    d = np.load(gd / f"{args.tag}.npz")
    dense, diag = refine(d, args)
    np.savez_compressed(gd / f"dense_H{args.out_tag}.npz", **dense)
    np.savez_compressed(gd / f"calib_refined{args.out_tag}.npz", **diag)
    vi = np.flatnonzero(dense["valid"])
    np.savez(gd / f"homographies{args.out_tag}.npz", frames=(int(dense["f0"]) + vi).astype(np.int64),
             H=dense["H"][vi], nkp=np.full(len(vi), 32, np.int32))
    s = dense["source"]; M = len(s)
    print(f"[done] frames={M} valid={100 * dense['valid'].mean():.1f}%  "
          f"fit={100 * (s == SRC_FIT).mean():.1f}% interp={100 * (s == SRC_INTERP).mean():.1f}% "
          f"raw={100 * (s == SRC_RAW).mean():.1f}% -> {gd / f'dense_H{args.out_tag}.npz'}")


def _selfcheck():
    """Synthetic camera: the 3-DoF fit must recover pan/tilt/focal, and the
    smoother must interpolate a gap and refuse a long one."""
    C = np.array([0.0, 70.0, -20.0]); pp = np.array([640.0, 360.0]); true = np.array([0.1, 1.25, np.log(2500.0)])
    P = P_from(C, true[0], true[1], 0.0, np.exp(true[2]), pp)
    ids = np.array([31, 34, 47, 48, 50, 2])                      # centre-circle / halfway points
    q = np.c_[KP_W[ids - 1], np.ones(len(ids))] @ P.T; xy = q[:, :2] / q[:, 2:3]
    t, r, _, _ = fit_ptz(true + [0.03, -0.02, 0.1], C, 0.0, pp, (xy, KP_W[ids - 1], np.zeros((0, 4)), np.zeros((0, 2, 3))))
    assert np.allclose(t, true, atol=1e-4), (t, true)
    fr = np.array([0, 1, 2, 3, 10, 11, 12, 60]); th = np.c_[fr * 0.01, fr * 0.0, fr * 0.0]
    o, ok, ex = smooth_track(fr, th, np.arange(0, 61))
    assert ok[6] and not ex[6] and abs(o[6, 0] - 0.06) < 1e-6 and not ok[30] and ok[60]
    assert (detect_cuts(np.r_[np.tile([[1.0, 0]], (3, 1)), np.tile([[0, 1.0]], (2, 1))]) == [0, 0, 0, 1, 1]).all()
    lo = np.arange(0, 301, 3); pts = np.tile([[100.0, 50.0], [0, 0], [0, 0]], (100, 1))
    pts[1::3] = np.c_[np.arange(100) * 10.0, np.full(100, 300.0)]; pts[2::3] = np.c_[np.arange(100) * 9.0 + 3, np.full(100, 500.0)]
    lo2, p2 = drop_static(lo, pts)
    assert len(p2) == 200 and (np.diff(lo2) == 2).all() and not (p2[:, 1] == 50).any()
    print("selfcheck ok")


if __name__ == "__main__":
    _selfcheck() if len(sys.argv) == 1 else main()
