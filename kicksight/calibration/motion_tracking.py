"""Carry the calibration through frames with no pitch markings by tracking the camera's own motion.

A broadcast camera on a tripod only pans, tilts and zooms. Between two frames every static thing in view
(grass texture, ad boards, crowd) therefore moves by one 3-parameter image warp, whatever its distance.
ptz_refit.py gives the camera position and, on frames with markings, pan/tilt/zoom. Here each gap inside
a shot is filled by chaining frame-to-frame motion from the calibrated frames on either side:
  * both sides calibrated and the chain closes on the far side within --close-m metres:
      whole gap filled, forward and backward chains blended
  * otherwise: only the first --one-sided frames next to each calibrated side are filled
Players are masked out of the motion estimate.

  python -m kicksight.calibration.motion_tracking --game "<game>"                 -> outputs/calibration/<game>/dense_H_trk.npz  (source 4 = tracked)
  python -m kicksight.calibration.motion_tracking --game "<game>" --selftest      hide calibrated stretches, bridge them, report the error
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path
import cv2, numpy as np, pandas as pd
from scipy.optimize import least_squares

from kicksight.paths import CALIB, ROOT, SNBAS, TRACKS
from kicksight.calibration import ptz_refit as R
SRC_TRACK = 4


def M_of(C, th, roll, pp):
    return R.P_from(C, th[0], th[1], roll, np.exp(th[2]), pp)[:, :3]


def H_of(C, th, roll, pp):
    H = R.H_from_P(R.P_from(C, th[0], th[1], roll, np.exp(th[2]), pp)); return H / H[2, 2]


def matches(g0, g1, mask):
    """Static-scene correspondences between two consecutive grey frames (forward-backward checked LK)."""
    p0 = cv2.goodFeaturesToTrack(g0, 400, 0.01, 10, mask=mask)
    if p0 is None or len(p0) < 20: return np.zeros((0, 2)), np.zeros((0, 2))
    lk = dict(winSize=(25, 25), maxLevel=4, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03))
    p1, s1, _ = cv2.calcOpticalFlowPyrLK(g0, g1, p0, None, **lk)
    pb, s2, _ = cv2.calcOpticalFlowPyrLK(g1, g0, p1, None, **lk)
    ok = (s1.ravel() == 1) & (s2.ravel() == 1) & (np.linalg.norm((p0 - pb).reshape(-1, 2), axis=1) < 0.7)
    return p0.reshape(-1, 2)[ok].astype(np.float64), p1.reshape(-1, 2)[ok].astype(np.float64)


def step(th, C, roll, pp, a, b):
    """pan/tilt/zoom of the next frame from points a (this frame) -> b (next frame). -> theta, ok"""
    if len(a) < 30: return th, False
    Mi = np.linalg.inv(M_of(C, th, roll, pp)); ah = np.c_[a, np.ones(len(a))]
    def fun(t):
        q = ah @ (M_of(C, t, roll, pp) @ Mi).T
        return (q[:, :2] / q[:, 2:3] - b).ravel()
    res = least_squares(fun, th, loss="soft_l1", f_scale=1.0, x_scale=[0.01, 0.01, 0.05], max_nfev=20)
    inl = np.linalg.norm(fun(res.x).reshape(-1, 2), axis=1) < 1.5
    return res.x, bool(inl.sum() >= 25 and inl.mean() >= 0.5)


def read_pairs(cap, f_a, f_b, boxes):
    """Correspondences for every consecutive pair in frames f_a..f_b (inclusive). -> list of (p_k, p_k+1)"""
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(f_a)); prev, out = None, []
    for f in range(int(f_a), int(f_b) + 1):
        ok, im = cap.read()
        if not ok: break
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        m = np.full(g.shape, 255, np.uint8)
        for x1, y1, x2, y2 in boxes.get(f, []):
            m[max(0, int(y1) - 6):int(y2) + 6, max(0, int(x1) - 6):int(x2) + 6] = 0
        if prev is not None: out.append(matches(prev[0], g, prev[1]))
        prev = (g, m)
    return out


def chain(th0, C, roll, pp, pairs, reverse=False):
    """Thetas after each step; stops at the first unreliable step. -> list (may be shorter than pairs)"""
    out, th = [], th0
    for a, b in (reversed(pairs) if reverse else pairs):
        th, ok = step(th, C, roll, pp, b, a) if reverse else step(th, C, roll, pp, a, b)
        if not ok: break
        out.append(th)
    return out


def ground_dist(C, roll, pp, t1, t2, probe):
    return float(np.linalg.norm(R.project_ground(H_of(C, t1, roll, pp), probe[None])[0] - R.project_ground(H_of(C, t2, roll, pp), probe[None])[0]))


def pair_stream(cap, f_a, f_b, boxes):
    """Yield correspondences for consecutive frames f_a..f_b, read lazily so a broken chain stops the decoding."""
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(f_a)); prev = None
    for f in range(int(f_a), int(f_b) + 1):
        ok, im = cap.read()
        if not ok: return
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY); m = np.full(g.shape, 255, np.uint8)
        for x1, y1, x2, y2 in boxes.get(f, []):
            m[max(0, int(y1) - 6):int(y2) + 6, max(0, int(x1) - 6):int(x2) + 6] = 0
        if prev is not None: yield matches(prev[0], g, prev[1])
        prev = (g, m)


def bridge(cap, boxes, A, B, camA, camB, pp, probe, close_m, one_sided):
    """Fill frames A+1 .. B-1. A / B: calibrated anchor frames or None; camX = (theta, C, roll) at that anchor.
    A chain stops by itself at a real cut (no consistent motion), so anchors may sit in different shots.
    -> {frame: (theta, C, roll)}, closure error or None"""
    out, err = {}, None; fw, pairs = [], []
    if A is not None:
        th, C, roll = camA; end = B if B is not None else A + one_sided + 1
        for pr in pair_stream(cap, A, end, boxes):
            th, ok = step(th, C, roll, pp, pr[0], pr[1])
            if not ok: break
            fw.append(th); pairs.append(pr)
    n = (B - A) if A is not None and B is not None else None
    same = A is not None and B is not None and np.allclose(camA[1], camB[1]) and abs(camA[2] - camB[2]) < 1e-9
    if same and len(fw) == n:                                       # forward chain reached the far anchor
        err = ground_dist(camA[1], camA[2], pp, fw[-1], camB[0], probe)
        bw = chain(camB[0], camB[1], camB[2], pp, pairs, reverse=True)
        if err < close_m and len(bw) == n:
            for k in range(n - 1):
                w = (k + 1) / n; out[A + k + 1] = ((1 - w) * fw[k] + w * bw[n - 2 - k], camA[1], camA[2])
            return out, err
    lim = one_sided if n is None else min(one_sided, n - 1)
    for k in range(min(len(fw), lim)): out[A + k + 1] = (fw[k], camA[1], camA[2])
    if B is not None:                                               # backward from the far anchor over at most one_sided frames
        lo = max(B - one_sided - 1, A if A is not None else 0)
        for k, th in enumerate(back_chain(cap, lo, B, boxes, camB, pp)[:B - lo - 1]):
            out.setdefault(B - k - 1, (th, camB[1], camB[2]))
    return out, err


def back_chain(cap, lo, B, boxes, camB, pp, block=50):
    """chain(camB, pairs lo..B, reverse=True), with the pairs matched in blocks of frames going back from B, so a chain
    that breaks early stops the matching (as pair_stream does forward). Matching all pairs first wasted most of the
    tracking time: backward chains often break within a few frames of a cut. Same pairs, same steps, same output."""
    th, C, roll = camB; out, end = [], B
    while end > lo:
        start = max(lo, end - block); pr = list(pair_stream(cap, start, end, boxes))
        if len(pr) != end - start: return []                     # as before: an unreadable frame drops the backward fill
        for a, b in reversed(pr):
            th, ok = step(th, C, roll, pp, b, a)
            if not ok: return out
            out.append(th)
        end = start
    return out


_TR = {}


def _init_track(sh):
    cv2.setNumThreads(1)                                      # 15 workers x OpenCV's own ~20 threads oversubscribe the CPU
    _TR.update(R.load_shared(sh)); _TR["cap"] = cv2.VideoCapture(_TR["video"])          # one video reader per worker process


def _bridge_task(t):
    g0, g1, A, B, camA, camB = t
    out, err = bridge(_TR["cap"], _TR["boxes"], A, B, camA, camB, _TR["pp"], _TR["probe"], _TR["close_m"], _TR["one_sided"])
    return g0, g1, A, B, out, err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", required=True); ap.add_argument("--root", type=Path, default=CALIB)
    ap.add_argument("--in-tag", default=""); ap.add_argument("--out-tag", default="_trk")
    ap.add_argument("--video-root", type=Path, default=SNBAS)
    ap.add_argument("--video-name", default="720p.mp4"); ap.add_argument("--tracks-root", type=Path, default=TRACKS)
    ap.add_argument("--close-m", type=float, default=2.0, help="max closure error (m) to trust a two-sided bridge")
    ap.add_argument("--one-sided", type=int, default=500, help="frames filled next to an anchor when the bridge cannot be closed")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--workers", type=int, default=0, help="processes for gap filling (0 = 3/4 of the logical CPUs, rounded up; 1 = serial)")
    ap.add_argument("--selftest", action="store_true"); ap.add_argument("--start", type=int, default=0); ap.add_argument("--end", type=int, default=0)
    a = ap.parse_args()
    gd = a.root / a.game; d = np.load(gd / f"dense_H{a.in_tag}.npz"); c = np.load(gd / f"calib_refined{a.in_tag}.npz")
    f0 = int(d["f0"]); valid = d["valid"].copy(); H = d["H"].copy(); src = d["source"].copy()
    theta, Cs, rolls, shot, pp = c["theta"], c["C"], c["roll"], c["shot"], c["pp"]
    probe = np.array([pp[0], pp[1] * 1.3]); M = len(valid)
    boxes = R.person_boxes(a.tracks_root / a.game / "tracks.csv")
    cap = cv2.VideoCapture(str(a.video_root / a.game / a.video_name))
    lo_k, hi_k = max(a.start - f0, 0), (a.end - f0 if a.end else M)

    if a.selftest:                                    # hide the inside of long calibrated runs and bridge them
        runs = np.flatnonzero(np.diff(np.r_[0, valid[lo_k:hi_k].astype(int), 0])) + lo_k; rng = np.random.default_rng(0)
        for L in (50, 125, 250, 500):
            e2, e1, cl, n_ok = [], [], [], 0
            cand = [(s, e) for s, e in zip(runs[::2], runs[1::2]) if e - s > L + 4 and len(np.unique(shot[s:e])) == 1]
            for s, e in [cand[i] for i in rng.permutation(len(cand))[:12]]:
                A = s + (e - s - L) // 2; B = A + L + 1; C, roll = Cs[A], rolls[A]
                pairs = read_pairs(cap, A + f0, B + f0, boxes)
                if len(pairs) < L + 1: continue
                fw = chain(theta[A], C, roll, pp, pairs); bw = chain(theta[B], C, roll, pp, pairs, reverse=True)
                if len(fw) < L + 1 or len(bw) < L + 1: continue
                n_ok += 1; cl.append(ground_dist(C, roll, pp, fw[-1], theta[B], probe))
                for k in range(L):
                    w = (k + 1) / (L + 1); tb = (1 - w) * fw[k] + w * bw[L - 1 - k]
                    e2.append(ground_dist(C, roll, pp, tb, theta[A + k + 1], probe)); e1.append(ground_dist(C, roll, pp, fw[k], theta[A + k + 1], probe))
            if e2:
                print(f"gap {L / 25:4.1f}s: {n_ok}/{min(len(cand), 12)} bridged | two-sided error median {np.median(e2):.2f} m p90 {np.percentile(e2, 90):.2f} | "
                      f"one-sided (forward only) median {np.median(e1):.2f} p90 {np.percentile(e1, 90):.2f} | closure at far end median {np.median(cl):.2f} m", flush=True)
            else:
                print(f"gap {L / 25:4.1f}s: no usable stretches ({len(cand)} candidates)")
        return

    n_fill = n_gap = n_closed = 0
    anchor = valid & np.isfinite(theta[:, 0]) & np.isfinite(Cs[:, 0])
    runs = np.flatnonzero(np.diff(np.r_[1, valid[lo_k:hi_k].astype(int), 1])) + lo_k
    cam = lambda k: (theta[k], Cs[k], float(rolls[k]))
    tasks = []
    for g0, g1 in zip(runs[::2], runs[1::2]):                 # invalid frames g0 .. g1-1, whatever shots they span
        A = g0 - 1 if g0 > 0 and anchor[g0 - 1] else None
        B = g1 if g1 < M and anchor[g1] else None
        if A is None and B is None: continue
        tasks.append((g0, g1, None if A is None else A + f0, None if B is None else B + f0,
                      None if A is None else cam(A), None if B is None else cam(B)))
    # Gaps are independent (each reads only its own anchors and frames), so they run in a process pool.
    sh = dict(video=str(a.video_root / a.game / a.video_name), boxes=boxes, pp=pp, probe=probe, close_m=a.close_m, one_sided=a.one_sided)
    workers = a.workers or R.default_workers()
    if workers > 1 and len(tasks) > 1:                       # longest gaps first, so none starts last; applied in gap order below
        order = sorted(range(len(tasks)), key=lambda j: -(tasks[j][1] - tasks[j][0]))
        res = R.pool_map(_bridge_task, [tasks[j] for j in order], _init_track, sh, workers)
        results = [r for _, r in sorted(zip(order, res))]
    else:
        _init_track(sh); results = [_bridge_task(t) for t in tasks]
    for g0, g1, A, B, out, err in results:                    # applied in gap order, exactly as the serial loop did
        A = None if A is None else A - f0; B = None if B is None else B - f0
        n_gap += 1
        filled = 0
        for f, (th, C, roll) in out.items():
            k = f - f0
            if g0 <= k < g1 and 300 < np.exp(th[2]) < 60000:
                H[k] = H_of(C, th, roll, pp); valid[k] = True; src[k] = SRC_TRACK; filled += 1
        n_fill += filled; n_closed += bool(err is not None and err < a.close_m and filled == g1 - g0)
        if a.verbose:
            print(f"  gap {g0 + f0}-{g1 + f0} ({(g1 - g0) / 25:.1f}s) shots {shot[g0]}..{shot[g1 - 1]} anchors L={A is not None} R={B is not None} "
                  f"filled {filled}/{g1 - g0} closure {'-' if err is None else round(err, 2)}", flush=True)
    np.savez_compressed(gd / f"dense_H{a.out_tag}.npz", f0=np.int64(f0), H=H, valid=valid, source=src)
    sl = slice(lo_k, hi_k)
    print(f"[done] gaps tried={n_gap} closed={n_closed} frames filled={n_fill} | valid {100 * d['valid'][sl].mean():.1f}% -> {100 * valid[sl].mean():.1f}% "
          f"-> {gd / f'dense_H{a.out_tag}.npz'}")


if __name__ == "__main__":
    main()
