"""Close-up gate: emit 'unregistered' on person close-ups that have no pitch evidence of their own.

In a close-up of players (median person box >= 150 px of 720 over one second) almost no markings are in view.
The homographies found there were nearly all carried in from earlier frames by motion_tracking.py or interpolated
by ptz_refit.py, and checked by eye they put the pitch lines on plain grass. A frame keeps its homography only
if the refit used at least --min-feat line features on the nearest sampled frame.

  python -m kicksight.calibration.closeup_gate                     # all games: dense_H_trk.npz -> dense_H_gate.npz
"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd

from kicksight.paths import CALIB, ROOT, TRACKS
def closeup_mask(tracks_csv, M, min_h=150.0, f0=0):
    """Per frame: median person box height >= min_h, smoothed over one second (25 frames)."""
    t = pd.read_csv(tracks_csv, usecols=["frame", "class_id", "y1", "y2"]); t = t.assign(frame=t.frame - f0); t = t[t.class_id.isin([1, 2, 3]) & (t.frame >= 0) & (t.frame < M)]   # index from f0 (a chunk)
    h = np.zeros(M); g = (t.y2 - t.y1).groupby(t.frame).median(); h[g.index.values] = g.values
    return pd.Series((h >= min_h).astype(float)).rolling(25, center=True, min_periods=1).median().values > 0.5


def own_features(calib, M, f0):
    """Line features used by the refit on the nearest sampled frame (ptz_refit.py samples every 5th frame)."""
    fr = calib["frames"] - f0; nf = calib["fit_nfeat"] * calib["fit_acc"]
    j = np.clip(np.searchsorted(fr, np.arange(M)), 1, len(fr) - 1)
    near = np.where(np.abs(fr[j - 1] - np.arange(M)) <= np.abs(fr[j] - np.arange(M)), j - 1, j)
    return nf[near]


def gate(game, root, tracks_root, inp, out, min_h, min_feat, calib="calib_refined.npz"):
    gd = root / game; d = np.load(gd / inp); c = np.load(gd / calib)
    f0 = int(d["f0"]); M = len(d["valid"]); valid = d["valid"].copy()
    drop = valid & closeup_mask(tracks_root / game / "tracks.csv", M, min_h, f0) & (own_features(c, M, f0) < min_feat)
    valid[drop] = False
    np.savez_compressed(gd / out, f0=np.int64(f0), H=d["H"], valid=valid, source=np.where(drop, 0, d["source"]).astype(np.int8))
    print(f"{game}: dropped {drop.sum()} frames ({100 * drop.mean():.2f}%) | valid {100 * d['valid'].mean():.1f}% -> {100 * valid.mean():.1f}%")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", nargs="*", default=None); ap.add_argument("--root", type=Path, default=CALIB)
    ap.add_argument("--tracks-root", type=Path, default=TRACKS)
    ap.add_argument("--inp", default="dense_H_trk.npz"); ap.add_argument("--out", default="dense_H_gate.npz")
    ap.add_argument("--min-h", type=float, default=150.0); ap.add_argument("--min-feat", type=int, default=8)
    ap.add_argument("--calib", default="calib_refined.npz", help="refit diagnostics with fit_nfeat (ptz_refit.py)")
    a = ap.parse_args()
    for g in a.games or sorted(p.name for p in a.root.iterdir() if (p / a.inp).exists()):
        gate(g, a.root, a.tracks_root, a.inp, a.out, a.min_h, a.min_feat, a.calib)
