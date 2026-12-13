"""Homography coverage per game: all frames, close-ups excluded, wide shots only.

Shot type comes from the person detections (one-second median):
  close-up = median person box at least 150 px tall (of 720)     wide = at least 6 people, median box under 110 px

  python -m evaluation.eval_coverage --variants dense_H.npz dense_H_trk.npz dense_H_gate.npz
"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd

from kicksight.paths import CALIB, ROOT, TRACKS
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--variants", nargs="+", default=["dense_H.npz", "dense_H_trk.npz", "dense_H_gate.npz"]); a = ap.parse_args()
    sm = lambda x: pd.Series(x.astype(float)).rolling(25, center=True, min_periods=1).median().values > 0.5
    rows = []
    for gd in sorted((CALIB).iterdir()):
        d = np.load(gd / "dense_H.npz"); o = int(d["f0"]); F = len(d["valid"]) + o
        t = pd.read_csv(TRACKS / gd.name / "tracks.csv"); t = t[t.class_id.isin([1, 2, 3]) & (t.frame < F)]
        t["h"] = t.y2 - t.y1; g = t.groupby("frame").agg(n=("h", "size"), h=("h", "median"))
        n = np.zeros(F); h = np.zeros(F); n[g.index] = g.n; h[g.index] = g.h
        close = sm((n >= 1) & (h >= 150)); wide = sm((n >= 6) & (h < 110))
        for v in a.variants:
            if not (gd / v).exists(): continue
            val = np.zeros(F, bool); val[o:] = np.load(gd / v)["valid"]
            rows.append(dict(game=gd.name[13:], file=v, all_frames=val.mean(), no_closeups=val[~close].mean(), wide=val[wide].mean(), closeup_share=close.mean()))
    df = pd.DataFrame(rows)
    print("| game | file | all frames | without close-ups | wide shots | close-up share |\n|---|---|---|---|---|---|")
    for r in df.itertuples(): print(f"| {r.game} | {r.file} | {r.all_frames:.1%} | {r.no_closeups:.1%} | {r.wide:.1%} | {r.closeup_share:.1%} |")
    for v, s in df.groupby("file"): print(f"| mean of {len(s)} games | {v} | {s.all_frames.mean():.1%} | {s.no_closeups.mean():.1%} | {s.wide.mean():.1%} | |")
