"""What KickSight does differently, as figures and a demo with no broadcast pixels.

  figures/why_pitch_coordinates.png    same action model on three inputs: image pixels, per-frame calibration, KickSight
  figures/per_frame_vs_kicksight.png   how often each calibration puts players or the camera somewhere physically
                                       impossible, over every frame of both test games
  calibration_side_by_side.gif         the same 20 s on a top-down pitch: per-frame calibration vs KickSight

"Per-frame calibration" is the usual approach: the keypoint network + camera solver on each frame on its own, no
PTZ refit, motion tracking or close-up gate. Needs the pipeline outputs of both test games and the video of Reading - Fulham:
  python demo/make_comparison.py
"""
import subprocess, sys
from pathlib import Path
import cv2, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # run as python demo/make_comparison.py
from kicksight.paths import CALIB, SNBAS, TRACKS
from kicksight.actions import features as D
from kicksight.export_results import TEST, minimap, team_of_tracks, vote_class, WHITE

GAME = "2019-10-01 - Reading - Fulham"
MINUTE = (17000, 18500)                 # 11:20-12:20, the minute measured in docs/RESULTS.md (ViTPose-S comparison)
CLIP = (17000, 17500)                   # 11:20-11:40: most per-frame failures in that minute
OUT = Path(__file__).resolve().parent
OURS, BASE, INK, MUTED, GRID = "#12b886", "#adb5bd", "#0d0d0d", "#4d4d4d", "#e9ecef"
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 11, "savefig.dpi": 200})


def per_frame(raw):
    """The usual approach as a dense file: each frame takes the camera solved on the nearest sampled frame (every 5th),
    valid where the solver returned a camera. No shot cuts, smoothing, fixed camera position, tracking or gate."""
    fr = raw["frames"].astype(np.int64); ok = raw["valid"] & (raw["focal"] > 0) & np.isfinite(raw["H"]).all((1, 2))
    s = int(raw["stride"]); f0, M = int(fr[0]), int(fr[-1] - fr[0] + 1 + s // 2)
    q = np.arange(M) + f0; j = np.clip(np.searchsorted(fr, q), 1, len(fr) - 1)
    j = np.where(np.abs(fr[j - 1] - q) <= np.abs(fr[j] - q), j - 1, j)
    keep = (np.abs(fr[j] - q) <= s // 2) & ok[j]
    H = np.full((M, 3, 3), np.nan); H[keep] = raw["H"][j[keep]] / raw["H"][j[keep]][:, 2:3, 2:3]
    return dict(f0=f0, H=H, valid=keep)


def H_at(d, f):
    k = f - int(d["f0"])
    return d["H"][k].astype(np.float64) if 0 <= k < len(d["valid"]) and d["valid"][k] else None


def project(H, pts): return D._project(np.repeat(H[None], len(pts), 0), pts) if len(pts) else np.zeros((0, 2))


def fig_inputs():
    """Test-game scores (docs/RESULTS.md: table 1 row #1, the ViTPose-S per-frame row, final #12)."""
    names = ["Image pixels\n(no calibration)", "Per-frame\ncalibration", "KickSight"]
    macro, mAP = [0.231, (0.801 + 0.620 + 0.769) / 3, 0.763], [21.2, 60.0, 70.5]
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.2)); fig.subplots_adjust(0.16, 0.08, 0.98, 0.8, wspace=0.75)
    for ax, v, title, fmt, top in ((axs[0], macro, "macro-F1 (pass, kick, goal)", "{:.3f}", 1.0), (axs[1], mAP, "mAP@1", "{:.1f}", 100)):
        y = np.arange(3)[::-1]
        ax.barh(y, v, height=0.56, color=[BASE, BASE, OURS])
        for yi, vi in zip(y, v): ax.text(vi + top * 0.015, yi, fmt.format(vi), va="center", fontsize=11, color=INK)
        ax.set_yticks(y, names, fontsize=10.5); ax.set_xlim(0, top * 1.12); ax.set_title(title, loc="left", fontsize=12, color=INK)
        ax.tick_params(colors=MUTED, labelsize=10); ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True)
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    fig.text(0.01, 0.95, "Same action model, same two test games; only the input changes", fontsize=13, color=INK, weight="semibold")
    fig.savefig(OUT / "figures" / "why_pitch_coordinates.png", facecolor="white"); plt.close(fig)


def stability(d, tracks_csv, speed_m=0.5, jump_m=5.0, cam_m=10.0):
    """How physically possible the pitch positions are, on every frame of a game. A player covers at most ~0.4 m in one
    frame (0.04 s, 10 m/s), and a camera on a tripod cannot move its view 10 m between frames."""
    t = pd.read_csv(tracks_csv); t = t[t.class_id.isin([1, 2, 3]) & (t.track_id >= 0)].sort_values(["track_id", "frame"])
    fr, tid, feet = t.frame.values, t.track_id.values, np.c_[(t.x1 + t.x2) / 2, t.y2]
    k = fr - int(d["f0"]); ok = (k >= 0) & (k < len(d["valid"])); ok[ok] = d["valid"][k[ok]]
    xy = np.full((len(fr), 2), np.nan); xy[ok] = D._project(d["H"][k[ok]].astype(np.float64), feet[ok])
    nxt = (tid[1:] == tid[:-1]) & (fr[1:] == fr[:-1] + 1) & ok[1:] & ok[:-1]
    step = np.linalg.norm(xy[1:] - xy[:-1], axis=1)[nxt]
    v = d["valid"].astype(bool); cen = np.full((len(v), 2), np.nan)
    cen[v] = D._project(d["H"][v].astype(np.float64), np.tile([640.0, 360.0], (int(v.sum()), 1)))
    return dict(steps=len(step), fast=int((step > speed_m).sum()), jumps=int((step > jump_m).sum()),
                pos=int(ok.sum()), off=int(((np.abs(xy[ok, 0]) > 62.5) | (np.abs(xy[ok, 1]) > 44)).sum()),
                cam=int(np.nansum(np.linalg.norm(np.diff(cen, axis=0), axis=1) > cam_m)), frames=len(v), valid=int(v.sum()))


def fig_stability(games):
    """Per-frame calibration vs KickSight on every frame of both test games: four checks of physical possibility."""
    tot = {"base": {}, "ours": {}}
    for g in games:
        for key, d in (("base", per_frame(np.load(CALIB / g / "vit_raw.npz"))), ("ours", np.load(CALIB / g / "dense_H_vit_gate.npz"))):
            for m, x in stability(d, TRACKS / g / "tracks.csv").items(): tot[key][m] = tot[key].get(m, 0) + x
    b, o = tot["base"], tot["ours"]
    rows = [("Players 'teleporting' > 5 m\nin one frame (0.04 s)", b["jumps"], o["jumps"], "{:,.0f}"),
            ("Camera view jumping > 10 m\nbetween frames", b["cam"], o["cam"], "{:,.0f}"),
            ("Player steps faster than\n12.5 m/s (sprint record)", 100 * b["fast"] / b["steps"], 100 * o["fast"] / o["steps"], "{:.1f}%"),
            ("Players placed > 10 m\noutside the pitch", 100 * b["off"] / b["pos"], 100 * o["off"] / o["pos"], "{:.3f}%")]
    fig, axs = plt.subplots(1, 4, figsize=(12.4, 2.9)); fig.subplots_adjust(0.02, 0.06, 0.98, 0.64, wspace=0.28)
    for ax, (title, vb, vo, fmt) in zip(axs, rows):
        ax.barh([1, 0], [vb, vo], height=0.62, color=[BASE, OURS])
        ax.text(vb * 0.97, 1, fmt.format(vb), va="center", ha="right", fontsize=12, color=INK, weight="semibold")
        ax.text(max(vo, 0) + vb * 0.03, 0, fmt.format(vo) if vo else "none", va="center", ha="left", fontsize=12, color=OURS, weight="semibold")
        ratio = "none left" if not vo else f"{vb / vo:,.0f}× fewer"
        ax.set_title(title, loc="left", fontsize=11, color=INK, pad=8)
        ax.text(1.0, -0.62, ratio, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=11, color=OURS, weight="bold")
        ax.set_xlim(0, vb * 1.02); ax.set_ylim(-0.95, 1.45); ax.set_xticks([]); ax.set_yticks([])
        for sp in ("top", "right", "bottom", "left"): ax.spines[sp].set_visible(False)
    fig.text(0.02, 0.93, "Per-frame calibration vs KickSight, every frame of both test games", fontsize=13, color=INK, weight="semibold")
    fig.text(0.80, 0.93, "■ per-frame calibration", ha="right", fontsize=10.5, color="#868e96")
    fig.text(0.98, 0.93, "■ KickSight", ha="right", fontsize=10.5, color=OURS)
    fig.text(0.02, 0.82, f"Same detections and keypoints on both sides. KickSight keeps a camera on as many frames "
             f"({100 * o['valid'] / o['frames']:.1f}% vs {100 * b['valid'] / b['frames']:.1f}%), so the gain is not from dropping hard frames.",
             fontsize=10, color=MUTED)
    fig.savefig(OUT / "figures" / "per_frame_vs_kicksight.png", facecolor="white"); plt.close(fig)
    print("stability (per-frame -> KickSight):", {m: (b[m], o[m]) for m in b})


def gif_side_by_side(base, ours):
    """Players (box bottoms) and ball through each side's homography, no smoothing on either side."""
    f0, f1 = CLIP; video = SNBAS / GAME / "720p.mp4"
    t = pd.read_csv(TRACKS / GAME / "tracks.csv"); t = vote_class(t[(t.frame >= f0) & (t.frame < f1) & t.class_id.isin([1, 2, 3])])
    team = team_of_tracks(video, t, f0, f1)
    boxes = {int(f): d[["class_id", "x1", "y1", "x2", "y2", "track_id"]].values for f, d in t.groupby("frame")}
    b = pd.read_csv(TRACKS / GAME / "ball.csv")
    b = b[D.select_ball_track(b.frame.values, np.c_[(b.x1 + b.x2) / 2, (b.y1 + b.y2) / 2], b.conf.values)]
    ball = {int(r.frame): np.array([[(r.x1 + r.x2) / 2, (r.y1 + r.y2) / 2]]) for r in b.itertuples()}
    W = 480; tmp = OUT / "_side.mp4"; size = (2 * W + 12, int(W * D.PH / D.PW) + 56)
    vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), 25, size)
    for f in range(f0, f1):
        bx = boxes.get(f, np.zeros((0, 6))); feet = np.c_[(bx[:, 1] + bx[:, 3]) / 2, bx[:, 4]]
        tm = [3 if c == 3 else team.get(int(i), 2) for c, i in zip(bx[:, 0], bx[:, 5])]
        panes = []
        for d in (base, ours):
            H = H_at(d, f)
            if H is None: panes.append(minimap([], [], None, False, w=W)); continue
            bm = project(H, ball[f])[0] if f in ball else None
            panes.append(minimap(project(H, feet), tm, bm, True, w=W))
        im = np.full((size[1], size[0], 3), 255, np.uint8); im[56:, :W] = panes[0]; im[56:, W + 12:] = panes[1]
        for x, txt, col in ((0, "Per-frame calibration (usual approach)", (120, 120, 120)), (W + 12, "KickSight", (134, 184, 18))):
            cv2.putText(im, txt, (x + 4, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, col, 2, cv2.LINE_AA)
        cv2.putText(im, f"Reading - Fulham {int(f / 25) // 60}:{int(f / 25) % 60:02d}   same players, same frame",
                    (4, 47), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (77, 77, 77), 1, cv2.LINE_AA)
        vw.write(im)
    vw.release()
    gif = OUT / "calibration_side_by_side.gif"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp), "-vf", "fps=10,split[a][b];[a]palettegen[p];[b][p]paletteuse", str(gif)], check=True)
    tmp.unlink(); print(f"{gif.name}: {gif.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    base = per_frame(np.load(CALIB / GAME / "vit_raw.npz")); ours = np.load(CALIB / GAME / "dense_H_vit_gate.npz")
    fig_inputs(); fig_stability(TEST); gif_side_by_side(base, ours)
