"""What KickSight does differently, as figures and a demo with no broadcast pixels (SoccerNet video may not be published).

  figures/why_pitch_coordinates.png    same action model on three inputs: image pixels, per-frame calibration, KickSight
  figures/why_stable_calibration.png   where the image centre lands on the pitch, frame by frame, for one minute
  calibration_side_by_side.gif         the same 20 s on a top-down pitch: per-frame calibration vs KickSight

"Per-frame calibration" is the usual approach: the keypoint network + camera solver on each frame on its own, no
PTZ refit, motion tracking or close-up gate. Needs the pipeline outputs and the video of Reading - Fulham (test game):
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
from kicksight.export_results import minimap, team_of_tracks, vote_class, WHITE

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


def fig_stability(base, ours):
    """Where the image centre lands on the pitch, frame by frame. The camera moves smoothly; so should this point."""
    f = np.arange(*MINUTE); c = np.array([[640.0, 360.0]])
    pts = {k: np.array([project(H, c)[0] if (H := H_at(d, i)) is not None else (np.nan, np.nan) for i in f]) for k, d in (("base", base), ("ours", ours))}
    t = (f - f[0]) / 25
    fig, ax = plt.subplots(figsize=(9.6, 3.3)); fig.subplots_adjust(0.08, 0.17, 0.99, 0.8)
    ax.axhspan(-52.5, 52.5, color="#f8f9fa", zorder=0)
    xb = np.clip(pts["base"][:, 0], -70, 70)                    # off-pitch values drawn at the edge
    ax.plot(t, xb, color=BASE, lw=1.2, label="per-frame calibration")
    ax.plot(t, pts["ours"][:, 0], color=OURS, lw=2.2, label="KickSight")
    jumps = {k: int(np.nansum(np.linalg.norm(np.diff(v, axis=0), axis=1) > 10)) for k, v in pts.items()}   # > 10 m in 0.04 s: impossible
    gaps = {k: 100 * np.isnan(v[:, 0]).mean() for k, v in pts.items()}
    ax.set_ylim(-72, 72); ax.set_xlim(0, 60); ax.set_yticks([-52.5, 0, 52.5], ["goal line", "halfway", "goal line"])
    ax.set_xlabel("seconds (Reading – Fulham, 11:20–12:20)", color=MUTED); ax.tick_params(colors=MUTED, labelsize=10)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=10.5)
    fig.text(0.01, 0.94, "Where the centre of the picture lands on the pitch (length axis)", fontsize=13, color=INK, weight="semibold")
    fig.text(0.99, 0.84, f"jumps of more than 10 m between frames: {jumps['base']} → {jumps['ours']}   ·   frames without a camera: "
             f"{gaps['base']:.1f}% → {gaps['ours']:.1f}%", ha="right", fontsize=10, color=MUTED)
    fig.savefig(OUT / "figures" / "why_stable_calibration.png", facecolor="white"); plt.close(fig)
    print(f"stability: jumps > 10 m {jumps['base']} -> {jumps['ours']}, no camera {gaps['base']:.1f}% -> {gaps['ours']:.1f}%")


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
    fig_inputs(); fig_stability(base, ours); gif_side_by_side(base, ours)
