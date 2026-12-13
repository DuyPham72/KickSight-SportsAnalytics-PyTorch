"""How one frame is placed on the pitch, drawn without broadcast pixels (SoccerNet video may not be published).

Left: the camera's view, i.e. the ViTPose-S landmarks found in the frame, the pitch model drawn back through the fitted
homography H, and the players where they stand. Right: the same players on the pitch in metres.
Needs the pipeline outputs and the video of Reading - Fulham (the video only for team colours):
  python demo/make_homography_figure.py      -> demo/figures/homography.png
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # run as python demo/make_homography_figure.py
from kicksight.paths import CALIB, SNBAS, TRACKS
from kicksight.actions import features as D
from kicksight.export_results import LINES, TEAM, image_polylines, team_of_tracks, vote_class

GAME, F = "2019-10-01 - Reading - Fulham", 10100            # a wide frame with 19 landmarks
INK, MUTED, PURPLE, CYAN, GRASS_CAM, GRASS = "#0d0d0d", "#4d4d4d", "#6741d9", "#00dcff", "#34542e", "#3a7d34"
rgb = lambda bgr: "#%02x%02x%02x" % bgr[::-1]
COL = {0: rgb(TEAM[0]), 1: rgb(TEAM[1]), 2: rgb(TEAM[2]), 3: rgb(TEAM[3])}   # same colours as the demo GIFs
plt.rcParams.update({"font.family": "Segoe UI", "savefig.dpi": 200})

H = np.load(CALIB / GAME / "dense_H_vit_gate.npz")["H"][F].astype(np.float64)
kp = np.load(CALIB / GAME / "vit_raw.npz"); i = int(np.searchsorted(kp["frames"], F)); assert kp["frames"][i] == F
lm = kp["kp_xyp"][kp["kp_i"] == i][:, :2]
t = pd.read_csv(TRACKS / GAME / "tracks.csv"); t = vote_class(t[(t.frame >= F - 250) & (t.frame < F + 250) & t.class_id.isin([1, 2, 3])])
team = team_of_tracks(SNBAS / GAME / "720p.mp4", t, F - 250, F + 250); now = t[t.frame == F]
feet = np.c_[(now.x1 + now.x2) / 2, now.y2]
cls = [3 if r.class_id == 3 else team.get(int(r.track_id), 2) for r in now.itertuples()]
on_pitch = D._project(np.repeat(H[None], len(feet), 0), feet)

fig = plt.figure(figsize=(13, 4.6))
a = fig.add_axes([0.0, 0.1, 0.44, 0.74]); b = fig.add_axes([0.53, 0.1, 0.47, 0.74])
a.set_facecolor(GRASS_CAM); a.set_xlim(0, 1280); a.set_ylim(720, 0); a.set_xticks([]); a.set_yticks([])
for sp in a.spines.values(): sp.set_visible(False)
for r in image_polylines(H): a.plot(r[:, 0], r[:, 1], color=CYAN, lw=1.6)
a.scatter(lm[:, 0], lm[:, 1], marker="P", s=90, c="#ffd43b", edgecolors=INK, linewidths=0.8, zorder=4)
a.scatter(feet[:, 0], feet[:, 1], s=55, c=[COL[c] for c in cls], edgecolors="white", linewidths=1.0, zorder=3)
fig.text(0.0, 0.9, f"Camera view: ViTPose-S finds {len(lm)} landmarks, the pitch model is fitted (H)", fontsize=13, color=INK)

b.set_facecolor(GRASS); b.set_xlim(-55, 55); b.set_ylim(36.5, -36.5); b.set_aspect("equal"); b.set_xticks([]); b.set_yticks([])
for sp in b.spines.values(): sp.set_visible(False)
for line in LINES: b.plot(line[:, 0], line[:, 1], color="white", lw=1.2)
inside = (np.abs(on_pitch[:, 0]) <= 55) & (np.abs(on_pitch[:, 1]) <= 36.5)
b.scatter(on_pitch[inside, 0], on_pitch[inside, 1], s=60, c=[COL[c] for c, k in zip(cls, inside) if k], edgecolors="white", linewidths=1.0, zorder=3)
fig.text(0.53, 0.9, "Same players on the pitch in metres (105 × 68 m)", fontsize=13, color=INK)

fig.patches.append(FancyArrowPatch((0.452, 0.47), (0.518, 0.47), transform=fig.transFigure, arrowstyle="-|>", mutation_scale=22, lw=2.2, color=PURPLE))
fig.text(0.485, 0.53, "H", ha="center", fontsize=17, weight="bold", color=PURPLE)
keys = [("P", "#ffd43b", "landmark (57 possible)"), ("_", CYAN, "pitch model through H"), ("o", COL[0], "team A"), ("o", COL[1], "team B"), ("o", COL[3], "referee"), ("o", COL[2], "goalkeeper")]
for k, (m, c, lab) in enumerate(keys):
    x = 0.0 + k * 0.17 if k < 2 else 0.53 + (k - 2) * 0.1
    fig.lines.append(plt.Line2D([x + 0.006], [0.04], transform=fig.transFigure, marker=m, ms=9 if m != "_" else 16, color=c,
                                markeredgecolor=INK if m == "P" else c, mew=0.8 if m == "P" else 2.5, ls=""))
    fig.text(x + 0.018, 0.04, lab, fontsize=11, color=MUTED, va="center")
assert inside.sum() >= 0.8 * len(on_pitch), (inside.sum(), len(on_pitch))    # self-check: players land on the pitch
fig.savefig(Path(__file__).resolve().parent / "figures" / "homography.png", facecolor="white")
print(f"frame {F}: {len(lm)} landmarks, {len(feet)} people, {inside.sum()} on the pitch")
