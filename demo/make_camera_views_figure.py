"""The camera views of a broadcast and which of them KickSight can map to the pitch.

Both frames are from the 30 s Reading - Fulham clip shown with SoccerNet's permission (see Credits in the README);
replays, other cameras and graphics do not occur in that clip, so they are described, not shown.
Shares are of all frames of the two test games. Needs the pipeline outputs and the video of Reading - Fulham:
  python demo/make_camera_views_figure.py      -> demo/figures/camera_views.png
"""
import sys
from pathlib import Path
import cv2, numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # run as python demo/make_camera_views_figure.py
from kicksight.paths import CALIB, SNBAS
from kicksight.export_results import LM, image_polylines

GAME, WIDE, CLOSE, W = "2019-10-01 - Reading - Fulham", 18350, 18600, 640
d = np.load(CALIB / GAME / "dense_H_vit_gate.npz"); f0 = int(d["f0"])
assert d["valid"][WIDE - f0] and not d["valid"][CLOSE - f0], "wide frame must be mapped, close-up rejected"
cap = cv2.VideoCapture(str(SNBAS / GAME / "720p.mp4"))


def frame(f):
    cap.set(cv2.CAP_PROP_POS_FRAMES, f); return cap.read()[1]


def caption(im, lines, colour):
    im = cv2.resize(im, (W, W * 9 // 16), interpolation=cv2.INTER_AREA)
    bar = np.full((70, W, 3), 30, np.uint8); cv2.rectangle(bar, (0, 0), (8, 70), colour, -1)
    for i, (t, s) in enumerate(lines):
        cv2.putText(bar, t, (20, 28 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX, s, (240, 240, 240), 1 + (i == 0), cv2.LINE_AA)
    return np.vstack([im, bar])


wide = frame(WIDE)
for r in image_polylines(d["H"][WIDE - f0]): cv2.polylines(wide, [np.int32(r)], False, LM, 2, cv2.LINE_AA)
GREEN, RED, GREY = (90, 200, 90), (80, 80, 230), (150, 150, 150)
panels = [caption(wide, [("Wide play: mapped to the pitch (66.8%)", 0.55),
                         ("another 0.9% of wide frames is still unmapped", 0.45)], GREEN),
          caption(frame(CLOSE), [("Close-up: rejected (27.1%)", 0.55),
                                 ("too little of the pitch in view to fit a camera", 0.45)], RED)]
text = np.full((W * 9 // 16, W, 3), 45, np.uint8)
for i, t in enumerate(["Not in the permitted clip, so not shown:", "", "Replay or another camera angle (2.8%)",
                       "  different camera, often slow motion", "", "Graphics, crowd, no players (2.3%)",
                       "  nothing on the pitch to place"]):
    cv2.putText(text, t, (24, 60 + 34 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230, 230, 230), 1 + (i == 0), cv2.LINE_AA)
panels.append(caption(text, [("Other views: no homography (5.1%)", 0.55),
                             ("events here are spotted from nearby wide frames", 0.45)], GREY))
out = Path(__file__).resolve().parent / "figures" / "camera_views.png"
assert cv2.imwrite(str(out), np.hstack(panels)); print(out)
