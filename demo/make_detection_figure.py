"""Step 1 of the pipeline on one broadcast frame: YOLO26 boxes by class, ByteTrack ids, and each track's last 2 s.

The frame is from the 30 s Reading - Fulham clip shown with SoccerNet's permission (see Credits in the README).
Needs the pipeline outputs and the video of Reading - Fulham:
  python demo/make_detection_figure.py      -> demo/figures/detection.png
"""
import sys
from pathlib import Path
import cv2, numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # run as python demo/make_detection_figure.py
from kicksight.paths import SNBAS, TRACKS
from kicksight.actions import features as D
from kicksight.export_results import TEAM, WHITE, team_of_tracks, vote_class

GAME, F, TRAIL = "2019-10-01 - Reading - Fulham", 18300, 50   # 12:12, inside the permitted clip; 2 s trails
t = pd.read_csv(TRACKS / GAME / "tracks.csv"); t = vote_class(t[(t.frame > F - 250) & (t.frame <= F + 250) & t.class_id.isin([1, 2, 3])])
team = team_of_tracks(SNBAS / GAME / "720p.mp4", t, F - 250, F + 250)
b = pd.read_csv(TRACKS / GAME / "ball.csv")
b = b[D.select_ball_track(b.frame.values, np.c_[(b.x1 + b.x2) / 2, (b.y1 + b.y2) / 2], b.conf.values)]
cap = cv2.VideoCapture(str(SNBAS / GAME / "720p.mp4")); cap.set(cv2.CAP_PROP_POS_FRAMES, F); im = cap.read()[1]
col = lambda r: TEAM[3] if r.class_id == 3 else TEAM[team.get(int(r.track_id), 2)]
past = t[(t.frame > F - TRAIL) & (t.frame <= F)]
for tid, d in past.groupby("track_id"):                         # where each tracked person's feet were
    if tid >= 0 and (d.frame == F).any():
        cv2.polylines(im, [np.int32(np.c_[(d.x1 + d.x2) / 2, d.y2])], False, col(d.iloc[-1]), 2, cv2.LINE_AA)
for r in t[t.frame == F].itertuples():
    c = col(r); cv2.rectangle(im, (int(r.x1), int(r.y1)), (int(r.x2), int(r.y2)), c, 2)
    lab = ("GK " if r.class_id == 1 else "REF " if r.class_id == 3 else "") + f"#{int(r.track_id)}"
    (w, h), _ = cv2.getTextSize(lab, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
    cv2.rectangle(im, (int(r.x1), int(r.y1) - h - 6), (int(r.x1) + w + 4, int(r.y1)), c, -1)
    cv2.putText(im, lab, (int(r.x1) + 2, int(r.y1) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
for r in b[b.frame == F].itertuples():
    cv2.circle(im, (int((r.x1 + r.x2) / 2), int((r.y1 + r.y2) / 2)), 10, WHITE, 2, cv2.LINE_AA)
out = Path(__file__).resolve().parent / "figures" / "detection.png"
assert cv2.imwrite(str(out), im); print(out)
