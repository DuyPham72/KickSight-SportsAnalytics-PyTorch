# Demo

Output of the final system on the two held-out test games. SoccerNet video may not be published in general: the only
broadcast pixels here are one 30 s clip and one frame, shown with the SoccerNet team's permission (see Credits in the main
README). Everything else is drawn from the system's own output: the fitted homography, keypoint landmarks, player and
ball positions and predicted actions, in the camera's view and on a top-down pitch.

| File | What it shows |
|---|---|
| `reading_fulham_broadcast.gif`, `reading_fulham_broadcast.mp4` | 30 s around a goal in Reading – Fulham. Left: the broadcast with the pitch model (cyan) drawn through the fitted homography, keypoint landmarks (white +) and team-coloured rings under the tracked players. Right: the same moment on the pitch. SoccerNet footage, shown with permission. |
| `reading_fulham_goal.gif`, `stoke_huddersfield_goal.gif` | 30 s around a goal, two views of the same moment. Left, the camera's view: pitch model drawn through the fitted homography, keypoint landmarks (cyan +), players. Right: players (team colours, referee yellow), ball (white), and every predicted pass / shot / goal with its score. Green = matches a labelled event within 1 s, red = false alarm, yellow = labelled event the system missed. "no calibration" = close-up or replay frame with no homography. |
| `predictions/*.json` | every predicted action on the full game, in SoccerNet `results_spotting.json` format (time, label, confidence) |
| `test_summary.md` | events found, false alarms and misses per game and class |
| `calibration_side_by_side.gif` | the same 20 s and the same detected players through per-frame calibration (the usual approach, left) and KickSight (right) |
| `figures/detection.png` | step 1 on one broadcast frame: boxes by class, track ids, each player's last 2 s (`python demo/make_detection_figure.py`; SoccerNet footage from the permitted clip) |
| `figures/homography_broadcast.png` | one broadcast frame placed on the pitch: 19 landmarks found, the pitch model fitted through them, players in the image and in metres (SoccerNet footage, shown with permission) |
| `figures/camera_stability.png` | per-frame calibration vs KickSight: where the image centre lands on the pitch over one test minute, jitter over both test games, cameras pointing far outside the pitch (`python demo/make_comparison.py`) |
| `figures/precision_recall.png` | what mAP@1 60.0 vs 70.5 means: pass precision-recall curves and average precision per class (`python demo/make_comparison.py`) |
| `figures/camera_views.png` | the broadcast camera views (wide, close-up, others) and which can be mapped to the pitch, with their share of the test frames (`python demo/make_camera_views_figure.py`; SoccerNet footage from the permitted clip) |
| `figures/homography.png` | the same frame without broadcast pixels: the 19 landmarks found, the pitch model fitted through them, and the players in camera view and in metres (`python demo/make_homography_figure.py`) |
| `figures/pipeline.png` | the three stages, what each uses and what each achieves (`python demo/make_pipeline_figure.py`) |
| `figures/why_pitch_coordinates.png` | the same action model on image pixels, per-frame calibration and KickSight (test macro-F1 and mAP@1) |
| `figures/pass_trace.png` | pass score over 5 seconds of a test game: one labelled pass, detected at 0.90 |
| `figures/motion_chain.png` | camera motion tracking filling a 4.6 s gap with no visible pitch lines |
| `figures/coverage.png` | share of frames with a homography per game, before and after motion tracking |
| `figures/runtime.png` | time per stage for 5 minutes of video (RTX 4070 Laptop) |

Make them again (needs the SN-BAS data and `python -m kicksight.pipeline` first):

```bash
python demo/make_comparison.py                                    # the three comparison files above
python -m kicksight.export_results --pitch-only --clip-sec 30    # -> outputs/exports/<game>/pitch.gif, results_spotting.json
python -m kicksight.export_results --broadcast --clip-sec 30 --games "2019-10-01 - Reading - Fulham"   # broadcast.mp4 / .gif
python -m kicksight.export_results                               # 3-minute overlay on the broadcast video (keep it local)
```
