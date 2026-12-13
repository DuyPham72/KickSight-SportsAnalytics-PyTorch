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
| `figures/homography_broadcast.png` | one broadcast frame placed on the pitch: 19 landmarks found, the pitch model fitted through them, players in the image and in metres (SoccerNet footage, shown with permission) |
| `figures/homography.png` | the same frame without broadcast pixels: the 19 landmarks found, the pitch model fitted through them, and the players in camera view and in metres (`python demo/make_homography_figure.py`) |
| `figures/pipeline.png` | the three stages, what each uses and what each achieves (`python demo/make_pipeline_figure.py`) |
| `figures/why_pitch_coordinates.png` | the same action model on image pixels, per-frame calibration and KickSight (test macro-F1 and mAP@1) |
| `figures/per_frame_vs_kicksight.png` | per-frame calibration vs KickSight on every frame of both test games: players moving > 5 m in one frame, camera jumps > 10 m, steps faster than 12.5 m/s, players > 10 m off the pitch |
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
