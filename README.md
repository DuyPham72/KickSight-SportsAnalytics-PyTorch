# Soccer Ball-Action Spotting from Broadcast Video

KickSight finds every **pass**, **kick (shot)** and **goal** in a broadcast soccer video. It tracks the players and the
ball, works out where the camera is pointing to place them on the pitch in metres, and spots actions from those positions.

<p align="center"><img src="demo/reading_fulham_broadcast.gif" width="860"></p>

*30 s of the held-out test game Reading – Fulham. Left: the broadcast with the pitch model drawn through the fitted
homography, the keypoint landmarks (+) and the tracked players. Right: the same players on the pitch in metres.
Green banner = correct prediction, red = false alarm, yellow = missed. Video: SoccerNet, shown with permission (see [Credits](#credits)).*

## Results

Two held-out test games of SoccerNet SN-BAS-2025, never used for training or tuning:

| | pass F1 | kick F1 | goal F1 | macro-F1 | mAP@1 | speed (RTX 4070 Laptop) |
|---|---|---|---|---|---|---|
| **KickSight** | **0.870** | 0.618 | **0.800** | **0.763** | **70.5** | 2.75× faster than real time |
| same action model, per-frame calibration | 0.801 | 0.620 | 0.769 | 0.730 | 60.0 | |

**What the numbers mean**

- **F1 (per class)** balances precision (how many predicted events are real) and recall (how many real events are
  found). A prediction counts as correct only if it is within **1 second** of the labelled event. 0.870 for pass means
  most of the 2,057 test passes are found with few false alarms. Kicks (shots, 44 in the test games) look
  like hard passes, so they are the hardest class; there are only 6 goals.
- **macro-F1** is the plain average of the three F1 scores. Every class counts equally, so the handful of goals and
  shots weigh as much as the thousands of passes: a model cannot score well by being good at passes alone.
- **mAP@1** is SoccerNet's official metric for this task, computed with SoccerNet's own evaluator. It ranks all
  predictions by confidence and measures how well real events are ranked above false ones (average precision, 1 s
  tolerance, averaged over the classes). It needs no decision threshold, so it shows the quality of the scores
  themselves. The +10.5 points over per-frame calibration come only from the camera model: same detections, same
  action model.
- **Speed** is the whole pipeline (detection, calibration, action spotting) on one laptop GPU: 5 minutes of video in
  109 s. It can run live on a broadcast.

With 44 shots and 6 goals, one more or one fewer changes those F1 scores a lot; pass F1 and mAP@1 are the most
reliable numbers.

**Per-frame calibration vs KickSight**

Both start from the same landmarks (ViTPose-S) on the same frames and feed the same action model. Per-frame calibration
fits a new, independent camera to every frame. KickSight fits one fixed camera position per shot, lets only pan, tilt
and zoom change from frame to frame, follows the camera with optical flow between frames with lines, and rejects
close-ups. What that changes:

| | per-frame calibration | KickSight |
|---|---|---|
| frames with a camera (test games) | 65.6% | 66.8% |
| jitter: jump of the image centre on the pitch in 0.2 s, median / worst 1% | 0.34 m / 83.5 m | 0.14 m / 1.6 m |
| 0.2 s steps with a jump over 5 m (no real camera moves that fast) | 5.4% | 0.1% |
| frames where the camera points more than 5 m outside the pitch | 0.87% | <0.01% |
| passes found at 90% precision (test games) | 69% | 84% |
| validation games, pass / kick / goal F1 | 0.678 / 0.506 / 0.400 | 0.775 / 0.576 / 0.429 |
| test games, mAP@1 | 60.0 | 70.5 |

<p align="center"><img src="demo/figures/camera_stability.png" width="900"></p>

*Left: where the centre of the image lands on the pitch over one test minute. KickSight (green) follows the play the
way a camera operator pans; per-frame calibration (grey) mostly agrees but keeps jumping to the other half of the pitch
or off it for a frame. Middle: over both test games, 1 step in 20 jumps more than 5 m in 0.2 s with per-frame
calibration, 1 in 1,000 with KickSight. Right: per-frame calibration points the camera far outside the pitch on almost
1 frame in 100.*

Every such jump moves all players and the ball at once. A pass is the ball moving quickly from one player to another,
so a jump looks like a pass that did not happen, and fast ball movement, the main sign of a real pass, becomes less
reliable.

<p align="center"><img src="demo/figures/precision_recall.png" width="860"></p>

*Same action model and same test games; only the calibration changes. Left: if 9 out of 10 predicted passes must be
real, KickSight finds 84% of the 2,057 passes and per-frame calibration 69%, about 300 more passes found at the same
error rate. Right: mAP@1 is the mean of the three average precisions; KickSight is higher for every class.*

The test F1 scores look closer (macro-F1 0.763 vs 0.730) for three reasons. F1 is measured at one decision threshold,
chosen on the validation games, and that threshold absorbs part of the noise. A prediction may be up to 1 s off, which
forgives small timing errors. And the test games have only 44 shots and 6 goals, so kick and goal F1 move with one
event either way. The measures that use all predictions and many events show the difference: pass AP 76.5 → 86.2,
mAP@1 60.0 → 70.5, and pass F1 on the 5 validation games +0.10.

**Tried and not adopted.** A second model that reads the broadcast pixels (a small CNN, 5 folds like the action
model), blended into the pass and kick scores, found one more shot on the test games (macro-F1 0.769 vs 0.763, mAP@1
70.8 vs 70.5). That is well within the noise, and it would roughly double the run time, so KickSight uses positions
only.

Full experiment log: [docs/RESULTS.md](docs/RESULTS.md). More demos and figures: [demo/](demo/).

## What makes KickSight different

Typical ball-action spotting models read the broadcast image directly, and systems that do place players on the pitch
usually calibrate the camera on each frame on its own. KickSight does two things differently.

**1. It spots actions from positions on the pitch, not from pixels.** A pass looks different in pixels every time the
camera pans or zooms, but on the pitch in metres it is always the same: the ball leaves one player and reaches another.
Given the same action model, pitch coordinates are what make the difference:

<p align="center"><img src="demo/figures/why_pitch_coordinates.png" width="760"></p>

**2. It treats the broadcast camera as one camera that moves smoothly, not a new camera on every frame.** Calibrating
each frame on its own fails whenever few pitch lines are visible: players jump tens of metres or vanish for a frame.
KickSight fits one camera position per shot, solves only pan, tilt and zoom per frame, follows the camera with optical
flow where no lines are visible, and rejects close-ups it cannot support.

<p align="center">
  <img src="demo/calibration_side_by_side.gif" width="760"><br>
  <em>The same 20 s, same detected players, through each calibration (no smoothing on either side). Left: per-frame
  calibration throws players off the pitch or loses them. Right: KickSight.</em>
</p>

## How it works

<p align="center"><img src="demo/figures/pipeline.png" width="900"></p>

**1. Detection & tracking.** YOLO26-m (TensorRT) finds players, goalkeepers, referees and the ball; ByteTrack links
them over time.

<p align="center"><img src="demo/figures/detection.png" width="760"><br>
<em>Boxes and track ids on one frame, with each player's path over the last 2 s.</em></p>

**2. Camera calibration.** ViTPose-S finds pitch landmarks and PnLCalib turns them into a camera. One camera position is
fitted per shot (PTZ refit), optical flow carries the camera through moments with no visible lines, and close-ups are rejected.

<p align="center"><img src="demo/figures/homography_broadcast.png" width="860"><br>
<em>Landmarks found in the frame, the pitch model fitted through them (H), and the players placed on the pitch in metres.</em></p>

A broadcast does not always show the main wide camera. Only wide play can be mapped to the pitch; the other views are
left without a homography rather than given a wrong one:

<p align="center"><img src="demo/figures/camera_views.png" width="900"><br>
<em>Share of all frames of the two test games. About 1 test pass in 20 (104 of 2,057) happens during a close-up. With
no positions on the pitch there, many of them are missed.</em></p>

**3. Action spotting.** A Transformer reads 7 s of player and ball positions in metres; a 5-model ensemble scores passes
and kicks, and a rule detects the ball crossing the goal line.

<p align="center"><img src="demo/figures/pass_trace.png" width="720"><br>
<em>The pass score over 5 s of a test game: the labelled pass is found at 0.90.</em></p>

## Quick start

```bash
git clone --recursive https://github.com/DuyPham72/KickSight-SportsAnalytics-PyTorch
cd KickSight-SportsAnalytics-PyTorch
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python scripts/download_weights.py       # 177 MB from the Releases page; or: download_weights.py path/to/weights.zip
```

Run on your own video (720p, 25 fps, saved as `<folder>/<name>/720p.mp4`):

```bash
python -m kicksight.pipeline --video-root <folder> --live
```

Events are written to `outputs/tracks/<name>/live/events.json`. Optional, 2–3× faster: `pip install tensorrt-cu12 onnx onnxslim`,
then `python -m kicksight.detection.export_engine` and `python -m kicksight.calibration.export_vitpose_engine`.

Tests: `python -m unittest discover -s tests`

## Reproduce the results

Needs SN-BAS-2025 (sign the [SoccerNet NDA](https://www.soccer-net.org/data), put your Hugging Face token in `.env`):

```bash
python scripts/download_snbas.py         # -> data/SoccerNet/SN-BAS-2025, unzip in place
python -m kicksight.pipeline             # detection + calibration of the 7 games
python -m kicksight.actions.evaluate --ckpt weights/action_head/fold_{0,1,2,3,4}/best.pt --modes pitch \
    --val "<5 training games>" --test "2019-10-01 - Reading - Fulham" "2019-10-01 - Stoke City - Huddersfield Town"
python scripts/train_action_head.py      # optional: retrain the 5 action models (needs SoccerTrack v2)
```

## Data

No data is included. Download what you need into `data/`; the expected paths are in [`kicksight/paths.py`](kicksight/paths.py).

| Dataset | Used for |
|---|---|
| [SoccerNet SN-BAS-2025](https://huggingface.co/datasets/SoccerNet/SN-BAS-2025) | action labels: 5 training + 2 test games (required) |
| [SoccerNet Game State](https://github.com/SoccerNet/sn-gamestate) | evaluating detection and pitch positions |
| [SoccerNet Calibration 2023](https://github.com/SoccerNet/sn-calibration) | training the keypoint network |
| [SoccerTrack v2](https://huggingface.co/datasets/atomscott/soccertrack-v2) | extra training data for the action model |
| [Roboflow soccer datasets](https://universe.roboflow.com/roboflow-jvuqo/football-players-detection-3zvbc) | training the detector |

The 12 SN-BAS classes are mapped to 3: PASS, HIGH PASS, CROSS, THROW IN → pass; SHOT → kick; GOAL → goal.

## Project structure

```
kicksight/
├── pipeline.py                 # video -> tracks + calibration (+ --live action spotting)
├── export_results.py           # SoccerNet-format predictions, events.csv, demo clips for the test games
├── paths.py                    # every path the project reads or writes
├── detection/
│   ├── detect_track.py         # YOLO26 + ByteTrack -> tracks.csv, ball.csv
│   ├── train_detector.py       # fine-tune YOLO26-m
│   └── export_engine.py        # TensorRT engine for the detector
├── calibration/
│   ├── keypoint_calib.py       # pitch landmarks + PnLCalib per sampled frame
│   ├── keypoint_models.py      # ViTPose-S / HRNet keypoint networks
│   ├── ptz_refit.py            # one camera position per shot, pan/tilt/zoom per frame
│   ├── motion_tracking.py      # optical-flow camera tracking across gaps
│   ├── closeup_gate.py         # reject unsupported close-up frames
│   ├── build_keypoint_dataset.py, train_keypoints.py
│   └── trt_engine.py, export_vitpose_engine.py
└── actions/
    ├── features.py             # tracks + homography -> pitch-coordinate windows
    ├── model.py                # ActionHead (Transformer)
    ├── soccertrack.py          # SoccerTrack v2 -> training halves
    ├── train.py, evaluate.py   # one fold; ensemble scoring + threshold tuning
    ├── video.py                # experimental pixel model for pass/kick (not used; see Results)
    └── live.py                 # spot actions on a growing video
evaluation/                     # SoccerNet-GSR detection / role / minimap checks, coverage, held-out comparison
scripts/                        # downloads and the 5-fold training run
demo/                           # demo GIFs, figures, predictions, and the scripts that make them
docs/RESULTS.md                 # full experiment log
tests/test_pipeline.py          # 44 unit tests
third_party/PnLCalib            # git submodule (GPL-2.0)
```

## License

[MIT](LICENSE). PnLCalib is a separate submodule under GPL-2.0. Trained weights follow the terms of their training
data (SoccerNet: non-commercial research only). Built on [PnLCalib](https://github.com/mguti97/PnLCalib),
[Ultralytics](https://github.com/ultralytics/ultralytics), [timm](https://github.com/huggingface/pytorch-image-models)
and [SoccerNet](https://www.soccer-net.org/).

## Credits

The 30-second broadcast clip in the demo (`demo/reading_fulham_broadcast.gif`, `demo/reading_fulham_broadcast.mp4`) and
the frames in `demo/figures/homography_broadcast.png`, `demo/figures/detection.png` and `demo/figures/camera_views.png` (the latter two taken from that clip) are from the [SoccerNet](https://www.soccer-net.org/) Ball Action
Spotting 2025 dataset (Reading – Fulham, English Championship, 1 October 2019). They are shown with the permission of
the SoccerNet team. All rights to the footage remain with its owners; it may not be reused from this repository. To
work with the full dataset, sign the [SoccerNet NDA](https://www.soccer-net.org/data).
