# Soccer Ball-Action Spotting from Broadcast Video

KickSight finds every **pass**, **kick (shot)** and **goal** in a broadcast soccer video. It tracks the players and the
ball, works out where the camera is pointing to place them on the pitch in metres, and spots actions from those positions.

<p align="center"><img src="demo/reading_fulham_broadcast.gif" width="860"></p>

*30 s of the held-out test game Reading – Fulham. Left: the broadcast with the pitch model drawn through the fitted
homography, the keypoint landmarks (+) and the tracked players. Right: the same players on the pitch in metres.
Green banner = correct prediction, red = false alarm, yellow = missed. Video: SoccerNet, shown with permission (see [Credits](#credits)).*

## Results

Two held-out test games of SoccerNet SN-BAS-2025, never used for training or tuning:

| pass F1 | kick F1 | goal F1 | macro-F1 | mAP@1 | speed (RTX 4070 Laptop) |
|---|---|---|---|---|---|
| **0.870** | **0.618** | **0.800** | **0.763** | **70.5** | 2.75× faster than real time |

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

Over every frame of both test games, with the same detections and keypoints on both sides, KickSight puts players and
the camera in physically impossible places 11 to over 1,000 times less often, while keeping a camera on as many frames:

<p align="center"><img src="demo/figures/per_frame_vs_kicksight.png" width="900"></p>

### How the camera is tracked

PnLCalib solves a full camera (position, rotation, focal length) from the landmarks of a single frame. On its own that
solution is noisy, and it fails whenever only a few lines are visible. KickSight turns these single-frame solutions into
one smooth camera track in three steps.

**PTZ refit** ([`ptz_refit.py`](kicksight/calibration/ptz_refit.py))

1. **Split the video into shots.** A jump in the colour histogram between frames marks a cut, and nothing is carried across a cut.
2. **Fix the camera position.** A broadcast camera sits on a tripod, so its 3D position and roll are estimated once:
   the median over well-fitted frames, then refined jointly over up to 120 frames. A shot whose camera sits more than
   20 m away (for example behind the goal) gets its own position.
3. **Solve only pan, tilt and zoom per frame.** With the position fixed, each frame has 3 unknowns instead of 7, so a
   touchline and part of the centre circle are enough. The fit minimises, with a robust loss, the reprojection error
   of the detected landmarks and lines plus the distance from the white line pixels in the image to the pitch model.
   Each frame starts from the previous one (and a constant-pan prediction), so the fit follows the camera.
4. **Fit each shot forward and backward.** A frame is kept when both passes agree (within 0.6° pan, 0.35° tilt and
   3.5% zoom) or when it has strong evidence of its own.
5. **Gate every frame.** A frame is accepted only with at least 60% inlier landmarks, an RMS error under 5 px, and an
   uncertainty of the ground position under 1.5 m (propagated from 2 px of pixel noise). Frames that disagree with
   their neighbours by more than 1.5° pan, 0.7° tilt or 6% zoom are dropped as outliers.
6. **Smooth and fill.** Pan, tilt and log-zoom are smoothed with a local quadratic fit and interpolated across gaps of
   up to 1 s inside a shot.

**Camera motion tracking** ([`motion_tracking.py`](kicksight/calibration/motion_tracking.py)): for stretches with no
visible lines, such as the camera following play across plain grass.

1. **Track the static scene.** Mask out the players, find up to 400 Shi–Tomasi corners on the grass texture, ad boards
   and crowd, and follow them to the next frame with pyramidal Lucas–Kanade optical flow. Only points that track back
   to within 0.7 px are kept.
2. **Fit the camera motion.** Because the camera only rotates and zooms, every static point moves by the same
   3-parameter warp, whatever its distance. The pan, tilt and zoom change is fitted robustly. A step counts only if at
   least 25 points (and at least half of them) agree within 1.5 px.
3. **Chain and close.** Steps are chained forward from the last calibrated frame and backward from the next one. If the
   forward chain lands within 2 m of the next calibrated frame, the two chains are blended across the gap. Otherwise
   up to 20 s next to each calibrated frame is filled from one side only. A chain stops by itself at a cut.

<p align="center">
  <img src="demo/figures/motion_chain.png" width="640"><br>
  <em>Camera motion tracking fills a 4.6 s gap with no visible pitch lines; the forward and backward chains agree within 0.11°.</em>
</p>

**Close-up gate** ([`closeup_gate.py`](kicksight/calibration/closeup_gate.py)): when players fill the screen (median box
at least 150 px tall over one second) and the frame has fewer than 8 line features of its own, its homography is
dropped instead of guessed. A missing camera costs the action model less than a wrong one.

## How it works

<p align="center"><img src="demo/figures/pipeline.png" width="900"></p>

1. **Detection & tracking:** YOLO26-m (TensorRT) finds players, goalkeepers, referees and the ball; ByteTrack links them over time.
2. **Camera calibration:** ViTPose-S finds pitch landmarks and PnLCalib turns them into a camera. One camera position is
   fitted per shot (PTZ refit), optical flow carries the camera through moments with no visible lines, and close-ups are rejected.
3. **Action spotting:** a Transformer reads 7 s of player and ball positions in metres; a 5-model ensemble scores passes
   and kicks, and a rule detects the ball crossing the goal line.

<p align="center"><img src="demo/figures/homography_broadcast.png" width="860"></p>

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
the frame in `demo/figures/homography_broadcast.png` are from the [SoccerNet](https://www.soccer-net.org/) Ball Action
Spotting 2025 dataset (Reading – Fulham, English Championship, 1 October 2019). They are shown with the permission of
the SoccerNet team. All rights to the footage remain with its owners; it may not be reused from this repository. To
work with the full dataset, sign the [SoccerNet NDA](https://www.soccer-net.org/data).
