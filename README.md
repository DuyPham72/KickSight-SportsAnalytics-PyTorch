# Soccer Ball-Action Spotting from Broadcast Video

KickSight watches a broadcast soccer video and marks the moment of every **pass**, **kick (shot)** and **goal**.
It finds the players and the ball, works out where the camera is pointing so that every position can be placed on the
pitch in metres, and spots the actions from those pitch positions over time.

Trained and evaluated on the SoccerNet Ball Action Spotting 2025 data (SN-BAS-2025, English Championship).

## Results

Two held-out test games (Reading – Fulham, Stoke City – Huddersfield Town), never used for training or tuning:

| | pass F1 | kick F1 | goal F1 | macro-F1 | mAP@1 |
|---|---|---|---|---|---|
| KickSight | **0.870** | **0.618** | **0.800** | **0.763** | **70.5** |

- **Speed:** 109 s for 5 minutes of 720p video on an RTX 4070 Laptop GPU, 2.75× faster than the video plays.
- **Pitch registration:** on SoccerNet-GSR (58 clips with ground-truth positions), 94.7% of player boxes get a pitch
  position, median error 0.39 m.
- **Camera coverage:** 66.8% of all test frames get a homography (the rest are close-ups and replays, which are
  rejected on purpose).

The full experiment log (every variant tried, ablations, what was dropped and why) is in [docs/RESULTS.md](docs/RESULTS.md).

## Demo

<p align="center">
  <img src="demo/reading_fulham_goal.gif" width="860"><br>
  <em>30 s of the Reading – Fulham test game, drawn from the system's output. Left: the camera's view, with the pitch model
  drawn through the fitted homography, the keypoint landmarks (+) and the players. Right: the same players on the pitch in
  metres. Banners: every predicted pass and goal with its score; green = matches a labelled event, red = false alarm,
  yellow = missed.</em>
</p>

The broadcast video is under the SoccerNet NDA, so the demo is drawn without its pixels. More in [demo/](demo/):
a second test game, the predictions for both full games in SoccerNet format, and the per-class counts.

<p align="center"><img src="demo/figures/pass_trace.png" width="720"></p>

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

<p align="center"><img src="demo/figures/why_stable_calibration.png" width="760"></p>

Over this test minute, per-frame calibration makes 22 impossible jumps (more than 10 m between consecutive frames);
KickSight makes none, and has a camera on 98.6% of frames instead of 95.3%. On the test games this raises the action
model's mAP@1 from 60.0 to 70.5 (figure above).

## How it works

<p align="center"><img src="demo/figures/pipeline.png" width="900"></p>

1. **Detection and tracking** (`kicksight/detection`). YOLO26-m fine-tuned on five merged Roboflow soccer datasets
   (about 6,600 images), run as a TensorRT FP16 engine, with ByteTrack for player identities.
2. **Camera calibration** (`kicksight/calibration`). A ViTPose-S network finds up to 57 pitch landmarks (line
   crossings, circle points). PnLCalib turns them into a camera. Because a broadcast camera only pans, tilts and zooms
   from a fixed spot, one camera position is fitted per shot and each frame only solves pan, tilt and zoom (**PTZ
   refit**). Where no landmarks are visible, **camera motion tracking** carries the camera across the gap: players are
   masked, Shi–Tomasi corners on the grass are followed with Lucas–Kanade optical flow (forward–backward checked), and a
   robust fit gives the pan/tilt/zoom change per frame; chains from both ends of the gap are blended. A **close-up gate**
   drops frames where the fit has nothing to stand on.

   <p align="center"><img src="demo/figures/homography.png" width="860"></p>
3. **Action spotting** (`kicksight/actions`). Every player and the ball become pitch coordinates. A Transformer
   reads 7-second windows of them and scores each frame for pass and kick; goals come from the ball crossing the goal
   line. Five models (one per held-out training game) are averaged, and thresholds are tuned on the training games.
   Each model trains on SoccerTrack v2 (10 matches with ground-truth positions and events) plus four broadcast games.

<p align="center">
  <img src="demo/figures/motion_chain.png" width="640"><br>
  <em>Camera motion tracking fills a 4.6 s gap with no visible pitch lines; forward and backward chains agree within 0.11°.</em>
</p>

<p align="center">
  <img src="demo/figures/coverage.png" width="440"> <img src="demo/figures/runtime.png" width="440">
</p>

## Project structure

```
kicksight/
├── pipeline.py                 # video -> tracks + calibration (+ --live action spotting)
├── export_results.py           # SoccerNet-format predictions, events.csv, overlay clips for the test games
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
tests/test_pipeline.py          # 44 unit tests
third_party/PnLCalib            # git submodule (GPL-2.0)
demo/                           # demo GIFs, comparison figures (make_comparison.py), predictions
docs/RESULTS.md                 # full experiment log
```

## Quick start

```bash
git clone --recursive https://github.com/DuyPham72/KickSight-SportsAnalytics-PyTorch
cd KickSight-SportsAnalytics-PyTorch
python -m venv .venv && .venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python scripts/download_weights.py                       # -> weights/ (177 MB)
```

The weights (`weights.zip` on the [Releases page](https://github.com/DuyPham72/KickSight-SportsAnalytics-PyTorch/releases))
hold the detector, the ViTPose-S keypoint network, the five action models and their thresholds: everything needed to
run on your own video. If the download fails, get `weights.zip` by hand and run
`python scripts/download_weights.py path/to/weights.zip`.

Optional, 2–3× faster: build TensorRT engines for your GPU (`pip install tensorrt-cu12 onnx onnxslim` first).

```bash
python -m kicksight.detection.export_engine
python -m kicksight.calibration.export_vitpose_engine
```

### Run on a video

Put each video at `<folder>/<name>/720p.mp4` (720p, 25 fps), then:

```bash
python -m kicksight.pipeline --video-root <folder>             # tracks + calibration -> outputs/
python -m kicksight.pipeline --video-root <folder> --live --chunk-sec 60   # also spot actions chunk by chunk
```

`--live` writes `outputs/tracks/<name>/live/events.json` with every pass, kick and goal found so far.

### Reproduce the results

The SoccerNet data needs the signed [SoccerNet NDA](https://www.soccer-net.org/data). Copy `.env.example` to `.env`,
add your Hugging Face token, then:

```bash
python scripts/download_snbas.py                 # SN-BAS-2025 -> data/SoccerNet/SN-BAS-2025 (unzip in place)
python -m kicksight.pipeline                    # the 7 games: detection + calibration
python -m kicksight.actions.evaluate --ckpt weights/action_head/fold_{0,1,2,3,4}/best.pt --modes pitch \
    --val "<5 training games>" --test "2019-10-01 - Reading - Fulham" "2019-10-01 - Stoke City - Huddersfield Town"
python -m kicksight.export_results              # predictions, events.csv and overlay clips -> outputs/exports
python -m kicksight.export_results --pitch-only --clip-sec 30    # the demo GIFs (camera view + pitch)
```

To retrain the action models: download SoccerTrack v2 (`atomscott/soccertrack-v2` on Hugging Face) into
`data/SoccerTrack-v2`, run `python -m kicksight.actions.soccertrack`, then `python scripts/train_action_head.py`.

### Tests

```bash
python -m unittest discover -s tests
```

## Data

No dataset is included in this repository: SoccerNet data is shared under an NDA, and the other sets are large. Download
them yourself into `data/` (gitignored). Only SN-BAS-2025 is needed to run the pipeline and score the test games; the
others are for retraining and the extra evaluations.

| Dataset | Used for | Where to get it |
|---|---|---|
| **SoccerNet SN-BAS-2025** (7 games, 12 ball-action classes) | action labels; 5 training and 2 test games | Hugging Face `SoccerNet/SN-BAS-2025` after signing the [SoccerNet NDA](https://www.soccer-net.org/data); `python scripts/download_snbas.py` |
| **SoccerNet Game State Reconstruction** (valid split, 58 clips) | evaluating detection, roles and pitch positions (`evaluation/`) | [sn-gamestate](https://github.com/SoccerNet/sn-gamestate) (`SoccerNet` pip package, task `gamestate-2025`) |
| **SoccerNet Calibration 2023** | training the ViTPose-S keypoint network | [sn-calibration](https://github.com/SoccerNet/sn-calibration) (`SoccerNet` pip package, task `calibration-2023`) |
| **SoccerTrack v2** (10 matches) | extra training data for the action head | Hugging Face `atomscott/soccertrack-v2`: the `gsr`, `ball` and `bas` folders |
| **Roboflow Universe soccer datasets** (5, merged) | training the detector | e.g. [football-players-detection](https://universe.roboflow.com/roboflow-jvuqo/football-players-detection-3zvbc); merged in YOLO format with classes `ball, goalkeeper, player, referee` |

Expected layout (all paths are set in [`kicksight/paths.py`](kicksight/paths.py)):

```
data/
├── SoccerNet/
│   ├── SN-BAS-2025/england_efl/2019-2020/<game>/720p.mp4, Labels-ball.json
│   ├── gamestate-2025/SNGS-<id>/img1/*.jpg, Labels-GameState.json
│   └── calibration-2023/{train,valid,test}_x/<split>/*.jpg, *.json, match_info.json
├── SoccerTrack-v2/
│   ├── gsr/<match>/<match>_<1st|2nd>.json
│   ├── ball/<match>_<1st|2nd>_ball.npz
│   └── bas/<match>/<match>_12_class_events.json
├── pitch_pose57/                   # built by python -m kicksight.calibration.build_keypoint_dataset
└── roboflow/player_merged/data.yaml, {train,valid,test}/images, labels
```

The 12 SN-BAS classes are mapped to 3 in code: PASS, HIGH PASS, CROSS, THROW IN -> pass; SHOT -> kick; GOAL -> goal; the rest are ignored
(see `kicksight/actions/features.py`).

## Acknowledgements

- [PnLCalib](https://github.com/mguti97/PnLCalib) (Gutiérrez-Pérez and Agudo): camera calibration from points and lines.
- [Ultralytics](https://github.com/ultralytics/ultralytics): YOLO26 and ByteTrack.
- [ViTPose](https://github.com/ViTAE-Transformer/ViTPose) via [timm](https://github.com/huggingface/pytorch-image-models).
- [SoccerNet](https://www.soccer-net.org/) for the data and the evaluation code.

## License

[MIT](LICENSE). PnLCalib (`third_party/PnLCalib`) is a separate git submodule under its own GPL-2.0 license; the datasets
and the trained weights follow the terms of the data they were trained on (SoccerNet: non-commercial research use).
