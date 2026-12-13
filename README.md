# Soccer Ball-Action Spotting from Broadcast Video

KickSight finds every **pass**, **kick (shot)** and **goal** in a broadcast soccer video. It tracks the players and the
ball, works out where the camera is pointing to place them on the pitch in metres, and spots actions from those positions.

<p align="center"><img src="demo/reading_fulham_goal.gif" width="860"></p>

*Test game Reading – Fulham. Left: camera view (pitch model through the fitted homography, landmarks +, players).
Right: the same players on the pitch. Green banner = correct prediction, red = false alarm, yellow = missed.
SoccerNet video may not be published, so the demo is drawn without its pixels.*

## Results

Two held-out test games of SoccerNet SN-BAS-2025, never used for training or tuning:

| pass F1 | kick F1 | goal F1 | macro-F1 | mAP@1 | speed (RTX 4070 Laptop) |
|---|---|---|---|---|---|
| **0.870** | **0.618** | **0.800** | **0.763** | **70.5** | 2.75× faster than real time |

Full experiment log: [docs/RESULTS.md](docs/RESULTS.md). More demos and figures: [demo/](demo/).

## What makes it different

**1. Actions are spotted from pitch positions, not pixels.** Same action model, only the input changes:

<p align="center"><img src="demo/figures/why_pitch_coordinates.png" width="720"></p>

**2. The camera is tracked as one smoothly moving camera, not re-solved on every frame.** Per-frame calibration throws
players tens of metres off whenever few pitch lines are visible (22 impossible jumps in one test minute; KickSight: 0).

<p align="center"><img src="demo/calibration_side_by_side.gif" width="720"></p>

## How it works

<p align="center"><img src="demo/figures/pipeline.png" width="900"></p>

1. **Detection & tracking:** YOLO26-m (TensorRT) finds players, goalkeepers, referees and the ball; ByteTrack links them over time.
2. **Camera calibration:** ViTPose-S finds pitch landmarks and PnLCalib turns them into a camera. One camera position is
   fitted per shot (PTZ refit), optical flow carries the camera through moments with no visible lines, and close-ups are rejected.
3. **Action spotting:** a Transformer reads 7 s of player and ball positions in metres; a 5-model ensemble scores passes
   and kicks, and a rule detects the ball crossing the goal line.

<p align="center"><img src="demo/figures/homography.png" width="860"></p>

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
kicksight/      detection/ · calibration/ · actions/ · pipeline.py (video → events)
evaluation/     extra evaluations on SoccerNet Game State
scripts/        downloads, action-model training
demo/           demo GIFs, figures and the scripts that make them
docs/           full experiment log
tests/          44 unit tests
third_party/    PnLCalib (git submodule)
```

## License

[MIT](LICENSE). PnLCalib is a separate submodule under GPL-2.0. Trained weights follow the terms of their training
data (SoccerNet: non-commercial research only). Built on [PnLCalib](https://github.com/mguti97/PnLCalib),
[Ultralytics](https://github.com/ultralytics/ultralytics), [timm](https://github.com/huggingface/pytorch-image-models)
and [SoccerNet](https://www.soccer-net.org/).
