"""Every path KickSight reads or writes, relative to the repository root."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# datasets (not in git; see README "Data")
DATA = ROOT / "data"
SNBAS = DATA / "SoccerNet" / "SN-BAS-2025" / "england_efl" / "2019-2020"   # <game>/720p.mp4, Labels-ball.json
GSR = DATA / "SoccerNet" / "gamestate-2025"                                # SoccerNet game-state clips (evaluation)
CALIB_2023 = DATA / "SoccerNet" / "calibration-2023"                       # SoccerNet calibration (keypoint training)
SOCCERTRACK = DATA / "SoccerTrack-v2"                                      # SoccerTrack v2 ground truth (action training)
PITCH_POSE57 = DATA / "pitch_pose57"                                       # built by calibration/build_keypoint_dataset.py
ROBOFLOW = DATA / "roboflow" / "player_merged"                             # merged Roboflow detector dataset

PNLCALIB = ROOT / "third_party" / "PnLCalib"                               # git submodule: pitch model and camera solver

# model weights (not in git; scripts/download_weights.py)
WEIGHTS = ROOT / "weights"
DETECTOR = WEIGHTS / "detector" / "player_best.pt"                         # YOLO26-m; player_best.engine next to it
KEYPOINTS = WEIGHTS / "keypoints" / "vitpose_s" / "best.pt"                # ViTPose-S pitch keypoints; best.engine next to it
ACTIONS = WEIGHTS / "action_head"                                          # fold_0..4/best.pt + snbas_eval.json (thresholds)
HRNET = WEIGHTS / "pnlcalib"                                               # optional: PnLCalib's HRNets (--kp-model hrnet)

# everything the pipeline writes
OUTPUTS = ROOT / "outputs"
TRACKS = OUTPUTS / "tracks"              # <game>/tracks.csv, ball.csv
CALIB = OUTPUTS / "calibration"          # <game>/vit_raw.npz ... dense_H_vit_gate.npz
ST_FEATURES = OUTPUTS / "soccertrack"    # SoccerTrack halves in the action model's input format
GSR_OUT = OUTPUTS / "gsr"                # SoccerNet game-state evaluation
EXPORTS = OUTPUTS / "exports"            # demo videos, events.csv
EVAL = OUTPUTS / "evaluation"            # held-out comparison
RUNS = ROOT / "runs"                     # training runs (detector)
