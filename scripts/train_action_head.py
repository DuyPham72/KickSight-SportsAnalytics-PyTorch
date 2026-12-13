"""Train the five action models (one per held-out training game) and tune their thresholds.

  python scripts/train_action_head.py      -> weights/action_head/fold_<i>/best.pt, weights/action_head/snbas_eval.json

Needs the calibration of the seven SN-BAS games (python -m kicksight.pipeline) and the SoccerTrack halves
(python -m kicksight.actions.soccertrack). Fold i trains on SoccerTrack + four of the five training games and selects
its checkpoint on the fifth; the two test games are only scored at the end (evaluate.py, thresholds tuned on the five).
"""
import subprocess, sys
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # run as python scripts/<name>.py
from kicksight.paths import ACTIONS, ROOT

TRAIN = ["2019-10-01 - Leeds United - West Bromwich", "2019-10-01 - Hull City - Sheffield Wednesday", "2019-10-01 - Brentford - Bristol City",
         "2019-10-01 - Blackburn Rovers - Nottingham Forest", "2019-10-01 - Middlesbrough - Preston North End"]
TEST = ["2019-10-01 - Reading - Fulham", "2019-10-01 - Stoke City - Huddersfield Town"]
DENSE = "dense_H_vit_gate.npz"


def run(args):
    print(">", " ".join(map(str, args)), flush=True); subprocess.run([sys.executable, "-m", *map(str, args)], check=True, cwd=ROOT)


if __name__ == "__main__":
    for i, val in enumerate(TRAIN):
        if (ACTIONS / f"fold_{i}" / "best.pt").exists(): continue
        run(["kicksight.actions.train", "--out", ACTIONS / f"fold_{i}", "--temporal-layers", 5, "--window", 175, "--d-model", 192,
             "--dense-name", DENSE, "--epochs", 30, "--snbas-train", *[g for g in TRAIN if g != val], "--snbas-val", val])
    run(["kicksight.actions.evaluate", "--ckpt", *[ACTIONS / f"fold_{i}" / "best.pt" for i in range(5)], "--val", *TRAIN, "--test", *TEST,
         "--modes", "pitch", "--dense-name", DENSE, "--out", ACTIONS / "snbas_eval.json"])
