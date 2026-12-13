"""Action spotting on the part of a video processed so far, (pipeline.py --live).

Writes <tracks_dir>/live/events.json: {"ready_frame": frames playable so far, "final": bool,
"events": [{"frame", "label", "score"}]}. Same five fold models, tuned thresholds and goal rule as the final system.
While more chunks are coming:
  * frames in the last HOLD frames are not playable yet: the model's windows there lack their right-hand context;
  * a goal is published only once the goal rule has seen its 130 s of lookahead (kick-off restart), so it can appear
    after its moment has been played.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import torch

from kicksight.paths import ACTIONS, ROOT
from kicksight.actions import features as D
from kicksight.actions.model import ActionHead

NAMES = ["PASS", "SHOT", "GOAL"]
HOLD = 100                     # frames (4 s): a 75-frame window plus margin
GOAL_LOOKAHEAD = 3250          # frames the goal rule reads after a candidate (kick-off within 130 s)
SCORES = ACTIONS / "snbas_eval.json"   # final system: ViTPose-S calibration


class Spotter:
    def __init__(self, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.cfg = [r for r in json.load(open(SCORES))["rows"] if r["postproc"] == "tuned on val"][0]["cfg"]
        self.models = []
        for k in range(5):
            ck = torch.load(ACTIONS / f"fold_{k}" / "best.pt", map_location=self.device, weights_only=False)
            m = ActionHead(num_fg_classes=3, **ck["arch"]).to(self.device); m.load_state_dict(ck["model"]); self.models.append(m.eval())

    def __call__(self, tracks_dir, dense_h, final):
        tracks_dir = Path(tracks_dir); d = np.load(dense_h); F = int(d["f0"]) + len(d["valid"])
        src = D.snbas_source(tracks_dir, F, mode="pitch", dense_h=dense_h)
        g = D.Game(tracks_dir.name, D.build_features(**src), [], None, F)
        with torch.no_grad():
            p = np.mean([D.frame_probs(m, g, self.device) for m in self.models], 0)
        p[:, 2] = D.goal_rule_score(g.feats)
        ready = F if final else max(0, F - HOLD)
        ev = []
        for c in range(3):
            for f, s in D.pick_peaks(p[:, c], *self.cfg[c]):
                if final or (f < ready if c < 2 else f + GOAL_LOOKAHEAD <= F):
                    ev.append(dict(frame=int(f), label=NAMES[c], score=round(float(s), 3)))
        out = dict(ready_frame=int(ready), final=bool(final), events=sorted(ev, key=lambda e: e["frame"]))
        live = tracks_dir / "live"; live.mkdir(exist_ok=True)
        tmp = live / "events.json.part"; tmp.write_text(json.dumps(out)); tmp.replace(live / "events.json")
        return out
