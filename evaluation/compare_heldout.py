"""Out-of-fold comparison on the five non-test games (test games are never touched).

  python -m evaluation.compare_heldout name=prefix:tracks_root:dense_name [name=...]
  python -m evaluation.compare_heldout final=fold:outputs/tracks:dense_H_vit_gate.npz      # the final system
  ensemble of model sets, each on its own calibration (probabilities averaged per game): join specs with "+"

Models are weights/action_head/<prefix>_0..4/best.pt. Each game is scored by the fold that did not train on it;
thresholds are tuned on the five games together.
"""
import sys, argparse, json, numpy as np, torch
from pathlib import Path
from kicksight.paths import ACTIONS, CALIB, EVAL, ROOT
from kicksight.actions import features as D
from kicksight.actions.model import ActionHead
from kicksight.actions import evaluate as E
G = ["2019-10-01 - Leeds United - West Bromwich", "2019-10-01 - Hull City - Sheffield Wednesday", "2019-10-01 - Brentford - Bristol City", "2019-10-01 - Blackburn Rovers - Nottingham Forest", "2019-10-01 - Middlesbrough - Preston North End"]


def member_probs(prefix, root, dense):
    """-> games (with labels) and out-of-fold probabilities of one model set on one calibration."""
    cks = [f"{prefix}_{i}" for i in range(5)]
    a = argparse.Namespace(tracks_root=ROOT / root, calib_root=CALIB, dense_name=dense); games, probs = [], []
    for n, c in zip(G, cks):
        ck = torch.load(ACTIONS / c / "best.pt", map_location="cuda", weights_only=False); assert n in str(ck["args"]["snbas_val"]), (n, c)
        m = ActionHead(num_fg_classes=3, **ck["arch"]).cuda(); m.load_state_dict(ck["model"])
        g = E.load_game(n, "pitch", a); games.append(g); probs.append(D.event_scores(m, g, "cuda"))
    return games, probs


if __name__ == "__main__":
    EVAL.mkdir(parents=True, exist_ok=True)
    res = {}
    for spec in sys.argv[1:]:
        tag, rest = spec.split("=", 1); members = [member_probs(*m.split(":")) for m in rest.split("+")]
        games = members[0][0]
        probs = [np.mean([mp[1][i] for mp in members], 0) for i in range(len(G))]   # labels are the same; only calibration differs
        cfg = [E.tune(games, probs, c) for c in (0, 1)] + [E.DEFAULT]; s = E.score(games, probs, cfg); pc = s["per_class"]
        per = [E.score([g], [p], cfg)["per_class"] for g, p in zip(games, probs)]
        res[tag] = {"cfg": cfg, **s}
        print(f"{tag}: pass {pc['pass']['F1']} (P {pc['pass']['P']} R {pc['pass']['R']}) kick {pc['kick']['F1']} goal {pc['goal']['F1']} | mean(pass,kick) {(pc['pass']['F1'] + pc['kick']['F1']) / 2:.3f} | cfg {cfg}")
        print("   per game pass/kick: " + "  ".join(f"{n[13:19]} {x['pass']['F1']}/{x['kick']['F1']}" for n, x in zip(G, per)), flush=True)
        np.savez_compressed(EVAL / f"oof_{tag}.npz", **{f"p{i}": p for i, p in enumerate(probs)})
    json.dump(res, open(EVAL / "oof_compare.json", "w"), indent=2, default=str)
