"""Evaluate a stage-2 checkpoint on SN-BAS under the held-out protocol.

  * thresholds / NMS are tuned per class on the validation games only, then frozen
  * test games are scored once: per-class P/R/F1 with TP/FP/FN, 3-class macro-F1
    (goal included), for both default and tuned post-processing
  * mAP@1 from the official SoccerNet evaluator with the reduced 3-class taxonomy
  * comparison rows: rule-based pass spotting, and feature variants selected with
    --modes (pitch = PnLCalib refined H, sparse = legacy keyframe H, image = no calibration)

  python -m kicksight.actions.evaluate --ckpt weights/action_head/fold_0/best.pt \
      --val "2019-10-01 - Middlesbrough - Preston North End" \
      --test "2019-10-01 - Reading - Fulham" "2019-10-01 - Stoke City - Huddersfield Town"
"""
from __future__ import annotations
import argparse, json, sys, tempfile
from pathlib import Path
import cv2, numpy as np, torch

from kicksight.paths import CALIB, ROOT, SNBAS, TRACKS
from kicksight.actions import features as D
from kicksight.actions.model import ActionHead

SNBAS = SNBAS
THRESH_GRID = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
NMS_GRID = [10, 25, 40, 60]
DEFAULT = (0.5, 25)


def load_game(name, mode, args):
    cap = cv2.VideoCapture(str(SNBAS / name / "720p.mp4")); F = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); cap.release()
    src = D.snbas_source(args.tracks_root / name, F, mode=mode,
                         dense_h=args.calib_root / name / args.dense_name,
                         sparse_h=args.tracks_root / name / "homographies.npz")
    return D.make_game(name, src, SNBAS / name / "Labels-ball.json")


def rule_pass_score(g):
    """Rule baseline: the ball changes direction while a player is next to it."""
    bf, bm = g.feats["ball_feat"], g.feats["ball_mask"]
    v = bf[:, 4:6] * np.array([D.PW, D.PH])                    # m/s
    k = 4; F = len(v); s = np.zeros(F, np.float32)
    c = np.cumsum(np.r_[np.zeros((1, 2)), v], 0)
    before = (c[k:F - k] - c[:F - 2 * k]) / k; after = (c[2 * k + 1:] - c[k + 1:F - k + 1]) / k
    nb, na = np.linalg.norm(before, axis=1), np.linalg.norm(after, axis=1)
    cos = (before * after).sum(1) / np.maximum(nb * na, 1e-6)
    turn = np.where((nb > 0.5) | (na > 0.5), (1 - cos) / 2, 0) * np.clip(na / 10.0, 0, 1)
    near = g.feats["player_feat"][:, 0, 6:8] * np.array([D.PW, D.PH])
    close = (np.linalg.norm(near, axis=1) < 2.5) & g.feats["player_mask"][:, 0]
    s[k:F - k] = turn * close[k:F - k] * bm[k:F - k]
    return s


def counts(games, probs, c, th, nms):
    tot = np.zeros(3, int)
    for g, p in zip(games, probs):
        tot += D.match_events([f for f, _ in D.pick_peaks(p[:, c] if p.ndim == 2 else p, th, nms)],
                              [f for f, cc in g.events if cc == c])
    return tot


def tune(games, probs, c):
    if not any(cc == c for g in games for _, cc in g.events):
        return DEFAULT                                         # no validation signal: keep defaults
    best, arg = -1.0, DEFAULT
    for th in THRESH_GRID:
        for nms in NMS_GRID:
            f1 = D.prf(*counts(games, probs, c, th, nms))[2]
            if f1 > best: best, arg = f1, (th, nms)
    return arg


def score(games, probs, cfg):
    per = {}
    for c, name in enumerate(D.FG_CLASSES):
        tp, fp, fn = counts(games, probs, c, *cfg[c]); p, r, f1 = D.prf(tp, fp, fn)
        per[name] = {"tp": int(tp), "fp": int(fp), "fn": int(fn), "P": round(p, 3), "R": round(r, 3), "F1": round(f1, 3)}
    return {"macro_f1_3cls": round(float(np.mean([v["F1"] for v in per.values()])), 3), "per_class": per}


def bootstrap_ci(games, probs, cfg, block=1500, n=2000, seed=0):
    """95% intervals by resampling one-minute blocks of the test games with replacement.
    Events in the same minute are correlated, so blocks (not events) are the unit."""
    cnt = []                                                   # per block: (3 classes, tp/fp/fn)
    for g, p in zip(games, probs):
        c = np.zeros((g.num_frames // block + 1, 3, 3), int)
        for k in range(3):
            pr, hit, gt, used = D.match_flags([f for f, _ in D.pick_peaks(p[:, k], *cfg[k])], [f for f, cc in g.events if cc == k])
            for f, h in zip(pr, hit): c[f // block, k, 0 if h else 1] += 1
            for f, u in zip(gt, used): c[f // block, k, 2] += (not u)
        cnt.append(c)
    cnt = np.concatenate(cnt); rng = np.random.default_rng(seed); out = []
    for _ in range(n):
        t = cnt[rng.integers(0, len(cnt), len(cnt))].sum(0)
        f1 = [D.prf(*t[k])[2] for k in range(3)]; out.append(f1 + [float(np.mean(f1))])
    lo, hi = np.percentile(np.array(out), [2.5, 97.5], axis=0)
    return {n_: [round(float(a), 3), round(float(b), 3)] for n_, a, b in zip(D.FG_CLASSES + ["macro_f1_3cls"], lo, hi)}


def official_map_at1(games, probs, nms_cfg):
    """mAP@1 via SoccerNet's evaluator (official matching + AP) on PASS/SHOT/GOAL."""
    from SoccerNet.Evaluation.ActionSpotting import evaluate
    ev = {"PASS": 0, "SHOT": 1, "GOAL": 2}; names = ["PASS", "SHOT", "GOAL"]
    with tempfile.TemporaryDirectory() as td:
        gt, pr = Path(td) / "gt", Path(td) / "pred"
        for gi, (g, p) in enumerate(zip(games, probs)):
            gd = f"game{gi}"; (gt / gd).mkdir(parents=True); (pr / gd).mkdir(parents=True)
            mk = lambda f: f"1 - {int(f / 25) // 60:02d}:{int(f / 25) % 60:02d}"
            json.dump({"annotations": [{"gameTime": mk(f), "label": names[c], "position": str(int(f * 40)),
                                        "visibility": "visible"} for f, c in g.events]},
                      open(gt / gd / "Labels-ball.json", "w"))
            preds = [{"gameTime": mk(f), "label": names[c], "position": str(int(f * 40)), "half": "1",
                      "confidence": float(s)} for c in range(3) for f, s in D.pick_peaks(p[:, c], 0.02, nms_cfg[c][1])]
            json.dump({"predictions": preds}, open(pr / gd / "results_spotting.json", "w"))
        r = evaluate(SoccerNet_path=str(gt), Predictions_path=str(pr), prediction_file="results_spotting.json",
                     label_files="Labels-ball.json", version=2, framerate=25, metric="at1",
                     dataset=None, EVENT_DICTIONARY=ev)
    return {"mAP@1": round(100 * float(r["a_mAP"]), 2),
            "AP@1": {n.lower(): round(100 * float(v), 2) for n, v in zip(names, r["a_mAP_per_class"])}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, nargs="+", required=True, help="several = cross-validation ensemble: test games use the mean, "
                    "each validation game is scored only by the models that did not train on it")
    ap.add_argument("--val", nargs="+", required=True); ap.add_argument("--test", nargs="+", required=True)
    ap.add_argument("--modes", nargs="+", default=["pitch", "sparse", "image"])
    ap.add_argument("--tracks-root", type=Path, default=TRACKS)
    ap.add_argument("--calib-root", type=Path, default=CALIB)
    ap.add_argument("--dense-name", default="dense_H_vit_gate.npz")
    ap.add_argument("--learned-goal", action="store_true", help="use the network's goal output instead of the geometric rule")
    ap.add_argument("--fallback-ckpt", type=Path, default=None, help="image-mode checkpoint used where no homography exists")
    ap.add_argument("--fallback-scale", type=float, default=0.7)
    ap.add_argument("--video-dir", type=Path, default=None, help="video-branch scores, <dir>/<game>.npy (kicksight/actions/video.py)")
    ap.add_argument("--video-weight", type=float, nargs="+", default=[0.0], help="late fusion: pass/kick = (1 - w) * positions + w * video; "
                    "one weight for both or two (pass, kick)")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    models = []                                                 # (model, games it was validated on, i.e. did not train on)
    for path in args.ckpt:
        ck = torch.load(path, map_location=args.device, weights_only=False)
        assert ck.get("schema_version") == D.SCHEMA_VERSION, "checkpoint was trained on a different feature schema"
        m = ActionHead(num_fg_classes=3, **ck.get("arch", {})).to(args.device); m.load_state_dict(ck["model"]); m.eval()
        models.append((m, str(ck.get("args", {}).get("snbas_val", ""))))

    def ensemble(g):
        use = [m for m, held in models if g.name in held] if len(models) > 1 else []
        use = use or [m for m, _ in models]
        p = np.mean([D.frame_probs(m, g, args.device) for m in use], 0).astype(np.float32)
        if not args.learned_goal: p[:, 2] = D.goal_rule_score(g.feats)
        return p
    fb = None
    if args.fallback_ckpt:                  # image-coordinate model for frames without a homography
        fk = torch.load(args.fallback_ckpt, map_location=args.device, weights_only=False)
        fb = ActionHead(num_fg_classes=3, **fk.get("arch", {})).to(args.device); fb.load_state_dict(fk["model"]); fb.eval()

    def scores(games, mode):
        out = [ensemble(g) for g in games]
        if args.video_dir is not None and max(args.video_weight) > 0:
            w = np.resize(np.float32(args.video_weight), 2)
            for g, p in zip(games, out):
                v = np.load(args.video_dir / f"{g.name}.npy").astype(np.float32)[:len(p)]
                p[:len(v), :2] = (1 - w) * p[:len(v), :2] + w * v
        if fb is not None and mode == "pitch":
            for g, p in zip(games, out):
                gi = load_game(g.name, "image", args)
                # pass only, down-weighted: frames without a homography are mostly replays / close-ups
                p[:, 0] = np.where(D.near_support(g.feats["support"]), p[:, 0],
                                   args.fallback_scale * D.frame_probs(fb, gi, args.device)[:, 0])
        return out

    results = {"ckpt": [str(c) for c in args.ckpt], "video_weight": args.video_weight, "goal": "learned" if args.learned_goal else "rule", "val_games": args.val, "test_games": args.test, "rows": []}
    for mode in args.modes:
        va = [load_game(n, mode, args) for n in args.val]; te = [load_game(n, mode, args) for n in args.test]
        pva, pte = scores(va, mode), scores(te, mode)
        tuned = [tune(va, pva, c) for c in range(3)]
        if not args.learned_goal:
            tuned[2] = DEFAULT      # goal rule: 0.5 chosen on the 5 train+val games (7 goals), not on one val goal
        sup = float(np.mean([g.feats["support"].mean() for g in te]))
        for label, cfg in (("default 0.5/25", [DEFAULT] * 3), ("tuned on val", tuned)):
            row = {"features": mode, "postproc": label, "support_%": round(100 * sup, 1),
                   "cfg": [list(c) for c in cfg], **score(te, pte, cfg)}
            row["val"] = score(va, pva, cfg)             # validation games, for model selection
            if label == "tuned on val":
                row.update(official_map_at1(te, pte, cfg)); row["ci95"] = bootstrap_ci(te, pte, cfg)
            results["rows"].append(row)
        if mode == args.modes[0]:                               # rule-based pass on the primary features
            rva, rte = [rule_pass_score(g) for g in va], [rule_pass_score(g) for g in te]
            best, arg = -1, (0.3, 25)
            for th in [0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5]:
                for nms in NMS_GRID:
                    f1 = D.prf(*counts(va, rva, 0, th, nms))[2]
                    if f1 > best: best, arg = f1, (th, nms)
            tp, fp, fn = counts(te, rte, 0, *arg); p, r, f1 = D.prf(tp, fp, fn)
            results["rule_pass"] = {"cfg": list(arg), "tp": int(tp), "fp": int(fp), "fn": int(fn),
                                    "P": round(p, 3), "R": round(r, 3), "F1": round(f1, 3)}
    out = args.out or args.ckpt[0].parent / "snbas_eval.json"
    json.dump(results, open(out, "w"), indent=2)

    print("\n| features | post-processing | H support % | pass F1 | kick F1 | goal F1 | macro-F1 (3) | mAP@1 |")
    print("|---|---|---|---|---|---|---|---|")
    for r in results["rows"]:
        pc = r["per_class"]
        print(f"| {r['features']} | {r['postproc']} | {r['support_%']} | {pc['pass']['F1']} | {pc['kick']['F1']} | "
              f"{pc['goal']['F1']} | {r['macro_f1_3cls']} | {r.get('mAP@1', '')} |")
    print("\nvalidation games (use these to choose between models):")
    for r in results["rows"]:
        v = r["val"]["per_class"]
        print(f"  {r['features']} | {r['postproc']} | pass {v['pass']['F1']} kick {v['kick']['F1']} goal {v['goal']['F1']} | macro {r['val']['macro_f1_3cls']}")
    if "rule_pass" in results:
        print(f"\nrule-based pass (primary features): F1={results['rule_pass']['F1']} "
              f"P={results['rule_pass']['P']} R={results['rule_pass']['R']}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
