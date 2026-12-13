"""Train the stage-2 ActionHead (schema v2) on SoccerTrack-v2 pitch coordinates.

Split follows the SoccerTrack benchmark: test M7+M9, validation M2+M10, train the
other six matches. Model selection uses 3-class macro event-F1 on the validation
matches (goal included). The checkpoint records the feature schema and label map.
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch
from torch.utils.data import DataLoader

from kicksight.paths import ACTIONS, CALIB, ROOT, SNBAS, ST_FEATURES, TRACKS
from kicksight.actions import features as D
from kicksight.actions.model import ActionHead

ST = ST_FEATURES
SNBAS = SNBAS
SPLIT = {"train": ["117092", "118575", "118576", "118577", "118578", "128058"],
         "valid": ["117093", "132877"], "test": ["128057", "132831"]}


def load_games(matches):
    games = []
    for m in matches:
        for half in ("1st", "2nd"):
            d = ST / f"{m}_{half}"
            if (d / "src.npz").exists():
                games.append(D.make_game(d.name, D.soccertrack_source(d), d / "Labels-ball.json"))
    return games


TRACKS = TRACKS         # detections of the final system; --tracks-root overrides


def load_snbas(names, calib_root, mode="pitch", tracks_root=TRACKS, dense_name="dense_H.npz"):
    import cv2
    games = []
    for n in names:
        cap = cv2.VideoCapture(str(SNBAS / n / "720p.mp4")); F = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); cap.release()
        src = D.snbas_source(tracks_root / n, F, mode=mode, dense_h=calib_root / n / dense_name)
        games.append(D.make_game(n, src, SNBAS / n / "Labels-ball.json"))
    return games


def event_f1(model, games, device, thresh=0.5, nms=25):
    tot = np.zeros((3, 3), int)
    for g in games:
        p = D.frame_probs(model, g, device)
        for c in range(3):
            pk = [f for f, _ in D.pick_peaks(p[:, c], thresh, nms)]
            tot[c] += D.match_events(pk, [f for f, cc in g.events if cc == c])
    f1 = [D.prf(*tot[c])[2] for c in range(3)]
    return float(np.mean(f1)), {D.FG_CLASSES[c]: {"tp": int(tot[c, 0]), "fp": int(tot[c, 1]),
                                                   "fn": int(tot[c, 2]), "f1": round(f1[c], 4)} for c in range(3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ACTIONS / "model")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--pos-weight", type=float, nargs=3, default=[3.0, 10.0, 20.0])
    ap.add_argument("--no-augment", action="store_true")
    ap.add_argument("--snbas-train", nargs="*", default=[], help="SN-BAS games added to the training set (in-domain)")
    ap.add_argument("--snbas-val", nargs="*", default=[], help="if given, model selection uses these SN-BAS games instead of ST-v2")
    ap.add_argument("--snbas-repeat", type=int, default=3, help="oversampling of SN-BAS training games")
    ap.add_argument("--calib-root", type=Path, default=CALIB)
    ap.add_argument("--tracks-root", type=Path, default=TRACKS)
    ap.add_argument("--dense-name", default="dense_H_vit_gate.npz", help="calibration file per game")
    ap.add_argument("--snbas-mode", default="pitch", choices=["pitch", "image"],
                    help="image = uncalibrated image coordinates (fallback model for frames without a homography)")
    ap.add_argument("--no-st", action="store_true", help="train on SN-BAS games only")
    ap.add_argument("--st-extra", nargs="*", default=[], help="extra training matches in outputs/soccertrack/")
    ap.add_argument("--window", type=int, default=75)
    ap.add_argument("--temporal-layers", type=int, default=3)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--soft-ball-gate", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--amp", action="store_true", help="bf16 mixed precision for the forward pass (faster)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed); np.random.seed(args.seed)

    tr = ([] if args.no_st else load_games(SPLIT["train"] + args.st_extra))         + load_snbas(args.snbas_train, args.calib_root, args.snbas_mode, args.tracks_root, args.dense_name) * args.snbas_repeat
    va = load_snbas(args.snbas_val, args.calib_root, args.snbas_mode, args.tracks_root, args.dense_name) if args.snbas_val else load_games(SPLIT["valid"])
    arch = dict(temporal_layers=args.temporal_layers, d_model=args.d_model, soft_ball_gate=args.soft_ball_gate)
    print(f"train halves={len(tr)} val halves={len(va)}", flush=True)
    for name, gs in (("train", tr), ("val", va)):
        n = np.bincount([c for g in gs for _, c in g.events], minlength=3)
        print(f"  {name} events: " + ", ".join(f"{k}={v}" for k, v in zip(D.FG_CLASSES, n)), flush=True)
    ds = D.WindowDataset(tr, window=args.window, augment=not args.no_augment, seed=args.seed)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=0)
    model = ActionHead(num_fg_classes=3, **arch).to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    pw = torch.tensor(args.pos_weight, device=args.device)

    best, bad, log = -1.0, 0, []
    for ep in range(1, args.epochs + 1):
        t0 = time.time(); model.train(); tot = n = 0
        for b in dl:
            b = {k: v.to(args.device) for k, v in b.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.amp):   # bf16: no loss scaling needed
                logits = model(b["player_feat"], b["player_mask"], b["ball_feat"], b["ball_mask"], b["pitch_feat"])
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits.float(), b["target"], pos_weight=pw)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item(); n += 1
        sched.step()
        f1, per = event_f1(model, va, args.device)
        if args.snbas_val:                 # broadcast: goals come from the geometric rule, select on pass + kick
            f1 = (per["pass"]["f1"] + per["kick"]["f1"]) / 2
        log.append({"epoch": ep, "loss": tot / max(n, 1), "val_macro_f1_3cls": f1, "per_class": per})
        print(f"[ep {ep:02d}] loss={tot / max(n, 1):.4f} val macroF1(3)={f1:.3f} "
              + " ".join(f"{k}:{v['f1']:.2f}" for k, v in per.items()) + f" ({time.time() - t0:.0f}s)", flush=True)
        if f1 > best:
            best, bad = f1, 0
            torch.save({"model": model.state_dict(), "schema_version": D.SCHEMA_VERSION,
                        "label_map": D.LABEL_MAP, "arch": arch, "mode": args.snbas_mode, "classes": D.FG_CLASSES, "epoch": ep,
                        "val_macro_f1_3cls": f1, "args": {k: str(v) for k, v in vars(args).items()}},
                       args.out / "best.pt")
        else:
            bad += 1
            if bad >= args.patience:
                print("[early stop]"); break
    json.dump(log, open(args.out / "log.json", "w"), indent=2)
    print(f"best val macroF1(3-class) = {best:.3f} -> {args.out / 'best.pt'}")


if __name__ == "__main__":
    main()
