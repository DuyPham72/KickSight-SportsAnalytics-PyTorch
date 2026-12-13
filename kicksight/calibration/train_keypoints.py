"""Train a pitch-keypoint network from keypoint_models.py on data/pitch_pose57 (57 PnLCalib keypoints).

Heatmap models: Gaussian targets at stride 2 (sigma 2 px, as PnLCalib), weighted MSE. SimCC (RTMPose-style):
Gaussian label distributions over x / y bins, KL divergence on visible keypoints. Model selection on the
calibration valid split by keypoint F1: a visible keypoint counts if predicted with confidence > 0.5 within
5 px (960x540), a confident prediction of an absent keypoint is a false positive.

  python -m kicksight.calibration.train_keypoints --arch vitpose_s --epochs 25          -> weights/keypoints/vitpose_s/best.pt
"""
import argparse, math, time
from pathlib import Path
import cv2, numpy as np, torch, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from kicksight.calibration import keypoint_models as M
from kicksight.paths import PITCH_POSE57, ROOT, WEIGHTS
D = PITCH_POSE57


class PitchKP(Dataset):
    def __init__(self, split, augment, limit=0):
        self.items = sorted((D / "labels" / split).glob("*.txt"))[: limit or None]; self.split, self.aug = split, augment

    def __len__(self): return len(self.items)

    def __getitem__(self, i):
        p = self.items[i]
        im = cv2.resize(cv2.imread(str(D / "images" / self.split / f"{p.stem}.jpg")), (960, 540), interpolation=cv2.INTER_AREA)
        kp = np.array(p.read_text().split()[5:], np.float32).reshape(-1, 3); kp[:, 0] *= 960; kp[:, 1] *= 540
        if self.aug:
            s = np.random.uniform(0.85, 1.15); tx, ty = np.random.uniform(-60, 60), np.random.uniform(-35, 35)
            A = np.array([[s, 0, (1 - s) * 480 + tx], [0, s, (1 - s) * 270 + ty]], np.float32)
            im = cv2.warpAffine(im, A, (960, 540), borderMode=cv2.BORDER_CONSTANT)
            kp[:, :2] = kp[:, :2] @ A[:, :2].T + A[:, 2]
            out = (kp[:, 0] < 0) | (kp[:, 0] >= 960) | (kp[:, 1] < 0) | (kp[:, 1] >= 540); kp[out, 2] = 0
            hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV).astype(np.float32)
            hsv[..., 0] = (hsv[..., 0] + np.random.uniform(-6, 6)) % 180; hsv[..., 1:] *= np.random.uniform(0.75, 1.25, 2)
            im = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)
        return im, kp


def collate(b): return [x[0] for x in b], torch.from_numpy(np.stack([x[1] for x in b]))


def heatmap_target(kp, h=272, w=480, sigma=2.0):
    ys = torch.arange(h, device=kp.device).view(1, 1, h, 1).float(); xs = torch.arange(w, device=kp.device).view(1, 1, 1, w).float()
    cx, cy = (kp[..., 0] / 2).view(*kp.shape[:2], 1, 1), (kp[..., 1] / 2).view(*kp.shape[:2], 1, 1)
    g = torch.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2 * sigma ** 2))
    return g * (kp[..., 2] > 0).float().view(*kp.shape[:2], 1, 1)


def simcc_loss(out, kp, sigma=6.0):
    lx, ly = out; vis = kp[..., 2] > 0
    bx = torch.arange(lx.shape[-1], device=lx.device).float(); by = torch.arange(ly.shape[-1], device=ly.device).float()
    tx = torch.exp(-(bx - kp[..., :1] * 2) ** 2 / (2 * sigma ** 2)); ty = torch.exp(-(by - kp[..., 1:2] * 2) ** 2 / (2 * sigma ** 2))
    tx = tx / tx.sum(-1, keepdim=True); ty = ty / ty.sum(-1, keepdim=True)
    kl = lambda l, t: (t * (t.clamp_min(1e-12).log() - l.float().log_softmax(-1))).sum(-1)
    pos = (kl(lx, tx) + kl(ly, ty))[vis].mean() if vis.any() else lx.sum() * 0
    return pos                                               # visible keypoints only, as RTMPose


@torch.no_grad()
def evaluate(model, dl, dev):
    model.eval(); tp = fp = fn = 0
    for ims, kp in dl:
        with torch.autocast("cuda"):
            pk = M.decode(model, model(M.prep(ims, dev)))[:, :, 0].cpu()
        vis = kp[..., 2] > 0; hit = pk[..., 2] > 0.5
        close = (pk[..., :2] - kp[..., :2]).norm(dim=-1) <= 5
        tp += int((vis & hit & close).sum()); fn += int((vis & ~(hit & close)).sum()); fp += int((hit & ~(vis & close)).sum())
    model.train(); p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1)
    return 2 * p * r / max(p + r, 1e-9), p, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True); ap.add_argument("--epochs", type=int, default=25); ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-4); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--val-limit", type=int, default=1000)
    ap.add_argument("--grad-ckpt", action="store_true", help="recompute ViT activations in backward (same result, less memory)")
    a = ap.parse_args(); dev = "cuda"; torch.manual_seed(0); np.random.seed(0)
    out = WEIGHTS / "keypoints" / a.arch; out.mkdir(parents=True, exist_ok=True)
    tr = DataLoader(PitchKP("train", True, a.limit), batch_size=a.batch, shuffle=True, num_workers=8, collate_fn=collate, drop_last=True, persistent_workers=True, pin_memory=True)
    va = DataLoader(PitchKP("valid", False, a.val_limit), batch_size=8, num_workers=2, collate_fn=collate)
    model = M.build(a.arch).to(dev).train()
    if a.grad_ckpt: model.vit.set_grad_checkpointing(True)
    bb = [p for n, p in model.named_parameters() if n.startswith(("vit.", "body."))]; hd = [p for n, p in model.named_parameters() if not n.startswith(("vit.", "body."))]
    opt = torch.optim.AdamW([{"params": bb, "lr": a.lr * 0.2}, {"params": hd, "lr": a.lr}], weight_decay=0.05)
    steps = a.epochs * len(tr); sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, s / 500) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    scaler = torch.amp.GradScaler(); best = -1; log = open(out / "log.txt", "a")
    for ep in range(a.epochs):
        t0 = time.time(); tot = 0; tw = None
        for it, (ims, kp) in enumerate(tr):
            if it == 20: torch.cuda.synchronize(); tw = time.time()
            if it == 60 and ep == 0: print(f"  {(time.time() - tw) / 40:.2f} s/step after warm-up -> about {(time.time() - tw) / 40 * len(tr) / 60:.0f} min/epoch", flush=True)
            with torch.autocast("cuda"):
                o = model(M.prep(ims, dev)); kp = kp.to(dev)
                if model.kind == "heatmap":
                    tg = heatmap_target(kp); o = o[..., :tg.shape[-2], :tg.shape[-1]].float()
                    loss = (((o - tg) ** 2) * (1 + 10 * tg)).mean() * 100
                else:
                    loss = simcc_loss(o, kp)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); scaler.step(opt); scaler.update(); sched.step(); tot += float(loss)
        f1, p, r = evaluate(model, va, dev)
        msg = f"epoch {ep + 1}/{a.epochs} loss {tot / len(tr):.4f} val keypoint F1 {f1:.3f} (P {p:.3f} R {r:.3f}) {time.time() - t0:.0f}s peak {torch.cuda.max_memory_reserved() / 2**30:.1f} GB"
        print(msg, flush=True); log.write(msg + "\n"); log.flush()
        if f1 > best:
            best = f1; torch.save({"arch": a.arch, "model": model.state_dict(), "val_f1": f1, "epoch": ep + 1}, out / "best.pt")
    print(f"best val keypoint F1 {best:.3f} -> {out / 'best.pt'}")


if __name__ == "__main__":
    main()
