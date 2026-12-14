"""Video branch: what the positions cannot show (the kick itself, the ball leaving the foot), read from the pixels.

A small 2D CNN (RegNetY-002, ImageNet) with a temporal shift in every residual branch and a bidirectional GRU on top,
as in E2E-Spot (Hong et al., ECCV 2022), on the broadcast at 398 x 224 and 12.5 fps. It scores pass and kick per frame;
evaluate.py / live.py average these scores with the position model's (late fusion, weight tuned on a held-out game).

  python -m kicksight.actions.video train --train "<game>" ... --val "<game>"   -> weights/video/best.pt
  python -m kicksight.actions.video infer --games "<game>" ...                  -> outputs/video/<game>.npy  (frames, 2) at 25 fps
"""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import cv2, numpy as np, torch, torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from kicksight.paths import OUTPUTS, SNBAS, WEIGHTS
from kicksight.actions import features as D

STRIDE, T, W, H = 2, 64, 398, 224         # every 2nd frame, 64 samples = 5.1 s, 398 x 224 input
CLASSES = ["pass", "kick"]
VIDEO_W = WEIGHTS / "video" / "best.pt"; VIDEO_OUT = OUTPUTS / "video"
MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255; STD = np.array([0.229, 0.224, 0.225], np.float32) * 255


def video_of(game):
    """The 224p copy when SoccerNet ships one (5x faster to decode), else the 720p video (resized the same way)."""
    p = SNBAS / game / "224p.mp4"
    return p if p.exists() else SNBAS / game / "720p.mp4"


def frames(cap, start, n, stride=STRIDE):
    """n frames from `start` (None: where the reader is), every `stride`-th, as (n, H, W, 3) RGB uint8; short at the end."""
    if start is not None: cap.set(cv2.CAP_PROP_POS_FRAMES, int(start))
    out = []
    for i in range(n * stride):
        if i % stride: ok = cap.grab()
        else:
            ok, im = cap.read()
            if ok: out.append(cv2.cvtColor(cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
        if not ok: break
    return np.array(out, np.uint8).reshape(-1, H, W, 3)


class Shift(nn.Module):
    """Temporal shift (TSM): 1/8 of the channels see the previous sample, 1/8 the next. On the residual branch only."""
    def __init__(self, conv):
        super().__init__(); self.conv, self.t = conv, T

    def forward(self, x):
        n, c, h, w = x.shape; x = x.view(n // self.t, self.t, c, h, w); f = c // 8; y = torch.zeros_like(x)
        y[:, 1:, :f] = x[:, :-1, :f]; y[:, :-1, f:2 * f] = x[:, 1:, f:2 * f]; y[:, :, 2 * f:] = x[:, :, 2 * f:]
        return self.conv(y.view(n, c, h, w))


class VideoNet(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        import timm
        self.cnn = timm.create_model("regnety_002", pretrained=pretrained, num_classes=0); self.shifts = []
        for st in (self.cnn.s1, self.cnn.s2, self.cnn.s3, self.cnn.s4):
            for b in st.children(): b.conv1 = Shift(b.conv1); self.shifts.append(b.conv1)
        self.gru = nn.GRU(self.cnn.num_features, 192, 2, batch_first=True, bidirectional=True, dropout=0.1)
        self.fc = nn.Linear(384, len(CLASSES))

    def forward(self, x):                                       # (B, T, 3, H, W) normalised -> (B, T, classes) logits
        b, t = x.shape[:2]
        for s in self.shifts: s.t = t
        return self.fc(self.gru(self.cnn(x.flatten(0, 1)).view(b, t, -1))[0])


def to_tensor(clip):
    return torch.from_numpy(((clip.astype(np.float32) - MEAN) / STD).transpose(0, 3, 1, 2).copy())


class Clips(Dataset):
    """Event-centred clips (pass x1, kick x8, as the position model) plus as many random background clips."""
    def __init__(self, games, augment, seed=0):
        rng = np.random.default_rng(seed); self.games, self.augment, self.items = games, augment, []
        self.rng = np.random.default_rng(seed + 1); self.caps = {}; span = T * STRIDE
        for g in games:
            F = D_frames(g); ev = D.load_events(SNBAS / g / "Labels-ball.json", F); n = 0
            for f, c in ev:
                if c > 1: continue
                for _ in range((1, 8)[c]):
                    self.items.append((g, int(np.clip(f - span // 2 + rng.integers(-span // 4, span // 4 + 1), 0, F - span)))); n += 1
            self.items += [(g, int(rng.integers(0, F - span))) for _ in range(n)]
        self.events = {g: D.load_events(SNBAS / g / "Labels-ball.json", D_frames(g)) for g in games}

    def __len__(self): return len(self.items)

    def __getitem__(self, i):
        g, s = self.items[i]
        if g not in self.caps: self.caps[g] = cv2.VideoCapture(str(video_of(g)))
        clip = frames(self.caps[g], s, T)
        if len(clip) < T: clip = np.concatenate([clip, np.zeros((T - len(clip), H, W, 3), np.uint8)])
        y = np.zeros((T, len(CLASSES)), np.float32); t = s + np.arange(T) * STRIDE
        for f, c in self.events[g]:
            if c <= 1 and s - 12 <= f < s + T * STRIDE + 12: y[:, c] = np.maximum(y[:, c], np.exp(-((t - f) ** 2) / (2 * 3.0 ** 2)))
        if self.augment:
            r = self.rng
            if r.random() < 0.5: clip = clip[:, :, ::-1]
            clip = np.clip(clip.astype(np.float32) * r.uniform(0.8, 1.2) + r.uniform(-20, 20), 0, 255).astype(np.uint8)
        return to_tensor(clip), torch.from_numpy(y)


_NF = {}
def D_frames(g):
    if g not in _NF:
        cap = cv2.VideoCapture(str(SNBAS / g / "720p.mp4")); _NF[g] = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); cap.release()
    return _NF[g]


@torch.no_grad()
def infer(model, game, device="cuda", batch=4):
    """(frames, 2) pass / kick probabilities at 25 fps: windows of T samples, half overlapping, centre halves kept."""
    F = D_frames(game); cap = cv2.VideoCapture(str(video_of(game))); n = (F + STRIDE - 1) // STRIDE
    out = np.zeros((n, len(CLASSES)), np.float32); hits = np.zeros(n); model.eval()
    buf, b0, s, done = np.zeros((0, H, W, 3), np.uint8), 0, 0, False      # decoded samples b0 .. b0 + len(buf), streamed
    while not done:
        need = s + batch * T // 2 + T // 2                                 # windows s, s + T/2, ... of this batch
        while b0 + len(buf) < need and not done:
            new = frames(cap, None, 512)
            buf = np.concatenate([buf, new]); done = len(new) < 512
        n = min(n, b0 + len(buf)) if done else n
        ss = [x for x in range(s, s + batch * T // 2, T // 2) if x < max(1, n - T // 2)]
        if not ss: break
        clips = [buf[x - b0:x - b0 + T] for x in ss]
        clips = [np.concatenate([c, np.repeat(c[-1:], T - len(c), 0)]) if len(c) < T else c for c in clips]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p = torch.sigmoid(model(torch.stack([to_tensor(c) for c in clips]).to(device)).float()).cpu().numpy()
        for x, q in zip(ss, p):
            lo = 0 if x == 0 else T // 4; hi = min(T, n - x) if x + T >= n else 3 * T // 4
            out[x + lo:x + hi] += q[lo:hi]; hits[x + lo:x + hi] += 1
        s = ss[-1] + T // 2; buf, b0 = buf[s - b0:], s
    cap.release(); out = out[:n] / np.maximum(hits[:n], 1)[:, None]
    return np.repeat(out, STRIDE, 0)[:F] if len(out) * STRIDE >= F else np.pad(np.repeat(out, STRIDE, 0), ((0, F - len(out) * STRIDE), (0, 0)))


def score(probs, game, thresh=0.5, nms=25):
    ev = D.load_events(SNBAS / game / "Labels-ball.json", len(probs)); f1 = []
    for c in range(len(CLASSES)):
        pk = [f for f, _ in D.pick_peaks(probs[:, c], thresh, nms)]
        f1.append(D.prf(*D.match_events(pk, [f for f, cc in ev if cc == c]))[2])
    return f1


def train(a):
    torch.manual_seed(0); a.out.parent.mkdir(parents=True, exist_ok=True)
    ds = Clips(a.train, augment=True)
    dl = DataLoader(ds, batch_size=a.batch, shuffle=True, drop_last=True, num_workers=a.workers, persistent_workers=a.workers > 0)
    model = VideoNet().to(a.device).to(memory_format=torch.channels_last); opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * len(dl), pct_start=0.1)
    pw = torch.tensor([3.0, 10.0], device=a.device); best, log = -1.0, []
    print(f"clips per epoch {len(ds)}, steps {len(dl)}", flush=True)
    for ep in range(1, a.epochs + 1):
        model.train(); t0 = time.time(); tot = 0.0
        for x, y in dl:
            x, y = x.to(a.device, non_blocking=True), y.to(a.device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logit = model(x)
            loss = nn.functional.binary_cross_entropy_with_logits(logit.float(), y, pos_weight=pw)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += loss.item()
        f1 = score(infer(model, a.val, a.device), a.val); m = float(np.mean(f1))
        log.append(dict(epoch=ep, loss=tot / len(dl), pass_f1=f1[0], kick_f1=f1[1]))
        print(f"[ep {ep:02d}] loss {tot / len(dl):.4f} val pass {f1[0]:.3f} kick {f1[1]:.3f} ({time.time() - t0:.0f}s)", flush=True)
        if m > best:
            best = m; torch.save({"model": model.state_dict(), "epoch": ep, "val": f1, "train": a.train, "val_game": a.val}, a.out)
    json.dump(log, open(a.out.with_suffix(".json"), "w"), indent=1); print(f"best val (pass+kick)/2 {best:.3f} -> {a.out}")


def load(path=VIDEO_W, device="cuda"):
    m = VideoNet(pretrained=False).to(device); m.load_state_dict(torch.load(path, map_location=device, weights_only=False)["model"]); return m.eval()


def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    t = sp.add_parser("train"); t.add_argument("--train", nargs="+", required=True); t.add_argument("--val", required=True)
    t.add_argument("--out", type=Path, default=VIDEO_W); t.add_argument("--epochs", type=int, default=12)
    t.add_argument("--batch", type=int, default=2); t.add_argument("--lr", type=float, default=5e-4); t.add_argument("--workers", type=int, default=6)
    t.add_argument("--device", default="cuda")
    i = sp.add_parser("infer"); i.add_argument("--games", nargs="+", required=True); i.add_argument("--ckpt", type=Path, default=VIDEO_W)
    i.add_argument("--out", type=Path, default=VIDEO_OUT); i.add_argument("--device", default="cuda")
    a = ap.parse_args()
    if a.cmd == "train": train(a); return
    m = load(a.ckpt, a.device); a.out.mkdir(parents=True, exist_ok=True)
    for g in a.games:
        t0 = time.time(); p = infer(m, g, a.device); np.save(a.out / f"{g}.npy", p.astype(np.float16))
        print(f"{g}: pass/kick F1 at 0.5 {np.round(score(p, g), 3)} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
