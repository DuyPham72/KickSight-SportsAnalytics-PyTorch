"""Pitch-keypoint networks compared against PnLCalib's HRNet-W48 keypoint network (57 keypoints, 960x540 input).

  vitpose_s      ViTPose (Xu et al. 2022): plain ViT-S/16 backbone + two deconvolutions + 1x1 head -> heatmaps
  higherhrnet32  HigherHRNet (Cheng et al. 2020): HRNet-W32, all branches fused at stride 4, one deconvolution to
                 stride 2 -> heatmaps (PnLCalib's own HRNet-W48 also predicts at stride 2)
  rtmpose_style  RTMPose's SimCC head (Li et al. 2022; Jiang et al. 2023): x and y as 1-D classification over
                 sub-pixel bins, on a timm CSP-Darknet backbone (cs3darknet_m) instead of CSPNeXt (which needs MMPose)

Every model returns the same peaks as PnLCalib: (B, 57, 1, 3) = x, y, confidence in 960x540 pixels.
"""
from pathlib import Path
import torch, torch.nn as nn, torch.nn.functional as F
import timm

NK, W, H = 57, 960, 544          # 540 padded to a multiple of 32


class ViTPose(nn.Module):
    def __init__(self, name="vit_small_patch16_224.augreg_in21k_ft_in1k", pretrained=True):
        super().__init__()
        self.vit = timm.create_model(name, pretrained=pretrained, dynamic_img_size=True, num_classes=0)
        c = self.vit.embed_dim
        self.head = nn.Sequential(nn.ConvTranspose2d(c, 256, 4, 2, 1, bias=False), nn.BatchNorm2d(256), nn.ReLU(True),
                                  nn.ConvTranspose2d(256, 256, 4, 2, 1, bias=False), nn.BatchNorm2d(256), nn.ReLU(True),
                                  nn.Conv2d(256, NK, 1))
        self.kind = "heatmap"

    def forward(self, x):
        b, _, h, w = x.shape
        t = self.vit.forward_features(x)[:, self.vit.num_prefix_tokens:]
        t = t.transpose(1, 2).reshape(b, -1, h // 16, w // 16)
        return F.interpolate(self.head(t), scale_factor=2, mode="bilinear", align_corners=False)   # stride 2


class HigherHRNet(nn.Module):
    def __init__(self, name="hrnet_w32", pretrained=True):
        super().__init__()
        self.body = timm.create_model(name, pretrained=pretrained, features_only=True, out_indices=(1, 2, 3, 4), feature_location="")
        chs = self.body.feature_info.channels()
        self.fuse = nn.Sequential(nn.Conv2d(sum(chs), 256, 1, bias=False), nn.BatchNorm2d(256), nn.ReLU(True))
        self.up = nn.Sequential(nn.ConvTranspose2d(256, 128, 4, 2, 1, bias=False), nn.BatchNorm2d(128), nn.ReLU(True),
                                nn.Conv2d(128, 128, 3, 1, 1, bias=False), nn.BatchNorm2d(128), nn.ReLU(True))
        self.out = nn.Conv2d(128, NK, 1)
        self.kind = "heatmap"

    def forward(self, x):
        fs = self.body(x); s = fs[0].shape[-2:]
        f = self.fuse(torch.cat([fs[0]] + [F.interpolate(z, size=s, mode="bilinear", align_corners=False) for z in fs[1:]], 1))
        return self.out(self.up(f))                                                                 # stride 2


class RTMPoseStyle(nn.Module):
    """SimCC: per keypoint, a classification over 2*W x-bins and 2*H y-bins (split ratio 2, as RTMPose)."""
    def __init__(self, name="cs3darknet_m", pretrained=True, d=256):
        super().__init__()
        self.body = timm.create_model(name, pretrained=pretrained, features_only=True, out_indices=(-1,))
        c = self.body.feature_info.channels()[-1]
        self.kconv = nn.Conv2d(c, NK, 7, padding=3)
        n = (W // 32) * (H // 32)
        self.mlp = nn.Sequential(nn.Linear(n, d), nn.LayerNorm(d), nn.SiLU())
        self.fx = nn.Linear(d, W * 2); self.fy = nn.Linear(d, H * 2)
        self.kind = "simcc"

    def forward(self, x):
        k = self.kconv(self.body(x)[-1]).flatten(2)          # (B, 57, h*w)
        with torch.autocast("cuda", enabled=False):          # the wide 1-D classifiers overflow in fp16 (loss went NaN)
            z = self.mlp(k.float())
            return self.fx(z), self.fy(z)                    # (B, 57, 1920), (B, 57, 1088)


MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def prep(bgr960, device):
    """list of 960x540 BGR uint8 frames -> normalised (B, 3, 544, 960) tensor (ImageNet statistics, bottom pad)."""
    import numpy as np
    t = torch.from_numpy(np.stack(bgr960)).to(device).flip(-1).permute(0, 3, 1, 2).float() / 255.0   # BGR->RGB on the GPU
    t = F.pad(t, (0, 0, 0, H - t.shape[2]))
    return (t - MEAN.to(device)) / STD.to(device)


class KpNet:
    """Trained checkpoint (train_keypoints.py) as a drop-in keypoint detector for keypoint_calib.py."""
    def __init__(self, ckpt, device, trt=True):
        ck = torch.load(ckpt, map_location=device, weights_only=False)
        self.m = build(ck["arch"], pretrained=False).to(device).eval(); self.m.load_state_dict(ck["model"]); self.device = device
        eng = Path(ckpt).with_suffix(".engine")                  # kicksight/calibration/export_vitpose_engine.py; used when it exists
        self.engine = None
        if trt and eng.exists() and device.startswith("cuda"):
            from kicksight.calibration.trt_engine import TrtNet
            self.engine = TrtNet(eng)

    @torch.no_grad()
    def __call__(self, bgr960):
        x = prep(bgr960, self.device)
        if self.engine is not None: return decode(self.m, self.engine(x)).cpu()
        with torch.autocast("cuda", enabled=self.device.startswith("cuda")):
            return decode(self.m, self.m(x)).cpu()


def build(arch, pretrained=True):
    return {"vitpose_s": ViTPose, "vitpose_b": lambda pretrained=True: ViTPose("vit_base_patch16_224.augreg_in21k_ft_in1k", pretrained),
            "higherhrnet32": HigherHRNet, "rtmpose_style": RTMPoseStyle}[arch](pretrained=pretrained)


@torch.no_grad()
def decode(model, out):
    """network output -> (B, 57, 1, 3) x, y, confidence at 960x540 (same format as PnLCalib's heatmap peaks)."""
    if model.kind == "heatmap":
        hm = out.float(); b, k, h, w = hm.shape
        v, i = hm.flatten(2).max(-1)
        x = (i % w).float() * (W / w); y = (i // w).float() * (H / h)
        return torch.stack([x, y, v.clamp(0, 1)], -1)[:, :, None]
    px, py = out[0].float().softmax(-1), out[1].float().softmax(-1)
    vx, ix = px.max(-1); vy, iy = py.max(-1)
    conf = torch.minimum(vx, vy) * 8.0                       # rescaled so typical thresholds sit in 0..1
    return torch.stack([ix.float() / 2, iy.float() / 2, conf.clamp(0, 1)], -1)[:, :, None]
