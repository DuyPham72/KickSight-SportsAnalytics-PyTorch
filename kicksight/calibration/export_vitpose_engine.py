"""TensorRT FP16 engine for the ViTPose-S pitch-keypoint network (train_keypoints.py checkpoint).

  python -m kicksight.calibration.export_vitpose_engine [--ckpt weights/keypoints/vitpose_s/best.pt]   -> <ckpt>.engine next to the checkpoint
keypoint_models.KpNet uses the engine automatically when it exists (same GPU / TensorRT version only).
The self-check compares keypoint peaks with the PyTorch model on real frames.
"""
import argparse, sys
from pathlib import Path
import numpy as np, torch, tensorrt as trt

from kicksight.paths import KEYPOINTS, ROOT, SNBAS
from kicksight.calibration import keypoint_models as M
from kicksight.calibration.trt_engine import LOG

SHAPE = (3, M.H, M.W)                                   # 3 x 544 x 960


def freeze_pos_embed(vit, grid):
    """timm resizes the position embedding every forward with antialiased bicubic, which ONNX cannot export.
    The input size is fixed, so resize it once and add the fixed table instead (same numbers)."""
    from timm.layers import resample_abs_pos_embed
    npt = 0 if vit.no_embed_class else vit.num_prefix_tokens
    with torch.no_grad():
        pos = resample_abs_pos_embed(vit.pos_embed, new_size=grid, old_size=vit.patch_embed.grid_size, num_prefix_tokens=npt)

    def _pos_embed(x):
        b, _, _, c = x.shape; x = x.reshape(b, -1, c)
        if vit.cls_token is not None: x = torch.cat([vit.cls_token.expand(b, -1, -1), x], 1)
        return vit.pos_drop(x + pos)
    assert vit.reg_token is None and not vit.no_embed_class
    vit._pos_embed = _pos_embed


def build(ckpt, max_batch=4):
    eng = Path(ckpt).with_suffix(".engine.tmp"); onnx = Path(ckpt).with_suffix(".onnx")   # renamed to .engine after the check
    ck = torch.load(ckpt, map_location="cuda", weights_only=False)
    m = M.build(ck["arch"], pretrained=False).cuda().eval(); m.load_state_dict(ck["model"])
    freeze_pos_embed(m.vit, (M.H // 16, M.W // 16))
    with torch.no_grad():
        torch.onnx.export(m, torch.zeros(max_batch, *SHAPE, device="cuda"), str(onnx), input_names=["x"], output_names=["y"],
                          dynamic_axes={"x": {0: "b"}, "y": {0: "b"}}, opset_version=17, dynamo=False)
    del m; torch.cuda.empty_cache()
    b = trt.Builder(LOG); net = b.create_network(0); parser = trt.OnnxParser(net, LOG)
    assert parser.parse(onnx.read_bytes()), [parser.get_error(i) for i in range(parser.num_errors)]
    cfg = b.create_builder_config(); cfg.set_flag(trt.BuilderFlag.FP16); cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    prof = b.create_optimization_profile(); prof.set_shape("x", (1, *SHAPE), (max_batch, *SHAPE), (max_batch, *SHAPE))
    cfg.add_optimization_profile(prof)
    eng.write_bytes(b.build_serialized_network(net, cfg)); onnx.unlink(); print("wrote", eng)
    return eng


def check(ckpt, eng=None, n=64):
    """Peaks from PyTorch vs engine on n SN-BAS frames: share of confident keypoints that agree within 2 px."""
    import cv2
    video = next((SNBAS).glob("*/720p.mp4"))
    cap = cv2.VideoCapture(str(video)); frames = []
    for f in np.linspace(2000, 60000, n).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f); ok, im = cap.read()
        if ok: frames.append(cv2.resize(im, (960, 540), interpolation=cv2.INTER_AREA))
    a = M.KpNet(ckpt, "cuda:0", trt=False); b = M.KpNet(ckpt, "cuda:0", trt=False)
    from kicksight.calibration.trt_engine import TrtNet
    b.engine = TrtNet(eng or Path(ckpt).with_suffix(".engine"))
    pa = torch.cat([a(frames[i:i + 4]) for i in range(0, len(frames), 4)]).numpy()[:, :, 0]
    pb = torch.cat([b(frames[i:i + 4]) for i in range(0, len(frames), 4)]).numpy()[:, :, 0]
    conf = (pa[..., 2] > 0.5) | (pb[..., 2] > 0.5); both = (pa[..., 2] > 0.5) & (pb[..., 2] > 0.5)
    d = np.hypot(*(pa[..., :2] - pb[..., :2]).transpose(2, 0, 1))[both]
    agree = (both.sum() / max(conf.sum(), 1)); within = float((d <= 2).mean()) if len(d) else 0.0
    print(f"frames {len(frames)}: confident keypoints found by both {100 * agree:.1f}%, of those within 2 px {100 * within:.1f}%, "
          f"median shift {np.median(d) if len(d) else 0:.2f} px")
    assert agree > 0.95 and within > 0.95, "engine output differs from PyTorch"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", default=str(KEYPOINTS))
    ap.add_argument("--check-only", action="store_true"); a = ap.parse_args()
    if a.check_only: check(a.ckpt)
    else:
        tmp = build(a.ckpt); check(a.ckpt, tmp)          # only a checked engine gets the name KpNet loads
        tmp.replace(Path(a.ckpt).with_suffix(".engine")); print("engine passed the check")
