"""Stage 1 calibration, step 1: run PnLCalib over a video interval and store
everything the refinement step needs.

Writes outputs/calibration/<game>/pnl_raw.npz:
  frames (N,)        absolute video frame index of each processed frame
  valid (N,) bool    PnLCalib returned a camera
  H (N,3,3)          image -> pitch-centred metres (x in [-52.5,52.5], y in [-34,34])
  rep_err (N,)       PnLCalib keypoint reprojection error (px), nan if invalid
  pos (N,3) R (N,3,3) focal (N,)   camera parameters, nan if invalid
  kp_i/kp_id/kp_xyp     ragged keypoint detections (row index into frames, id, x,y,p)
  ln_i/ln_id/ln_xy      ragged line detections (row index, id, x1,y1,x2,y2)
  kp_raw (N,57,3) ln_raw (N,23,2,3)   every heatmap peak (x,y,p at 960x540), unthresholded
  sig (N,128)        HSV histogram per frame (shot-cut detection)
  img_wh             native image size; all pixel coordinates are native

kicksight/calibration/ptz_refit.py turns this into the final dense_H.npz.
"""
from __future__ import annotations
import argparse, sys, time
from pathlib import Path
import cv2, numpy as np, torch, yaml
import torch.nn.functional as F

from kicksight.paths import CALIB, HRNET, PNLCALIB, ROOT, SNBAS
PNL = PNLCALIB
sys.path.insert(0, str(PNL))
from model.cls_hrnet import get_cls_net
from model.cls_hrnet_l import get_cls_net as get_cls_net_l
from utils.utils_calib import FramebyFrameCalib
from utils.utils_heatmap import (get_keypoints_from_heatmap_batch_maxpool,
                                   get_keypoints_from_heatmap_batch_maxpool_l,
                                   complete_keypoints, coords_to_dict)

SNBAS = SNBAS
W_KP   = HRNET / "SV_kp"
W_LINE = HRNET / "SV_lines"


class YoloKeypoints:
    """YOLO26-pose trained on PnLCalib's 57 keypoints (kicksight/calibration/build_keypoint_dataset.py): a drop-in for the HRNet
    keypoint network. Returns the same (B, 57, 1, 3) peaks (x, y, confidence at 960x540)."""
    def __init__(self, path, device, imgsz=960):
        from ultralytics import YOLO
        self.m, self.device, self.imgsz = YOLO(str(path)), device, imgsz

    def __call__(self, bgr960):
        rs = self.m.predict(list(bgr960), imgsz=self.imgsz, conf=0.05, max_det=1, half=True, verbose=False, device=self.device)
        out = torch.zeros(len(rs), 57, 1, 3)
        for i, r in enumerate(rs):
            if r.keypoints is not None and len(r.keypoints.data):
                out[i, :, 0] = r.keypoints.data[0].float().cpu()      # best box only (one pitch per image)
        return out


def load_models(device, kp_model="hrnet", lines=True, use_trt=False):
    """kp_model: "hrnet" (PnLCalib SV_kp) or a path to a YOLO26-pose .pt; lines: also load the HRNet line network.
    use_trt: TensorRT FP16 engines, the two HRNets (kicksight/calibration/trt_engine.py) or a checkpoint's <ckpt>.engine (kicksight/calibration/export_vitpose_engine.py);
    None = use the checkpoint's engine when it exists."""
    if use_trt and kp_model == "hrnet":
        from kicksight.calibration.trt_engine import TrtNet, ENGINES
        return TrtNet(ENGINES["kp"]), (TrtNet(ENGINES["lines"]) if lines else None)
    if kp_model == "hrnet":
        cfg = yaml.safe_load(open(PNL / "config/hrnetv2_w48.yaml"))
        m = get_cls_net(cfg); m.load_state_dict(torch.load(W_KP, map_location=device)); m.to(device).eval()
    elif "arch" in torch.load(kp_model, map_location="cpu", weights_only=False):    # train_keypoints.py checkpoint
        from kicksight.calibration import keypoint_models as pitch_kp_models
        m = pitch_kp_models.KpNet(kp_model, device, trt=use_trt is not False)
    else:
        m = YoloKeypoints(kp_model, device)
    ml = None
    if lines:
        cfg_l = yaml.safe_load(open(PNL / "config/hrnetv2_w48_l.yaml"))
        ml = get_cls_net_l(cfg_l); ml.load_state_dict(torch.load(W_LINE, map_location=device)); ml.to(device).eval()
    return m, ml


@torch.no_grad()
def detect_batch(model, model_l, bgr_list, device, kp_th, line_th):
    """BGR frames -> list of (kp_dict, lines_dict), normalised coords. model_l None = no line detections."""
    hrnet = isinstance(model, torch.nn.Module)            # otherwise a detector that takes 960x540 BGR frames (YOLO, KpNet)
    if not hrnet:
        kc = model([b if b.shape[:2] == (540, 960) else cv2.resize(b, (960, 540), interpolation=cv2.INTER_AREA) for b in bgr_list])
    t = None
    if hrnet or model_l is not None:
        t = torch.from_numpy(np.stack(bgr_list)[..., ::-1].copy()).to(device)
        t = t.permute(0, 3, 1, 2).float() / 255.0
        if t.shape[-2:] != (540, 960):
            t = F.interpolate(t, size=(540, 960), mode="bilinear", antialias=True, align_corners=False)
    with torch.autocast("cuda", enabled=device.startswith("cuda")):
        if hrnet:
            kc = get_keypoints_from_heatmap_batch_maxpool(model(t).float()[:, :-1])   # (B, 57, 1, 3) x,y,p at 960x540
        if model_l is not None:
            lc = get_keypoints_from_heatmap_batch_maxpool_l(model_l(t).float()[:, :-1])  # (B, 23, 2, 3)
        else:
            lc = torch.zeros(len(bgr_list), 23, 2, 3)
    return dicts_from_peaks(kc, lc, kp_th, line_th), kc[:, :, 0].cpu().numpy(), lc.cpu().numpy()


def dicts_from_peaks(kc, lc, kp_th, line_th):
    """Raw heatmap peaks (torch) -> list of (kp_dict, lines_dict), normalised coords."""
    kpd = coords_to_dict(kc, threshold=kp_th)
    lnd = coords_to_dict(lc, threshold=line_th)
    return [complete_keypoints(k, l, w=960, h=540, normalize=True) for k, l in zip(kpd, lnd)]


def frame_signature(bgr):
    """128-D HSV histogram used by ptz_refit.py for shot-cut detection."""
    hsv = cv2.cvtColor(cv2.resize(bgr, (160, 90)), cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256]).ravel()
    return (h / max(h.sum(), 1.0)).astype(np.float16)


def solve_frame(cam, kp, ln, pnl_refine=True):
    """Run PnLCalib on one frame's detections. Leaves kp/ln denormalised
    (native pixels). Returns the result dict or None."""
    cam.update(kp, ln)
    try:
        return cam.heuristic_voting(refine_lines=pnl_refine)
    except Exception:
        return None


_CAM = {}
def _init_solver(w, h): _CAM["cam"] = FramebyFrameCalib(iwidth=w, iheight=h, denormalize=True)


def _solve_task(t):
    """Worker: one frame's PnLCalib solve. Returns the (now native-pixel) detections and the camera arrays or None."""
    kp, ln, refine = t
    res = solve_frame(_CAM["cam"], kp, ln, refine)
    if res is not None:
        try:
            pos, R, f, pp = cam_to_arrays(res); Hm = H_from_cam(pos, R, f, pp)
            if np.isfinite(Hm).all(): return kp, ln, (Hm, float(res["rep_err"]), pos, R, f)
        except np.linalg.LinAlgError:
            pass
    return kp, ln, None


def cam_to_arrays(res):
    cp = res["cam_params"]
    pos = np.array(cp["position_meters"], np.float64).reshape(3)
    R = np.array(cp["rotation_matrix"], np.float64)
    f = float(cp["x_focal_length"]); pp = np.array(cp["principal_point"], np.float64).reshape(2)
    return pos, R, f, pp


def H_from_cam(pos, R, f, pp):
    """image -> field homography for the pitch plane z=0."""
    K = np.array([[f, 0, pp[0]], [0, f, pp[1]], [0, 0, 1.0]])
    P = K @ R @ np.c_[np.eye(3), -pos.reshape(3, 1)]
    return np.linalg.inv(P[:, [0, 1, 3]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", required=True)
    ap.add_argument("--start-sec", type=float, default=0.0)
    ap.add_argument("--end-sec", type=float, default=300.0, help="<=0 means end of video")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--video-root", type=Path, default=SNBAS)
    ap.add_argument("--video-name", default="720p.mp4")
    ap.add_argument("--out", type=Path, default=CALIB)
    ap.add_argument("--tag", default="pnl_raw")
    ap.add_argument("--kp-threshold", type=float, default=0.3434)
    ap.add_argument("--line-threshold", type=float, default=0.7867)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--no-pnl-refine", action="store_true", help="skip PnLCalib line refinement (2.5x faster solve)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--kp-model", default="hrnet", help='"hrnet" (PnLCalib) or a YOLO26-pose .pt trained by train_pitch_pose.py')
    ap.add_argument("--no-lines", action="store_true", help="skip the HRNet line network (keypoints only)")
    ap.add_argument("--trt", action=argparse.BooleanOptionalAction, default=None,
                    help="TensorRT FP16 engines for the HRNets (build: kicksight/calibration/trt_engine.py); default: on when they exist")
    ap.add_argument("--solve-workers", type=int, default=4, help="CPU processes for PnLCalib's per-frame solve")
    args = ap.parse_args()

    torch.backends.cudnn.benchmark = True
    if args.trt is None and args.kp_model == "hrnet":
        args.trt = (HRNET / "SV_kp.engine").exists()
    model, model_l = load_models(args.device, args.kp_model, not args.no_lines, args.trt)
    video = args.video_root / args.game / args.video_name       # image sequences work too: --video-name "img1/%06d.jpg"
    cap = cv2.VideoCapture(str(video)); assert cap.isOpened(), video
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); Hh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    f0 = int(args.start_sec * fps)
    f1 = total if args.end_sec <= 0 else min(total, int(args.end_sec * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    # PnLCalib's solve runs on the CPU in worker processes while the GPU detects the next batches
    from concurrent.futures import ProcessPoolExecutor
    pool = ProcessPoolExecutor(args.solve_workers, initializer=_init_solver, initargs=(W, Hh))

    frames, valid, Hs, errs, poss, Rs, fs = [], [], [], [], [], [], []
    kp_i, kp_id, kp_xyp, ln_i, ln_id, ln_xy = [], [], [], [], [], []
    buf, buf_idx, sigs, kp_raw, ln_raw, pending = [], [], [], [], [], []
    t0 = time.time()

    def collect(block):
        while pending and (block or pending[0][1].done()):
            fi, fut = pending.pop(0); kp, ln, cam = fut.result()
            row = len(frames); frames.append(fi)
            for k, v in kp.items():
                kp_i.append(row); kp_id.append(k); kp_xyp.append([v["x"], v["y"], v.get("p", 1.0)])
            for k, v in ln.items():
                ln_i.append(row); ln_id.append(k); ln_xy.append([v["x_1"], v["y_1"], v["x_2"], v["y_2"]])
            valid.append(cam is not None)
            if cam is not None:
                Hm, e, pos, R, f = cam; Hs.append(Hm); errs.append(e); poss.append(pos); Rs.append(R); fs.append(f)
            else:
                Hs.append(np.full((3, 3), np.nan)); errs.append(np.nan)
                poss.append(np.full(3, np.nan)); Rs.append(np.full((3, 3), np.nan)); fs.append(np.nan)

    def flush():
        if not buf: return
        dets, kraw, lraw = detect_batch(model, model_l, buf, args.device,
                                        args.kp_threshold, args.line_threshold)
        kp_raw.extend(kraw); ln_raw.extend(lraw)
        for fi, (kp, ln) in zip(buf_idx, dets):
            pending.append((fi, pool.submit(_solve_task, (kp, ln, not args.no_pnl_refine))))
        buf.clear(); buf_idx.clear(); collect(block=len(pending) > 64 * args.solve_workers)   # bound the queue

    import queue, threading
    q = queue.Queue(maxsize=8 * args.batch)
    small = not isinstance(model, torch.nn.Module)           # ViTPose / YOLO take 960x540 frames: resize here, not in detect_batch
    def reader():                                            # decoding (all frames are grabbed, every stride-th kept), the
        try:                                                 # shot signature and the resize run beside the networks
            for fi in range(f0, f1):
                if not cap.grab(): break
                if (fi - f0) % args.stride: continue
                ok, bgr = cap.retrieve()
                if not ok: break
                sig = frame_signature(bgr)
                if small and bgr.shape[:2] != (540, 960): bgr = cv2.resize(bgr, (960, 540), interpolation=cv2.INTER_AREA)
                q.put((fi, bgr, sig))
        finally:
            q.put(None)
    threading.Thread(target=reader, daemon=True).start()
    while (item := q.get()) is not None:
        fi, bgr, sig = item
        buf.append(bgr); buf_idx.append(fi); sigs.append(sig)
        if len(buf) == args.batch:
            flush()
            if len(sigs) % 1000 < args.batch:
                el = time.time() - t0
                print(f"  [{fi - f0}/{f1 - f0}] detected={len(sigs)} solved={len(frames)} valid={int(np.sum(valid))} "
                      f"{len(frames) / el:.1f} fps", flush=True)
    flush(); cap.release(); collect(block=True); pool.shutdown()

    out_dir = args.out / args.game; out_dir.mkdir(parents=True, exist_ok=True)
    outp = out_dir / f"{args.tag}.npz"
    np.savez_compressed(
        outp, frames=np.array(frames, np.int64), valid=np.array(valid, bool),
        H=np.array(Hs, np.float64), rep_err=np.array(errs, np.float32),
        pos=np.array(poss, np.float64), R=np.array(Rs, np.float64), focal=np.array(fs, np.float64),
        kp_i=np.array(kp_i, np.int32), kp_id=np.array(kp_id, np.int16),
        kp_xyp=np.array(kp_xyp, np.float32).reshape(-1, 3),
        ln_i=np.array(ln_i, np.int32), ln_id=np.array(ln_id, np.int16),
        ln_xy=np.array(ln_xy, np.float32).reshape(-1, 4),
        sig=np.array(sigs, np.float16),
        kp_raw=np.array(kp_raw, np.float32), ln_raw=np.array(ln_raw, np.float32), img_wh=np.array([W, Hh]), fps=np.float64(fps), stride=np.int64(args.stride))
    v = np.array(valid)
    print(f"[done] frames={len(v)} valid={int(v.sum())} ({100 * v.mean():.1f}%) "
          f"{len(v) / (time.time() - t0):.1f} fps -> {outp}")


if __name__ == "__main__":
    main()
