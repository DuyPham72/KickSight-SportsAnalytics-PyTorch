"""Stage 1: run the player+ball YOLO model on a game and write tracks.csv + ball.csv.

Uses Ultralytics' ByteTrack (BoT-SORT 2026-11-13 to 11-16, see docs/RESULTS.md 2d) on the YOLO26 TensorRT engine when built
(run_batched: pipelined, GPU-bound; the .pt weights go through Ultralytics' predict, run_one). Pitch calibration is handled separately
by kicksight/calibration/keypoint_calib.py (PnLCalib) — this script does NOT produce pitch.csv.

Outputs:
  outputs/<game>/tracks.csv   frame,track_id,class_id,x1,y1,x2,y2,conf  (all classes)
  outputs/<game>/ball.csv     frame,x1,y1,x2,y2,conf                     ball candidates, conf >= 0.05
"""
from __future__ import annotations
import argparse
import csv
from pathlib import Path

from ultralytics import YOLO

from kicksight.paths import DETECTOR, ROOT, SNBAS, TRACKS
VIDEOS_ROOT = SNBAS
BALL_CLASS = 0


def default_weights() -> Path:
    """TensorRT engine if built on this machine (YOLO(".pt").export(format="engine", imgsz=(736, 1280), half=True)), else the .pt."""
    e = DETECTOR.with_suffix(".engine")
    return e if e.exists() else DETECTOR


def run_one(video: Path, out: Path, weights: Path, imgsz: int, device: str, tracker: str = "bytetrack.yaml",
            track_conf: float = 0.3, ball_conf: float = 0.05, start_frame: int = 0, end_frame: int = 0):
    """One YOLO pass per frame: boxes >= track_conf go to the tracker (as model.track(conf=track_conf) does),
    ball boxes >= ball_conf are the ball candidates.
    start_frame/end_frame (end 0 = end of video): process only that window; frame numbers stay absolute."""
    from ultralytics.trackers.track import TRACKER_MAP
    from ultralytics.utils import YAML, IterableSimpleNamespace
    from ultralytics.utils.checks import check_yaml
    out.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(weights), task="detect")
    cfg = IterableSimpleNamespace(**YAML.load(check_yaml(tracker))); trk = TRACKER_MAP[cfg.tracker_type](args=cfg)
    with (out / "tracks.csv.part").open("w", newline="") as tf, (out / "ball.csv.part").open("w", newline="") as bf:
        tw = csv.writer(tf); tw.writerow(["frame","track_id","class_id","x1","y1","x2","y2","conf"])
        bw = csv.writer(bf); bw.writerow(["frame","x1","y1","x2","y2","conf"])
        kw = dict(imgsz=imgsz, conf=ball_conf, device=device, half=True, verbose=False)
        if start_frame or end_frame:
            import cv2
            def window():
                cap = cv2.VideoCapture(str(video)); cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
                for _ in range(start_frame, end_frame or int(cap.get(cv2.CAP_PROP_FRAME_COUNT))):
                    ok, im = cap.read()
                    if not ok: break
                    yield model.predict(im, **kw)[0]
                cap.release()
            results = window()
        else:
            results = model.predict(source=str(video), stream=True, **kw)
        for i, res in enumerate(results, start_frame):
            b = res.boxes
            for (x1,y1,x2,y2), conf in zip(b.xyxy[b.cls == BALL_CLASS].cpu().numpy(), b.conf[b.cls == BALL_CLASS].cpu().numpy()):
                bw.writerow([i, f"{x1:.2f}", f"{y1:.2f}", f"{x2:.2f}", f"{y2:.2f}", f"{conf:.4f}"])
            tracks = trk.update(b[b.conf >= track_conf].cpu().numpy(), res.orig_img, feats=None)   # x1,y1,x2,y2,id,conf,cls,idx
            h, w = res.orig_shape
            for x1, y1, x2, y2, tid, conf, c, _ in tracks:
                x1, x2, y1, y2 = min(max(x1, 0), w), min(max(x2, 0), w), min(max(y1, 0), h), min(max(y2, 0), h)   # as Results.update clips
                tw.writerow([i, int(tid), int(c), f"{x1:.2f}", f"{y1:.2f}", f"{x2:.2f}", f"{y2:.2f}", f"{conf:.4f}"])
    (out / "tracks.csv.part").replace(out / "tracks.csv"); (out / "ball.csv.part").replace(out / "ball.csv")


def load_engine(path: Path):
    """Ultralytics .engine file = 4-byte length + JSON metadata + serialized TensorRT engine."""
    import json, tensorrt as trt
    raw = path.read_bytes(); n = int.from_bytes(raw[:4], "little"); meta = json.loads(raw[4:4 + n])
    eng = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(raw[4 + n:])
    return meta, eng


def nms_cpu(y, conf_thres: float = 0.05, iou_thres: float = 0.7, max_det: int = 300, max_wh: int = 7680):
    """Ultralytics' non_max_suppression (best class per box, per-class NMS) with one GPU sync per batch: the boxes above
    conf_thres (tens per frame) are gathered on the GPU and the NMS runs on the CPU. Ultralytics' version syncs on every
    step of every frame (4 ms per frame here, as long as the network)."""
    import torch, torchvision
    from ultralytics.utils.ops import xywh2xyxy
    bi, ni = (y[:, 4:].amax(1) > conf_thres).nonzero(as_tuple=True)
    cand, bi = y[bi, :, ni].cpu(), bi.cpu()
    out = []
    for k in range(len(y)):
        x = cand[bi == k]
        if not len(x): out.append(torch.zeros((0, 6))); continue
        box = xywh2xyxy(x[:, :4]); conf, j = x[:, 4:].max(1, keepdim=True)
        keep = torchvision.ops.nms(box + j * max_wh, conf.view(-1), iou_thres)[:max_det]
        out.append(torch.cat((box, conf, j.float()), 1)[keep])
    return out


def run_batched(video: Path, out: Path, engine: Path, batch: int = 8, tracker: str = "bytetrack.yaml",
                track_conf: float = 0.3, ball_conf: float = 0.05, start_frame: int = 0, end_frame: int = 0):
    """Same outputs as run_one (checked: identical CSVs), faster: frames are read in one thread, letterboxed on the GPU,
    run through the engine on its own CUDA stream while the previous frame's NMS (nms_cpu) and box scaling run on the CPU,
    and the tracker and CSV writing run in a third thread, so the GPU never waits for the CPU work of a frame."""
    import queue, threading, cv2, numpy as np, torch
    from ultralytics.engine.results import Boxes
    from ultralytics.trackers.track import TRACKER_MAP
    from ultralytics.utils import YAML, IterableSimpleNamespace, ops
    from ultralytics.utils.checks import check_yaml
    meta, eng = load_engine(engine); ih, iw = meta["imgsz"]; ctx = eng.create_execution_context()
    assert batch <= meta.get("batch", 1), f"--batch {batch} but the engine was exported with batch {meta.get('batch', 1)}"
    names = [eng.get_tensor_name(i) for i in range(eng.num_io_tensors)]; inp, outp = names
    out.mkdir(parents=True, exist_ok=True); dev = torch.device("cuda:0")
    cap = cv2.VideoCapture(str(video)); cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    last = end_frame or int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    from ultralytics.data.augment import LetterBox
    lb = LetterBox((ih, iw), auto=False, stride=32)           # Ultralytics' own resize + pad, as predict() does for an engine
    frames, dets = queue.Queue(maxsize=4 * batch), queue.Queue(maxsize=8)
    err, stop = [], threading.Event()

    def put(q, x):                                            # gives up when the main loop has stopped (no hung thread)
        while not stop.is_set():
            try: q.put(x, timeout=0.5); return
            except queue.Full: pass

    def reader():
        try:
            for _ in range(start_frame, last):
                ok, im = cap.read()
                if not ok or stop.is_set(): break
                put(frames, (im, lb(image=im)))
        except Exception as e: err.append(e); stop.set()
        finally: put(frames, None); cap.release()

    def writer():
        try:
            cfg = IterableSimpleNamespace(**YAML.load(check_yaml(tracker))); trk = TRACKER_MAP[cfg.tracker_type](args=cfg)
            with (out / "tracks.csv.part").open("w", newline="") as tf, (out / "ball.csv.part").open("w", newline="") as bf:
                tw = csv.writer(tf); tw.writerow(["frame","track_id","class_id","x1","y1","x2","y2","conf"])
                bw = csv.writer(bf); bw.writerow(["frame","x1","y1","x2","y2","conf"])
                while (item := dets.get()) is not None:
                    i, d, im = item; b = Boxes(d, im.shape[:2])
                    for x1, y1, x2, y2, conf in d[d[:, 5] == BALL_CLASS, :5]:
                        bw.writerow([i, f"{x1:.2f}", f"{y1:.2f}", f"{x2:.2f}", f"{y2:.2f}", f"{conf:.4f}"])
                    h, w = im.shape[:2]
                    for x1, y1, x2, y2, tid, conf, c, _ in trk.update(b[b.conf >= track_conf], im, feats=None):
                        x1, x2, y1, y2 = min(max(x1, 0), w), min(max(x2, 0), w), min(max(y1, 0), h), min(max(y2, 0), h)
                        tw.writerow([i, int(tid), int(c), f"{x1:.2f}", f"{y1:.2f}", f"{x2:.2f}", f"{y2:.2f}", f"{conf:.4f}"])
        except Exception as e: err.append(e); stop.set()

    threads = [threading.Thread(target=reader, daemon=True), threading.Thread(target=writer, daemon=True)]
    for t in threads: t.start()
    eng_stream, cur = torch.cuda.Stream(device=dev), torch.cuda.current_stream(dev)
    def post(pending):                                       # CPU work of batch k, while the engine runs batch k+1
        nonlocal i
        y, ims, ev = pending; cur.wait_event(ev); y.record_stream(cur)
        for d, im in zip(nms_cpu(y, ball_conf, 0.7), ims):
            d[:, :4] = ops.scale_boxes((ih, iw), d[:, :4], im.shape[:2])
            put(dets, (i, d.numpy(), im)); i += 1
    i, done, pending = start_frame, False, None
    try:
        while not done and not err:
            ims, lbs = [], []
            while len(ims) < batch:
                item = frames.get()
                if item is None: done = True; break
                ims.append(item[0]); lbs.append(item[1])
            if ims:
                with torch.cuda.stream(eng_stream):
                    img = torch.from_numpy(np.stack(lbs)).to(dev, non_blocking=True).permute(0, 3, 1, 2).flip(1)
                    img = img.float().div_(255).contiguous()
                    assert ctx.set_input_shape(inp, tuple(img.shape)), f"engine does not take input {tuple(img.shape)}"
                    y = torch.empty(tuple(ctx.get_tensor_shape(outp)), dtype=torch.float32, device=dev)
                    ctx.set_tensor_address(inp, img.data_ptr()); ctx.set_tensor_address(outp, y.data_ptr())
                    assert ctx.execute_async_v3(eng_stream.cuda_stream)
                    ev = torch.cuda.Event(); ev.record(eng_stream)
            if pending: post(pending)
            pending = (y, ims, ev) if ims else None
        if pending: post(pending)
    finally:
        if err or not done: stop.set()
        put(dets, None)
        for t in threads: t.join(timeout=600)
    if err: raise err[0]
    (out / "tracks.csv.part").replace(out / "tracks.csv"); (out / "ball.csv.part").replace(out / "ball.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", help="single game folder name (optional; else all games)")
    ap.add_argument("--video-name", default="720p.mp4")
    ap.add_argument("--video-root", type=Path, default=VIDEOS_ROOT)
    ap.add_argument("--start-sec", type=float, default=0.0); ap.add_argument("--end-sec", type=float, default=0.0, help="0 = end of video")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--device", default="0")
    ap.add_argument("--weights", type=Path, default=default_weights())
    ap.add_argument("--out-root", type=Path, default=TRACKS)
    ap.add_argument("--tracker", default="bytetrack.yaml", help="Ultralytics tracker config; ByteTrack is 40% faster than BoT-SORT (60 vs 43 fps) with the same action F1; botsort.yaml tracks better (HOTA 56.8 vs 53.4, docs/RESULTS.md 2d)")
    ap.add_argument("--batch", type=int, default=1, help="frames per engine call; >1 needs an engine exported with dynamic=True and that batch (no faster on an RTX 4070 Laptop)")
    args = ap.parse_args()

    games = [args.video_root / args.game] if args.game else sorted(d for d in args.video_root.iterdir() if d.is_dir())
    for i, g in enumerate(games, 1):
        video = g / args.video_name
        out = args.out_root / g.name
        if not video.exists():
            print(f"[{i}/{len(games)}] SKIP {g.name} (no {args.video_name})")
            continue
        if (out / "tracks.csv").exists() and (out / "ball.csv").exists():
            print(f"[{i}/{len(games)}] SKIP {g.name} (done)")
            continue
        print(f"[{i}/{len(games)}] {g.name}")
        import cv2
        fps = cv2.VideoCapture(str(video)).get(cv2.CAP_PROP_FPS) or 25.0     # frame = int(sec * fps), as keypoint_calib.py
        win = dict(start_frame=int(args.start_sec * fps), end_frame=int(args.end_sec * fps))
        if args.weights.suffix == ".engine":                 # 52 instead of 73 s per 5 min, identical CSVs (docs/RESULTS.md 2e)
            run_batched(video, out, args.weights, args.batch, args.tracker, **win)
        else:
            run_one(video, out, args.weights, args.imgsz, args.device, args.tracker, **win)
    print("[done]")


if __name__ == "__main__":
    main()
