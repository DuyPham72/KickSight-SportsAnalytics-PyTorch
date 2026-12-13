"""Stages 1-5 with the GPU and the CPU kept busy at the same time.

  python -m kicksight.pipeline                                   # all SN-BAS games, default outputs
  python -m kicksight.pipeline --games "<game>"          (ViTPose-S keypoints, the final system since 2026-12-05)
  python -m kicksight.pipeline --games "<game>" --kp-model hrnet   (PnLCalib's two HRNet networks, the earlier system)
  python -m kicksight.pipeline --video-root <folder of <name>/720p.mp4> --chunk-sec 60

Scheduling (no stage waits for work it does not need):
  * GPU: detection + tracking and PnLCalib of a chunk run side by side (one after the other when the GPU is short of
    memory, --gpu-jobs auto).
  * CPU: the refit of a chunk starts as soon as its PnLCalib output exists; it needs detection's tracks.csv only at its
    line-pixel step and waits for it there. Motion tracking and the close-up gate follow.
  * --chunk-sec N splits each video into N-second chunks, so the CPU stages of chunk k run while the GPU works on
    chunk k+1. The chunk outputs are merged into the same files an unchunked run writes. Each chunk gets its own
    camera-position estimate and no gap is bridged across a chunk boundary (docs/RESULTS.md 2e for the effect).

Each step is skipped when its output exists, so a stopped run resumes where it was (an interrupted step restarts).
Outputs: <tracks-root>/<game>/{tracks,ball}.csv; outputs/calibration/<game>/<tag>.npz (unchunked), dense_H<suffix>_gate.npz.
"""
import argparse, queue, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

from kicksight.paths import CALIB, GSR, HRNET, KEYPOINTS, ROOT, SNBAS
VIDEOS = SNBAS
PY = sys.executable
RUNNING, ERRORS = set(), []
# Peak GPU memory with detection and PnLCalib side by side, 720p, measured on an RTX 4070 Laptop (docs/RESULTS.md 2e):
# 5208 MiB with the TensorRT engines, 6668 MiB with the PyTorch networks; plus a 512 MiB margin.
BOTH_GPU_MIB = {"engine": 5208 + 512, "pytorch": 6668 + 512}   # shortcut: measured for HRNet; ViTPose-S is smaller, so this is a safe upper bound
VIT_S = KEYPOINTS
KP = {"vitpose_s": dict(tag="vit_raw", suffix="_vit", detect=["--kp-model", str(VIT_S), "--no-lines", "--kp-threshold", "0.5"], refit=["--kp-th", "0.3"]),   # 0.3: chosen on SoccerNet-GSR (docs/RESULTS.md 2)
      "hrnet": dict(tag="pnl_raw_trt", suffix="_trt", detect=[], refit=[])}


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def step(name, unit, out, cmd):
    if out.exists(): log(f"skip  {name:8s} {unit} (done)"); return
    if ERRORS: raise RuntimeError("stopped after an earlier failure")
    log(f"start {name:8s} {unit}"); t = time.time()
    p = subprocess.Popen([PY, "-u"] + cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
    RUNNING.add(p); so, se = p.communicate(); RUNNING.discard(p)
    if p.returncode != 0 or not out.exists():
        msg = f"{name} failed on {unit}:\n{so[-2000:]}\n{se[-3000:]}"
        log("FAILED " + msg); fail(RuntimeError(msg)); raise RuntimeError(msg)
    log(f"done  {name:8s} {unit} ({time.time() - t:.0f} s)")


def fail(e):
    """Record the error and stop the other running steps (a refit waiting for a failed detection would wait forever)."""
    ERRORS.append(e)
    for p in list(RUNNING): p.kill()


def auto_gpu_jobs(kp_model):
    """2 (detection and PnLCalib side by side) when the GPU has room for both, else 1."""
    try:
        free = int(subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                                  capture_output=True, text=True).stdout.split()[0])
    except Exception:
        return 1
    eng = VIT_S.with_suffix(".engine") if kp_model == "vitpose_s" else HRNET / "SV_kp.engine"
    mode = "engine" if eng.exists() else "pytorch"   # what keypoint_calib.py will use
    return 2 if free >= BOTH_GPU_MIB[mode] else 1


def chunks(video, chunk_sec):
    """[(index, start_sec, end_sec)] covering the video; end 0 = end of video. A short tail joins the last chunk."""
    if chunk_sec <= 0: return [(None, 0.0, 0.0)]
    import cv2
    cap = cv2.VideoCapture(str(video)); dur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / (cap.get(cv2.CAP_PROP_FPS) or 25.0); cap.release()
    starts = list(np.arange(0, dur, chunk_sec))
    if len(starts) > 1 and dur - starts[-1] < chunk_sec / 2: starts.pop()
    return [(i, float(s), float(starts[i + 1]) if i + 1 < len(starts) else 0.0) for i, s in enumerate(starts)]


def merge(game, n, tr, pnl, suffix):
    """Chunk outputs -> the files an unchunked run writes: tracks.csv (track ids made unique), ball.csv, dense_H<s>_gate.npz."""
    import pandas as pd
    parts = [tr / "_chunks" / f"c{i:03d}" / game for i in range(n)]
    out = tr / game; out.mkdir(parents=True, exist_ok=True)
    tk, off = [], 0
    for d in parts:
        t = pd.read_csv(d / "tracks.csv"); t["track_id"] += off; off = int(t.track_id.max()) + 1 if len(t) else off; tk.append(t)
    pd.concat(tk).to_csv(out / "tracks.csv.part", index=False, float_format="%.4f")
    pd.concat([pd.read_csv(d / "ball.csv") for d in parts]).to_csv(out / "ball.csv.part", index=False, float_format="%.4f")
    zs = [np.load(pnl / game / f"dense_H{suffix}_c{i:03d}_gate.npz") for i in range(n)]
    f0 = int(zs[0]["f0"]); N = max(int(z["f0"]) + len(z["valid"]) for z in zs) - f0
    H = np.full((N, 3, 3), np.nan, zs[0]["H"].dtype); valid = np.zeros(N, bool); source = np.zeros(N, np.int8)
    for z in zs:
        k = int(z["f0"]) - f0; m = len(z["valid"]); H[k:k + m] = z["H"]; valid[k:k + m] = z["valid"]; source[k:k + m] = z["source"]
    dst = pnl / game / f"dense_H{suffix}_gate.npz"
    with open(dst.with_suffix(".part"), "wb") as fh: np.savez_compressed(fh, f0=np.int64(f0), H=H, valid=valid, source=source)
    dst.with_suffix(".part").replace(dst)                        # atomic: a reader may open it mid-run
    (out / "tracks.csv.part").replace(out / "tracks.csv"); (out / "ball.csv.part").replace(out / "ball.csv")
    log(f"merged {game}: {n} chunks, valid {100 * valid.mean():.1f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", nargs="*"); ap.add_argument("--tracks-root", default="outputs/tracks")
    ap.add_argument("--kp-model", default="vitpose_s", choices=list(KP), help="pitch keypoint network: ViTPose-S (final) or PnLCalib's HRNet networks")
    ap.add_argument("--tag", help="keypoint output name (default vit_raw / pnl_raw_trt)"); ap.add_argument("--suffix", help="calibration file suffix (default _vit / _trt)")
    ap.add_argument("--video-root", type=Path, default=VIDEOS, help="folder of <game>/720p.mp4 (e.g. a folder holding a 5-minute clip)")
    ap.add_argument("--chunk-sec", type=float, default=0, help="split each video into chunks of this many seconds (0 = whole video)")
    ap.add_argument("--live", action="store_true", help="after each chunk: merge the chunks done so far and spot actions -> <tracks-root>/<game>/live/events.json")
    ap.add_argument("--gpu-jobs", default="auto", choices=["auto", "1", "2"], help="detection and PnLCalib side by side (2) or one after the other (1)")
    a = ap.parse_args(); kp = KP[a.kp_model]; a.tag = a.tag or kp["tag"]; a.suffix = a.suffix or kp["suffix"]
    vr = a.video_root; games = a.games or sorted(d.name for d in vr.iterdir() if (d / "720p.mp4").exists())
    tr, pnl = ROOT / a.tracks_root, CALIB
    jobs = auto_gpu_jobs(a.kp_model) if a.gpu_jobs == "auto" else int(a.gpu_jobs)
    if a.live and a.chunk_sec <= 0: a.chunk_sec = 150   # live events need chunks; 150 s keeps both sides under real time (docs/RESULTS.md 2e)
    log(f"GPU jobs side by side: {jobs}; chunks: {a.chunk_sec or 'off'} s{'; live' if a.live else ''}")
    spot = None
    if a.live:
        from kicksight.actions import live as live_actions; spot = live_actions.Spotter()
    ready = queue.Queue()
    plan = {g: chunks(vr / g / "720p.mp4", a.chunk_sec) for g in games}

    def names(g, ci):
        if ci is None: return tr, a.tag, a.suffix, g
        return tr / "_chunks" / f"c{ci:03d}", f"{a.tag}_c{ci:03d}", f"{a.suffix}_c{ci:03d}", f"{g} [chunk {ci}]"

    def gpu():
        try:
            with ThreadPoolExecutor(2) as ex:
                for g in games:
                    for ci, s0, s1 in plan[g]:
                        troot, tag, _, unit = names(g, ci); win = ["--start-sec", str(s0), "--end-sec", str(s1)]
                        det = lambda: step("detect", unit, troot / g / "ball.csv", ["-m", "kicksight.detection.detect_track", "--game", g, "--out-root", str(troot), "--video-root", str(vr)] + win)
                        cal = lambda: step("pnlcalib", unit, pnl / g / f"{tag}.npz", ["-m", "kicksight.calibration.keypoint_calib", "--game", g, "--stride", "5", "--no-pnl-refine",
                                                                                     "--tag", tag, "--video-root", str(vr)] + kp["detect"] + win)
                        if jobs == 2:
                            fd = ex.submit(det); cal(); ready.put((g, ci)); fd.result()   # the refit can start before detection ends
                        else:
                            cal(); ready.put((g, ci)); det()
        except Exception as e:
            if not ERRORS: fail(e)
        ready.put(None)

    def cpu():
        while (item := ready.get()) is not None and not ERRORS:
            g, ci = item; troot, tag, s, unit = names(g, ci); gd = pnl / g
            try:
                chunk = ["--bundle-chunk", "15000"] if "Blackburn" in g else []   # ponytail: hand-set for the one game whose camera position drifts (docs/RESULTS.md 2c)
                step("refit", unit, gd / f"dense_H{s}.npz", ["-m", "kicksight.calibration.ptz_refit", "--game", g, "--tag", tag, "--out-tag", s, "--tracks-root", str(troot),
                                                            "--video-root", str(vr), "--wait-tracks", "21600"] + kp["refit"] + chunk)
                step("track", unit, gd / f"dense_H{s}_trk.npz", ["-m", "kicksight.calibration.motion_tracking", "--game", g, "--in-tag", s, "--out-tag", f"{s}_trk", "--tracks-root", str(troot), "--video-root", str(vr)])
                step("gate", unit, gd / f"dense_H{s}_gate.npz", ["-m", "kicksight.calibration.closeup_gate", "--games", g, "--tracks-root", str(troot), "--inp", f"dense_H{s}_trk.npz",
                                                                "--out", f"dense_H{s}_gate.npz", "--calib", f"calib_refined{s}.npz"])
                last = ci is None or ci == len(plan[g]) - 1
                if ci is not None and (a.live or (last and not (pnl / g / f"dense_H{a.suffix}_gate.npz").exists())):
                    merge(g, ci + 1, tr, pnl, a.suffix)
                if spot:
                    r = spot(tr / g, pnl / g / f"dense_H{a.suffix}_gate.npz", final=last)
                    log(f"live  {unit}: playable to {r['ready_frame'] / 25:.0f} s, {len(r['events'])} events")
            except Exception as e:
                if not ERRORS: fail(e)

    t = time.time(); th = [threading.Thread(target=f) for f in (gpu, cpu)]
    for x in th: x.start()
    for x in th: x.join()
    if ERRORS:
        raise SystemExit(f"FAILED: {ERRORS[0]}")
    log(f"all done: {len(games)} games in {(time.time() - t) / 60:.1f} min")


if __name__ == "__main__":
    main()
