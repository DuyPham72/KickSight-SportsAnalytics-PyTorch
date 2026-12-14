"""What KickSight does differently, as figures and a demo with no broadcast pixels (SoccerNet video may not be published).

  figures/why_pitch_coordinates.png    same action model on three inputs: image pixels, per-frame calibration, KickSight
  calibration_side_by_side.gif         the same 20 s on a top-down pitch: per-frame calibration vs KickSight
  figures/camera_stability.png         where the image centre lands on the pitch, frame by frame, over both test games
  figures/precision_recall.png         what mAP@1 60.0 vs 70.5 means: pass precision-recall and AP per class

"Per-frame calibration" is the usual approach: the keypoint network + camera solver on each frame on its own, no
PTZ refit, motion tracking or close-up gate. Needs the pipeline outputs and the video of Reading - Fulham (test game):
  python demo/make_comparison.py
"""
import subprocess, sys
from pathlib import Path
import cv2, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # run as python demo/make_comparison.py
from kicksight.paths import CALIB, OUTPUTS, SNBAS, TRACKS
from kicksight.actions import features as D
from kicksight.export_results import minimap, team_of_tracks, vote_class, WHITE

GAME = "2019-10-01 - Reading - Fulham"
TEST = [GAME, "2019-10-01 - Stoke City - Huddersfield Town"]
# post-processing (threshold, NMS frames) per class, each tuned on its own 5 validation games (actions/evaluate.py)
CFG = {"per-frame": [(0.3, 25), (0.5, 25), (0.5, 25)], "KickSight": [(0.4, 10), (0.4, 10), (0.5, 25)]}
CLIP = (17000, 17500)                   # 11:20-11:40: most per-frame failures in that minute
OUT = Path(__file__).resolve().parent
OURS, BASE, INK, MUTED, GRID = "#12b886", "#adb5bd", "#0d0d0d", "#4d4d4d", "#e9ecef"
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 11, "savefig.dpi": 200})


def per_frame(raw):
    """The usual approach as a dense file: each frame takes the camera solved on the nearest sampled frame (every 5th),
    valid where the solver returned a camera. No shot cuts, smoothing, fixed camera position, tracking or gate."""
    fr = raw["frames"].astype(np.int64); ok = raw["valid"] & (raw["focal"] > 0) & np.isfinite(raw["H"]).all((1, 2))
    s = int(raw["stride"]); f0, M = int(fr[0]), int(fr[-1] - fr[0] + 1 + s // 2)
    q = np.arange(M) + f0; j = np.clip(np.searchsorted(fr, q), 1, len(fr) - 1)
    j = np.where(np.abs(fr[j - 1] - q) <= np.abs(fr[j] - q), j - 1, j)
    keep = (np.abs(fr[j] - q) <= s // 2) & ok[j]
    H = np.full((M, 3, 3), np.nan); H[keep] = raw["H"][j[keep]] / raw["H"][j[keep]][:, 2:3, 2:3]
    return dict(f0=f0, H=H, valid=keep)


def H_at(d, f):
    k = f - int(d["f0"])
    return d["H"][k].astype(np.float64) if 0 <= k < len(d["valid"]) and d["valid"][k] else None


def project(H, pts): return D._project(np.repeat(H[None], len(pts), 0), pts) if len(pts) else np.zeros((0, 2))


def fig_inputs():
    """Test-game scores (docs/RESULTS.md: table 1 row #1, the ViTPose-S per-frame row, final #12)."""
    names = ["Image pixels\n(no calibration)", "Per-frame\ncalibration", "KickSight"]
    macro, mAP = [0.231, (0.801 + 0.620 + 0.769) / 3, 0.763], [21.2, 60.0, 70.5]
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.2)); fig.subplots_adjust(0.16, 0.08, 0.98, 0.8, wspace=0.75)
    for ax, v, title, fmt, top in ((axs[0], macro, "macro-F1 (pass, kick, goal)", "{:.3f}", 1.0), (axs[1], mAP, "mAP@1", "{:.1f}", 100)):
        y = np.arange(3)[::-1]
        ax.barh(y, v, height=0.56, color=[BASE, BASE, OURS])
        for yi, vi in zip(y, v): ax.text(vi + top * 0.015, yi, fmt.format(vi), va="center", fontsize=11, color=INK)
        ax.set_yticks(y, names, fontsize=10.5); ax.set_xlim(0, top * 1.12); ax.set_title(title, loc="left", fontsize=12, color=INK)
        ax.tick_params(colors=MUTED, labelsize=10); ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True)
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    fig.text(0.01, 0.95, "Same action model, same two test games; only the input changes", fontsize=13, color=INK, weight="semibold")
    fig.savefig(OUT / "figures" / "why_pitch_coordinates.png", facecolor="white"); plt.close(fig)


def gif_side_by_side(base, ours):
    """Players (box bottoms) and ball through each side's homography, no smoothing on either side."""
    f0, f1 = CLIP; video = SNBAS / GAME / "720p.mp4"
    t = pd.read_csv(TRACKS / GAME / "tracks.csv"); t = vote_class(t[(t.frame >= f0) & (t.frame < f1) & t.class_id.isin([1, 2, 3])])
    team = team_of_tracks(video, t, f0, f1)
    boxes = {int(f): d[["class_id", "x1", "y1", "x2", "y2", "track_id"]].values for f, d in t.groupby("frame")}
    b = pd.read_csv(TRACKS / GAME / "ball.csv")
    b = b[D.select_ball_track(b.frame.values, np.c_[(b.x1 + b.x2) / 2, (b.y1 + b.y2) / 2], b.conf.values)]
    ball = {int(r.frame): np.array([[(r.x1 + r.x2) / 2, (r.y1 + r.y2) / 2]]) for r in b.itertuples()}
    W = 480; tmp = OUT / "_side.mp4"; size = (2 * W + 12, int(W * D.PH / D.PW) + 56)
    vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), 25, size)
    for f in range(f0, f1):
        bx = boxes.get(f, np.zeros((0, 6))); feet = np.c_[(bx[:, 1] + bx[:, 3]) / 2, bx[:, 4]]
        tm = [3 if c == 3 else team.get(int(i), 2) for c, i in zip(bx[:, 0], bx[:, 5])]
        panes = []
        for d in (base, ours):
            H = H_at(d, f)
            if H is None: panes.append(minimap([], [], None, False, w=W)); continue
            bm = project(H, ball[f])[0] if f in ball else None
            panes.append(minimap(project(H, feet), tm, bm, True, w=W))
        im = np.full((size[1], size[0], 3), 255, np.uint8); im[56:, :W] = panes[0]; im[56:, W + 12:] = panes[1]
        for x, txt, col in ((0, "Per-frame calibration (usual approach)", (120, 120, 120)), (W + 12, "KickSight", (134, 184, 18))):
            cv2.putText(im, txt, (x + 4, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, col, 2, cv2.LINE_AA)
        cv2.putText(im, f"Reading - Fulham {int(f / 25) // 60}:{int(f / 25) % 60:02d}   same players, same frame",
                    (4, 47), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (77, 77, 77), 1, cv2.LINE_AA)
        vw.write(im)
    vw.release()
    gif = OUT / "calibration_side_by_side.gif"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp), "-vf", "fps=10,split[a][b];[a]palettegen[p];[b][p]paletteuse", str(gif)], check=True)
    tmp.unlink(); print(f"{gif.name}: {gif.stat().st_size / 1e6:.1f} MB")


def centre_on_pitch(d):
    """Where the image centre lands on the pitch (m, pitch-centred), NaN without a camera."""
    v = d["valid"]; c = D._project(np.where(v[:, None, None], d["H"], np.eye(3)), np.tile([640.0, 360.0], (len(v), 1)))
    return np.where(v[:, None], c, np.nan)


def draw_pitch(ax):
    kw = dict(color="#ced4da", lw=1, zorder=0)
    ax.plot([-52.5, 52.5, 52.5, -52.5, -52.5], [-34, -34, 34, 34, -34], **kw); ax.plot([0, 0], [-34, 34], **kw)
    ax.add_patch(plt.Circle((0, 0), 9.15, fill=False, **kw))
    for sx in (-1, 1): ax.plot([sx * 52.5, sx * 36, sx * 36, sx * 52.5], [-20.16, -20.16, 20.16, 20.16], **kw)


def fig_camera_stability(cams):
    """Left: one minute of the image centre on the pitch. Middle: how far it strays from a smooth path in 0.2 s,
    both test games. Right: share of frames whose camera points far outside the pitch."""
    fig = plt.figure(figsize=(13, 4.1)); gs = fig.add_gridspec(1, 3, width_ratios=[1.45, 1.2, 0.62], wspace=0.32)
    fig.subplots_adjust(0.04, 0.13, 0.98, 0.8)
    ax = fig.add_subplot(gs[0]); draw_pitch(ax); lim = (64, 44)
    for name, col, lw in (("per-frame", BASE, 0.8), ("KickSight", OURS, 2.0)):
        d = cams[GAME][name]; c = centre_on_pitch(d)[slice(17000 - int(d["f0"]), 18500 - int(d["f0"]))]
        ax.plot(*np.clip(c, [-lim[0], -lim[1]], lim).T, color=col, lw=lw, label=name, zorder=2 if name == "KickSight" else 1)
        out = np.isfinite(c[:, 0]) & ((np.abs(c[:, 0]) > lim[0]) | (np.abs(c[:, 1]) > lim[1]))
        if out.any(): ax.scatter(*np.clip(c[out], [-lim[0], -lim[1]], lim).T, s=14, color="#e03131", zorder=3, label="beyond this view")
    ax.set_xlim(-lim[0], lim[0]); ax.set_ylim(-lim[1], lim[1]); ax.set_aspect("equal"); ax.axis("off")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.17), ncol=3, frameon=False, fontsize=9.5)
    ax.set_title("Reading – Fulham 11:20–12:20: where the camera points", loc="left", fontsize=11, color=INK)
    ax = fig.add_subplot(gs[1]); stats = {}
    for name, col in (("per-frame", BASE), ("KickSight", OURS)):
        j = []
        for g in TEST:
            P = centre_on_pitch(cams[g][name])[::5]; dd = np.linalg.norm(P[2:] - 2 * P[1:-1] + P[:-2], axis=1); j.append(dd[np.isfinite(dd)])
        j = np.sort(np.concatenate(j)); stats[name] = np.percentile(j, [50, 99])
        ax.plot(j, 1 - np.arange(len(j)) / len(j), color=col, lw=2.2, label=f"{name}\nmedian {stats[name][0]:.2f} m, worst 1% {stats[name][1]:.1f} m")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(0.03, 300); ax.set_ylim(1e-3, 1)
    ax.axvline(5, ymax=0.55, color=MUTED, lw=0.8, ls="--"); ax.text(5.8, 1.2e-3, "5 m in 0.2 s:\nno camera\nmoves like that", fontsize=9, color=MUTED, va="bottom")
    ax.set_xlabel("jump of the image centre on the pitch in 0.2 s (m)", fontsize=10, color=MUTED)
    ax.set_ylabel("share of 0.2 s steps with a larger jump", fontsize=10, color=MUTED)
    ax.set_title("Jitter, both test games", loc="left", fontsize=11, color=INK); ax.legend(loc="upper right", frameon=False, fontsize=8.5)
    ax = fig.add_subplot(gs[2]); off = []
    for name in ("per-frame", "KickSight"):
        n = m = 0
        for g in TEST:
            c = centre_on_pitch(cams[g][name]); ok = np.isfinite(c[:, 0]); n += ok.sum()
            m += (np.maximum(np.abs(c[ok, 0]) - 52.5, np.abs(c[ok, 1]) - 34) > 5).sum()
        off.append(100 * m / n)
    ax.bar([0, 1], off, color=[BASE, OURS], width=0.6)
    for x, v in enumerate(off): ax.text(x, v + 0.03, f"{v:.2f}%" if v >= 0.01 else "<0.01%", ha="center", fontsize=11, color=INK)
    ax.set_xticks([0, 1], ["per-frame", "KickSight"]); ax.set_ylim(0, max(off) * 1.3); ax.set_yticks([])
    ax.set_title("Camera points > 5 m\noutside the pitch", loc="left", fontsize=11, color=INK)
    for a in fig.axes[1:]:
        a.tick_params(colors=MUTED, labelsize=9.5)
        for sp in ("top", "right"): a.spines[sp].set_visible(False)
    fig.text(0.01, 0.94, "Per-frame calibration jumps; KickSight's camera moves the way a real camera does",
             fontsize=13, color=INK, weight="semibold")
    fig.savefig(OUT / "figures" / "camera_stability.png", facecolor="white"); plt.close(fig)
    print("jitter median / p99", stats, "far off pitch %", off)


def test_probs(cams, device):
    """Ensemble scores on the test games through each calibration (cached in outputs/figures_data/)."""
    import argparse, torch
    from kicksight.actions import evaluate as E
    from kicksight.actions.model import ActionHead
    cache = OUTPUTS / "figures_data" / "test_probs.npz"
    if cache.exists(): z = np.load(cache); return {k: z[k].astype(np.float32) for k in z.files}
    models = []
    for i in range(5):
        ck = torch.load(Path("weights/action_head") / f"fold_{i}" / "best.pt", map_location=device, weights_only=False)
        m = ActionHead(num_fg_classes=3, **ck["arch"]).to(device); m.load_state_dict(ck["model"]); models.append(m.eval())
    out = {}
    for g in TEST:
        b = cams[g]["per-frame"]
        np.savez(CALIB / g / "dense_H_vit_perframe.npz", f0=b["f0"], H=np.where(b["valid"][:, None, None], b["H"], np.eye(3)), valid=b["valid"])
        for name, dn in (("per-frame", "dense_H_vit_perframe.npz"), ("KickSight", "dense_H_vit_gate.npz")):
            G = E.load_game(g, "pitch", argparse.Namespace(tracks_root=TRACKS, calib_root=CALIB, dense_name=dn))
            p = np.mean([D.frame_probs(m, G, device) for m in models], 0); p[:, 2] = D.goal_rule_score(G.feats); out[f"{name}|{g}"] = p
    cache.parent.mkdir(parents=True, exist_ok=True); np.savez_compressed(cache, **{k: v.astype(np.float16) for k, v in out.items()})
    return out


def fig_precision_recall(probs):
    """mAP@1 is the mean over the classes of the area under each precision-recall curve (1 s tolerance)."""
    from kicksight.actions import evaluate as E
    class G: pass
    games = {}
    for g in TEST:
        n = len(probs[f"KickSight|{g}"]); x = G(); x.events = D.load_events(SNBAS / g / "Labels-ball.json", n); games[g] = x
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.1), gridspec_kw=dict(width_ratios=[1.15, 1])); fig.subplots_adjust(0.07, 0.14, 0.98, 0.8, wspace=0.28)
    ap = {}
    for name, col in (("per-frame", BASE), ("KickSight", OURS)):
        ps = [probs[f"{name}|{g}"] for g in TEST]; r = E.official_map_at1(list(games.values()), ps, CFG[name]); ap[name] = r
        pr = []
        for th in np.linspace(0.02, 0.98, 49):
            tp, fp, fn = E.counts(list(games.values()), ps, 0, th, CFG[name][0][1]); pr.append((tp / max(tp + fp, 1), tp / (tp + fn)))
        P, R = np.array(pr).T; axs[0].plot(R, P, color=col, lw=2.4, label=f"{name}: pass AP {r['AP@1']['pass']:.1f}")
        r90 = R[P >= 0.9].max(); axs[0].plot([r90], [0.9], "o", color=col, ms=7)
        axs[0].annotate(f"{name}: {100 * r90:.0f}% of passes found", (r90, 0.9), (0.42, 0.75 if name == "KickSight" else 0.82), ha="center",
                        fontsize=9.5, color=INK, arrowprops=dict(arrowstyle="->", color=col, lw=1.2))
    axs[0].axhline(0.9, color=MUTED, lw=0.8, ls="--"); axs[0].set_xlim(0, 1); axs[0].set_ylim(0.5, 1.0)
    axs[0].set_xlabel("recall: share of the 2,057 test passes found", fontsize=10, color=MUTED)
    axs[0].set_ylabel("precision: share of predictions that are real", fontsize=10, color=MUTED)
    axs[0].set_title("Passes: at 90% precision", loc="left", fontsize=11, color=INK); axs[0].legend(loc="lower left", frameon=False, fontsize=9.5)
    cls = [("pass", "pass\n2,057 events"), ("shot", "kick\n44 events"), ("goal", "goal\n6 events")]; x = np.arange(3)
    for k, (name, col) in enumerate((("per-frame", BASE), ("KickSight", OURS))):
        v = [ap[name]["AP@1"][c] for c, _ in cls]
        axs[1].bar(x + (k - 0.5) * 0.36, v, 0.34, color=col, label=f"{name}: mAP@1 {ap[name]['mAP@1']:.1f}")
        for xi, vi in zip(x, v): axs[1].text(xi + (k - 0.5) * 0.36, vi + 1, f"{vi:.0f}", ha="center", fontsize=9.5, color=INK)
    axs[1].set_xticks(x, [l for _, l in cls]); axs[1].set_ylim(0, 100); axs[1].set_ylabel("average precision (AP@1)", fontsize=10, color=MUTED)
    axs[1].set_title("mAP@1 = mean of the three APs", loc="left", fontsize=11, color=INK); axs[1].legend(loc="upper right", frameon=False, fontsize=9.5)
    for a in axs:
        a.tick_params(colors=MUTED, labelsize=9.5)
        for sp in ("top", "right"): a.spines[sp].set_visible(False)
    fig.text(0.01, 0.94, "Same action model, same two test games; only the calibration changes", fontsize=13, color=INK, weight="semibold")
    fig.savefig(OUT / "figures" / "precision_recall.png", facecolor="white"); plt.close(fig)
    print({k: v["mAP@1"] for k, v in ap.items()})


if __name__ == "__main__":
    import torch
    cams = {g: {"per-frame": per_frame(np.load(CALIB / g / "vit_raw.npz")), "KickSight": dict(np.load(CALIB / g / "dense_H_vit_gate.npz"))} for g in TEST}
    base, ours = cams[GAME]["per-frame"], cams[GAME]["KickSight"]
    fig_inputs(); fig_camera_stability(cams); fig_precision_recall(test_probs(cams, "cuda" if torch.cuda.is_available() else "cpu"))
    gif_side_by_side(base, ours)
