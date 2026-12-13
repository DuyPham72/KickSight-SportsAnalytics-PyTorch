"""README "How it works" figure: the three stages, what each uses, and what each achieves (numbers from docs/RESULTS.md).

  python demo/make_pipeline_figure.py      -> demo/figures/pipeline.png
"""
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

INK, MUTED, LINE, CARD = "#0d0d0d", "#4d4d4d", "#ced4da", "#f8f9fa"
DET, CAL, ACT = "#6741d9", "#1c7ed6", "#12b886"            # same stage colours as figures/runtime.png
plt.rcParams.update({"font.family": "Segoe UI", "savefig.dpi": 200})

fig = plt.figure(figsize=(14, 4.9)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 140); ax.set_ylim(0, 49); ax.axis("off")


def card(x, w, colour, num, title, steps, result, y=6, h=36):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.6", fc=CARD, ec=LINE, lw=1.2))
    ax.add_patch(FancyBboxPatch((x, y + h - 7), w, 7, boxstyle="round,pad=0,rounding_size=1.6", fc=colour, ec=colour))
    ax.add_patch(plt.Rectangle((x, y + h - 7), w, 2, fc=colour, ec=colour))                    # square off the header bottom
    ax.text(x + 2, y + h - 3.5, f"{num}  {title}", color="white", fontsize=13, weight="semibold", va="center")
    for i, (head, sub) in enumerate(steps):
        yy = y + h - 9.6 - i * 4.3                                # heading, description on the line below
        ax.add_patch(plt.Circle((x + 2.6, yy), 0.55, color=colour))
        ax.text(x + 4.4, yy, head, fontsize=10.5, color=INK, va="center", weight="semibold")
        ax.text(x + 4.4, yy - 1.9, sub, fontsize=9, color=MUTED, va="center")
    ax.plot([x + 2, x + w - 2], [y + 5.7, y + 5.7], color=LINE, lw=1)
    ax.text(x + 2, y + 2.9, result, fontsize=10, color=colour, va="center", weight="semibold")


def arrow(x0, x1, y=24, label=None):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>", mutation_scale=16, lw=1.8, color=MUTED))
    if label: ax.text((x0 + x1) / 2, y + 1.6, label, ha="center", fontsize=9, color=MUTED, linespacing=1.1)


# input and output
ax.text(5, 26.5, "Broadcast\nvideo", ha="center", va="center", fontsize=12, color=INK, weight="semibold", linespacing=1.1)
ax.text(5, 20.5, "720p, 25 fps", ha="center", fontsize=9.5, color=MUTED)
card(12, 33, DET, "1", "Detection & tracking",
     [("YOLO26-m detector", "TensorRT FP16"), ("4 classes", "player, goalkeeper, referee, ball"), ("ByteTrack", "player identities"),
      ("Ball-track cleaner", "keeps one ball path")],
     "people AP 90.1  ·  ball AP 63.9")
card(51, 41, CAL, "2", "Camera calibration",
     [("ViTPose-S", "57 pitch landmarks"), ("PnLCalib", "landmarks → camera"), ("PTZ refit", "one camera position per shot"),
      ("Motion tracking", "optical flow across gaps"), ("Close-up gate", "drop unsupported frames")],
     "0.39 m median error  ·  66.8% of frames")
card(98, 30, ACT, "3", "Action spotting",
     [("Pitch positions", "players + ball, in metres"), ("7 s windows", "of every position"), ("Transformer", "5-fold ensemble"),
      ("Goal rule", "ball crosses goal line")],
     "macro-F1 0.763  ·  mAP@1 70.5")
arrow(9.5, 12); arrow(45, 51, label="player\nboxes"); arrow(92, 98, label="camera\nper frame")
arrow(128, 131.5)
for i, (lab, c) in enumerate((("PASS", ACT), ("KICK", ACT), ("GOAL", ACT))):
    ax.text(135.5, 30 - i * 5, lab, ha="center", va="center", fontsize=11, color="white", weight="semibold",
            bbox=dict(boxstyle="round,pad=0.35,rounding_size=0.4", fc=c, ec=c))
ax.text(135.5, 13.5, "with time\nand score", ha="center", fontsize=9, color=MUTED, linespacing=1.1)
# detector tracks also feed the action model directly (curved arrow over the calibration card)
ax.add_patch(FancyArrowPatch((30, 42), (112, 42), connectionstyle="arc3,rad=-0.12", arrowstyle="-|>", mutation_scale=16, lw=1.5,
                             color=MUTED, ls=(0, (4, 3))))
ax.text(71, 47.6, "tracks of players and ball", ha="center", fontsize=9, color=MUTED)
ax.text(70, 1.6, "All three stages together: 109 s for 5 minutes of video on an RTX 4070 Laptop GPU (2.75× faster than real time)",
        ha="center", fontsize=10, color=MUTED)
fig.savefig(Path(__file__).resolve().parent / "figures" / "pipeline.png", facecolor="white")
