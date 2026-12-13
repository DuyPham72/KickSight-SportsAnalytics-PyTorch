"""Download the trained weights (detector, ViTPose-S keypoints, five action models + thresholds) into weights/.

  python scripts/download_weights.py                    # from the GitHub release
  python scripts/download_weights.py path/to/weights.zip   # or a zip you already have

They are published as weights.zip on the repository's GitHub release. TensorRT engines are not included: build them
on your GPU (README "Quick Start"); without them the PyTorch weights are used.
"""
import io, sys, urllib.error, urllib.request, zipfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # run as python scripts/<name>.py
from kicksight.paths import ACTIONS, DETECTOR, KEYPOINTS, WEIGHTS

URL = "https://github.com/DuyPham72/KickSight-SportsAnalytics-PyTorch/releases/latest/download/weights.zip"
NEEDED = [DETECTOR, KEYPOINTS, ACTIONS / "snbas_eval.json"] + [ACTIONS / f"fold_{i}" / "best.pt" for i in range(5)]

if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else URL
    if Path(src).is_file():
        data = Path(src).read_bytes()
    else:
        print("downloading", src, "(177 MB)", flush=True)
        try:
            with urllib.request.urlopen(src) as r: data = r.read()
        except urllib.error.HTTPError as e:
            sys.exit(f"download failed ({e.code}): get weights.zip from the repository's Releases page and run\n"
                     f"  python scripts/download_weights.py path/to/weights.zip")
    zipfile.ZipFile(io.BytesIO(data)).extractall(WEIGHTS)
    missing = [p for p in NEEDED if not p.exists()]
    if missing: sys.exit("missing after extract: " + ", ".join(str(p.relative_to(WEIGHTS)) for p in missing))
    for p in NEEDED: print(" ", p.relative_to(WEIGHTS.parent), f"{p.stat().st_size / 1e6:.1f} MB")
    print("weights ready")
