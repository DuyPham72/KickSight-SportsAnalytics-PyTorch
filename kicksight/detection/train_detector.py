"""Train the detector (player, goalkeeper, referee, ball): YOLO26-m (COCO) fine-tuned on 5 merged Roboflow soccer datasets.

  python -m kicksight.detection.train_detector      -> weights/detector/player_best.pt

Expects the merged dataset (YOLO format, classes ball / goalkeeper / player / referee) in data/roboflow/player_merged/.
"""
import time
from ultralytics import YOLO
from kicksight.paths import DETECTOR, ROBOFLOW, RUNS, WEIGHTS

DATA = ROBOFLOW / "data.yaml"
RUNS = RUNS / "detector"
OUT = DETECTOR

if __name__ == "__main__":
    t0 = time.time()
    base = WEIGHTS / "yolo26m.pt"
    model = YOLO(str(base) if base.exists() else "yolo26m.pt")
    model.train(
        data=str(DATA),
        epochs=120,
        imgsz=960,
        batch=4,
        device=0,
        project=str(RUNS),
        name="player_v2",
        exist_ok=True,
        patience=30,
        plots=False,
        verbose=True,
        amp=True,
        workers=0,
        optimizer="SGD",
        lr0=0.01,
        cos_lr=True,
        # moderate aug for domain diversity (close-ups, angles)
        hsv_h=0.015, hsv_s=0.7, hsv_v=0.5,
        degrees=5.0, translate=0.15, scale=0.6,
        shear=2.0, perspective=0.0005,
        flipud=0.0, fliplr=0.5,
        mosaic=0.5, mixup=0.1,
        close_mosaic=10,
    )
    best = RUNS / "player_v2" / "weights" / "best.pt"
    if best.exists():
        OUT.parent.mkdir(parents=True, exist_ok=True); OUT.write_bytes(best.read_bytes())
    print(f"[ok] detector -> {OUT}  elapsed={(time.time()-t0)/60:.1f} min")
