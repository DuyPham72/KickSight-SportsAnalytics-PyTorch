"""TensorRT FP16 engine for the detector (Ultralytics export, 736x1280, batch 1).

  python -m kicksight.detection.export_engine      -> weights/detector/player_best.engine

detect_track.py uses the engine when it exists. An engine only runs on the GPU and TensorRT version it was built with.
"""
from ultralytics import YOLO
from kicksight.paths import DETECTOR

if __name__ == "__main__":
    out = YOLO(str(DETECTOR)).export(format="engine", imgsz=(736, 1280), half=True, batch=1, device=0)
    print("->", out)
