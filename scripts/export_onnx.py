"""Export the demo models to ONNX for the in-browser demo (space/).

Every export has NMS built in, so all three share one output: [1, 1000, 6] =
x1, y1, x2, y2, score, class in letterboxed pixels, with scores down to 0.05.

Use Ultralytics 8.4.244 (the version the YOLO26n runs were trained with). Exporting YOLO26n
with 8.4.219 from requirements-lock.txt gives scores that do not match the PyTorch checkpoint.

    pip install ultralytics==8.4.244 onnx onnxslim onnxruntime
    python scripts/export_onnx.py
"""
from __future__ import annotations

import shutil
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results/week5_official_outputs"
OUT = ROOT / "space/models"
MODELS = [("yolo11n_800", 800), ("yolo26n_800", 800), ("yolo26n_640", 640)]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, imgsz in MODELS:
        ckpt = RUNS / name / "seed_0/train/weights/best.pt"
        onnx = Path(YOLO(str(ckpt)).export(format="onnx", imgsz=imgsz, opset=17, simplify=True, nms=True, conf=0.05))
        shutil.move(onnx, OUT / f"{name}.onnx")
        print(OUT / f"{name}.onnx")


if __name__ == "__main__":
    main()
