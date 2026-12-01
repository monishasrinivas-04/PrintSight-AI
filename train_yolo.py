"""Train the YOLOv8 segmentation detector on synthetic defects (needs a GPU; use Colab).

    python train_yolo.py --train 1500 --val 200 --epochs 60
    python evaluate.py --split test --yolo runs/segment/printsight/weights/best.pt

Seeds never overlap with evaluate.py: training uses 100,000+, validation 200,000+,
while evaluation uses 0-99 (dev) and 10,000-10,199 (test).
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from printsight.yolo import export_dataset


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train", type=int, default=1500, help="training pages")
    p.add_argument("--val", type=int, default=200, help="validation pages")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--imgsz", type=int, default=800)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--data", default="data/yolo", help="where to write the dataset")
    p.add_argument("--model", default="yolov8n-seg.pt", help="starting weights (n, s or m)")
    a = p.parse_args()

    yaml = export_dataset(a.data, range(100_000, 100_000 + a.train), range(200_000, 200_000 + a.val))
    print(f"Dataset written: {yaml}")

    from ultralytics import YOLO

    model = YOLO(a.model)
    model.train(data=str(yaml), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, name="printsight",
                patience=15, fliplr=0.0, mosaic=0.5, hsv_h=0.0, hsv_s=0.0, hsv_v=0.0)
    # Colour augmentation is off: the channels are not colours here but scan / difference / reference.
    best = Path(model.trainer.save_dir) / "weights" / "best.pt"
    Path("models").mkdir(exist_ok=True)
    shutil.copy(best, "models/best.pt")
    print(f"Copied {best} -> models/best.pt (the dashboard picks it up automatically)")


if __name__ == "__main__":
    main()
