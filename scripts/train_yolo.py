"""Fine-tune a YOLO detector on the converted RDD2022 data.

  python scripts/train_yolo.py --epochs 50              # full run on a GPU
  python scripts/train_yolo.py --epochs 3 --fraction 0.1  # 10-minute sanity run

Starts from COCO-pretrained weights (transfer learning) unless --scratch.
The best checkpoint is copied to models/yolo_best.pt, which the app and eval use.
"""
import argparse
import shutil
from pathlib import Path

import _bootstrap  # noqa: F401
from roadscan import config


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--data", default=str(config.RDD_YAML))
    ap.add_argument("--model", default=config.DEFAULT_YOLO, help="yolo11n.pt, yolo11s.pt, ...")
    ap.add_argument("--scratch", action="store_true", help="random init (no COCO pretraining)")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16, help="lower to 8 if you run out of GPU memory")
    ap.add_argument("--fraction", type=float, default=1.0, help="use part of the train set")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default=None)
    ap.add_argument("--name", default="rdd")
    ap.add_argument("--plots", action="store_true", help="save training plots (needs internet once)")
    args = ap.parse_args()

    from ultralytics import YOLO

    weights = args.model.replace(".pt", ".yaml") if args.scratch else args.model
    model = YOLO(weights)
    device = args.device or config.best_device()
    model.train(data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                fraction=args.fraction, workers=args.workers, device=device,
                project=str(config.RUNS_DIR), name=args.name, exist_ok=True,
                plots=args.plots, amp=device == "cuda", seed=0, verbose=True)
    best = Path(model.trainer.best)
    if not best.exists():
        best = Path(model.trainer.last)
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy(best, config.YOLO_MODEL)
    print(f"\nbest weights -> {config.YOLO_MODEL}")


if __name__ == "__main__":
    main()
