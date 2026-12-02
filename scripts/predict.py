"""Run RoadScan on an image, a folder of images, or a dashcam video from the command line.

  python scripts/predict.py road.jpg
  python scripts/predict.py photos/ --method classic
  python scripts/predict.py dashcam.mp4 --conf 0.3

Images: annotated copies + a CSV of detections in results/predict/.
Video: annotated.mp4, damages.csv (unique damages), segments.csv (condition per
stretch) and thumbnails in results/predict/<video name>/.
"""
import argparse
import csv
from pathlib import Path

import cv2

import _bootstrap  # noqa: F401
from roadscan import config
from roadscan.data import IMG_EXTS
from roadscan.pipeline import analyze_image, load_detector, process_video

VIDEO_EXTS = (".mp4", ".mov", ".avi", ".mkv", ".m4v")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("source")
    ap.add_argument("--method", default="yolo", help="yolo | classic")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--dashcam", action="store_true",
                    help="video only: detect on the road band (skip sky and hood)")
    ap.add_argument("--out", default=str(config.RESULTS_DIR / "predict"))
    args = ap.parse_args()

    det = load_detector(args.method)
    src, out = Path(args.source), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if src.suffix.lower() in VIDEO_EXTS:
        r = process_video(src, det, out / src.stem, conf=args.conf, dashcam=args.dashcam)
        print(f"{r['unique_damages']} unique damages {r['counts']}")
        print(f"road condition {r['condition']:.0f}/100 ({r['rating']}), "
              f"{r['ms_per_frame']:.0f} ms/frame -> {r['out_dir']}")
        return
    files = sorted(p for p in src.iterdir() if p.suffix.lower() in IMG_EXTS) if src.is_dir() else [src]
    with open(out / "detections.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "type", "confidence", "x1", "y1", "x2", "y2", "condition"])
        for p in files:
            img = cv2.imread(str(p))
            if img is None:
                continue
            dets, idx, vis, ms = analyze_image(img, det, args.conf)
            cv2.imwrite(str(out / f"{p.stem}_{args.method}.jpg"), vis)
            for d in dets:
                w.writerow([p.name, d.name, f"{d.score:.3f}", *[f"{v:.0f}" for v in d.box], f"{idx:.0f}"])
            print(f"{p.name}: {len(dets)} damages, condition {idx:.0f}/100, {ms:.0f} ms")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
