"""Train the classic baseline (filters + HOG/Sobel features + linear SVM).

  python scripts/train_classic.py --limit 3000

Uses the train split from scripts/prepare_rdd.py. A few thousand images is
plenty for a linear SVM and takes a few minutes on CPU.
"""
import argparse
import time

import _bootstrap  # noqa: F401
from roadscan import config
from roadscan.classic import save, train
from roadscan.data import load_split


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--limit", type=int, default=3000, help="max training images (0 = all)")
    ap.add_argument("--C", type=float, default=0.05, help="SVM regularization")
    ap.add_argument("--out", default=str(config.CLASSIC_MODEL))
    args = ap.parse_args()

    samples = load_split("train", limit=args.limit)
    samples = [s for s in samples if len(s.boxes)] + [s for s in samples if not len(s.boxes)][:200]
    print(f"{len(samples)} training images")
    t0 = time.time()
    model = train(samples, C=args.C)
    save(model, args.out)
    print(f"saved {args.out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
