"""Make a small fake RDD2022-style dataset of synthetic roads (for smoke tests, no download).

  python scripts/make_synthetic.py --out data/synthetic_rdd --per-country 60
  python scripts/prepare_rdd.py --src data/synthetic_rdd --train-countries Japan --test-countries United_States
"""
import argparse

import _bootstrap  # noqa: F401
from roadscan import config
from roadscan.synth import make_rdd_like, make_video


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--out", default=str(config.DATA_DIR / "synthetic_rdd"))
    ap.add_argument("--per-country", type=int, default=60)
    ap.add_argument("--countries", nargs="+", default=["Japan", "United_States"])
    ap.add_argument("--video", default=str(config.DATA_DIR / "synthetic_dashcam.mp4"))
    args = ap.parse_args()
    make_rdd_like(args.out, args.countries, args.per_country)
    make_video(args.video)
    print(f"synthetic dataset -> {args.out}\nsynthetic video -> {args.video}")


if __name__ == "__main__":
    main()
