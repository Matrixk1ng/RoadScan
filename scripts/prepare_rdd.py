"""Convert RDD2022 (Pascal VOC) into YOLO format with our splits.

  python scripts/prepare_rdd.py --src C:/datasets/RDD2022 \\
      --train-countries Japan India Czech --test-countries United_States

Splits written to data/rdd/:
  train, val, test   -> images from --train-countries (in-domain)
  test_cross         -> images from --test-countries (a country never seen in training)

Only the 4 challenge classes are kept (D00, D10, D20, D40). The official RDD2022
"test" folders have no labels, so we only use each country's "train" folder.
Large images (Norway) are shrunk to --max-size to save disk and training time.
"""
import argparse
import csv
import random
import shutil
from pathlib import Path

import cv2

import _bootstrap  # noqa: F401
from roadscan import config
from roadscan.data import IMG_EXTS, parse_voc, write_yolo


def find_country(src, country):
    hits = [p for p in Path(src).rglob(country) if p.is_dir() and (p / "train").is_dir()]
    if not hits:
        return None
    return sorted(hits, key=lambda p: len(p.parts))[0] / "train"


def collect(train_dir, country):
    images = {p.stem: p for p in train_dir.rglob("*") if p.suffix.lower() in IMG_EXTS}
    pairs = []
    for x in sorted(train_dir.rglob("*.xml")):
        if x.stem in images:
            pairs.append((images[x.stem], x, country))
    return pairs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--src", required=True, help="folder where RDD2022 (or country zips) was extracted")
    ap.add_argument("--train-countries", nargs="+", default=["Japan", "India", "Czech"])
    ap.add_argument("--test-countries", nargs="*", default=["United_States"])
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--test-frac", type=float, default=0.1)
    ap.add_argument("--max-per-country", type=int, default=0, help="subsample for quick runs")
    ap.add_argument("--max-size", type=int, default=1280)
    ap.add_argument("--out", default=str(config.RDD_DIR))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    rng = random.Random(args.seed)
    jobs = []  # (image, xml, country, split)
    for group, countries in (("in", args.train_countries), ("cross", args.test_countries)):
        for c in countries:
            d = find_country(args.src, c)
            if d is None:
                raise SystemExit(f"Could not find {c}/train under {args.src}")
            pairs = collect(d, c)
            rng.shuffle(pairs)
            if args.max_per_country:
                pairs = pairs[: args.max_per_country]
            print(f"{c}: {len(pairs)} labeled images")
            if group == "cross":
                jobs += [(*p, "test_cross") for p in pairs]
                continue
            n = len(pairs)
            nv, nt = int(n * args.val_frac), int(n * args.test_frac)
            for i, p in enumerate(pairs):
                jobs.append((*p, "val" if i < nv else "test" if i < nv + nt else "train"))

    counts = {}
    meta = []
    for k, (img_p, xml_p, country, split) in enumerate(jobs):
        img = cv2.imread(str(img_p))
        if img is None:
            print(f"  skip unreadable {img_p}")
            continue
        _, _, boxes, cls = parse_voc(xml_p)
        h, w = img.shape[:2]
        s = min(1.0, args.max_size / max(h, w))
        if s < 1:
            img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
            boxes = boxes * s
            h, w = img.shape[:2]
        name = img_p.name if img_p.stem.startswith(country) else f"{country}_{img_p.name}"
        name = Path(name).with_suffix(".jpg").name
        for sub in ("images", "labels"):
            (out / sub / split).mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out / "images" / split / name), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        write_yolo(out / "labels" / split / Path(name).with_suffix(".txt"), w, h, boxes, cls)
        meta.append({"image": name, "country": country, "split": split, "n_boxes": len(boxes)})
        c = counts.setdefault(split, [0] * (len(config.CLASSES) + 1))
        c[-1] += 1
        for ci in cls:
            c[ci] += 1
        if (k + 1) % 1000 == 0:
            print(f"  {k + 1}/{len(jobs)} images converted")

    with open(out / "meta.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["image", "country", "split", "n_boxes"])
        wr.writeheader()
        wr.writerows(meta)
    names = "\n".join(f"  {i}: {c}" for i, c in enumerate(config.CLASSES))
    (out / "data.yaml").write_text(
        f"path: {out.resolve().as_posix()}\ntrain: images/train\nval: images/val\n"
        f"test: images/test\nnames:\n{names}\n")
    print("\nsplit        images  " + "  ".join(f"{c:>5}" for c in config.CLASSES))
    for split, c in counts.items():
        print(f"{split:<12} {c[-1]:>6}  " + "  ".join(f"{x:>5}" for x in c[:-1]))
    print(f"\n-> {out / 'data.yaml'}")


if __name__ == "__main__":
    main()
