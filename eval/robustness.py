"""Robustness study: mAP50 under blur, motion blur, low light, noise, rain and JPEG.

  python eval/robustness.py --limit 300

Writes results/robustness.md (mAP50 per corruption and severity, and the drop
from clean) plus results/corruption_examples.jpg showing each corruption.
"""
import argparse

import cv2
import numpy as np

import _bootstrap  # noqa: F401
from roadscan import config
from roadscan.corruptions import CORRUPTIONS
from roadscan.data import load_split
from roadscan.metrics import evaluate, md_table
from roadscan.pipeline import available_detectors


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--severities", nargs="+", type=int, default=[1, 2, 3])
    args = ap.parse_args()

    dets = available_detectors()
    if not dets:
        raise SystemExit("No trained models.")
    samples = load_split(args.split, limit=args.limit)
    images = [cv2.imread(str(s.image)) for s in samples]
    config.RESULTS_DIR.mkdir(exist_ok=True)

    def score(det, imgs):
        return evaluate([det.predict(im, conf=0.001) for im in imgs], samples)["mAP50"]

    clean = {n: score(d, images) for n, d in dets.items()}
    rows = [["clean", "-"] + [clean[n] for n in dets] + ["" for _ in dets]]
    for cname, fn in CORRUPTIONS.items():
        for sev in args.severities:
            imgs = [fn(im, sev) for im in images]
            vals = {n: score(d, imgs) for n, d in dets.items()}
            rows.append([cname, sev] + [vals[n] for n in dets]
                        + [f"{100 * (vals[n] - clean[n]) / max(clean[n], 1e-9):+.0f}%" for n in dets])
            print(rows[-1])
    hdr = ["corruption", "severity"] + [f"{n} mAP50" for n in dets] + [f"{n} change" for n in dets]
    text = ["# Robustness", "", f"{len(samples)} images from `{args.split}`.", "", md_table(hdr, rows)]
    (config.RESULTS_DIR / "robustness.md").write_text("\n".join(text))

    # one picture of every corruption at the middle severity
    src = next((im for im, s in zip(images, samples) if len(s.boxes)), images[0])
    tiles = [cv2.resize(src, (320, 320))]
    cv2.putText(tiles[0], "clean", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    for cname, fn in CORRUPTIONS.items():
        t = cv2.resize(fn(src, 2), (320, 320))
        cv2.putText(t, cname, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        tiles.append(t)
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 4)
    grid = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)])
    cv2.imwrite(str(config.RESULTS_DIR / "corruption_examples.jpg"), grid)
    print("\n".join(text))


if __name__ == "__main__":
    main()
