"""Compare the classic baseline and YOLO with the same metric code.

  python eval/evaluate.py                       # test (in-domain) + test_cross (unseen country)
  python eval/evaluate.py --limit 500           # faster

Writes results/evaluation.md, results/predictions_<method>_<split>.csv and
side-by-side example images to results/examples/.
"""
import argparse
import csv
import time

import cv2
import numpy as np

import _bootstrap  # noqa: F401
from roadscan import config
from roadscan.data import load_split
from roadscan.metrics import evaluate, group_by, md_table
from roadscan.pipeline import available_detectors, draw


def run(det, samples, conf):
    preds, times = [], []
    for s in samples:
        img = cv2.imread(str(s.image))
        t0 = time.perf_counter()
        preds.append(det.predict(img, conf=conf))
        times.append(time.perf_counter() - t0)
    return preds, float(np.mean(times[1:] or times)) * 1e3  # skip warm-up frame


def gt_draw(img, s):
    from roadscan.data import Detection

    return draw(img, [Detection(tuple(b), int(c), 1.0) for b, c in zip(s.boxes, s.classes)])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--splits", nargs="+", default=["test", "test_cross"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--conf", type=float, default=0.001, help="low threshold so AP sees the full PR curve")
    ap.add_argument("--examples", type=int, default=8)
    args = ap.parse_args()

    dets = available_detectors()
    if not dets:
        raise SystemExit("No trained models. Run scripts/train_classic.py and/or scripts/train_yolo.py")
    config.RESULTS_DIR.mkdir(exist_ok=True)
    ex_dir = config.RESULTS_DIR / "examples"
    ex_dir.mkdir(exist_ok=True)
    lines = ["# Detection results", "",
             f"Methods: {', '.join(dets)}. AP is COCO-style 101-point. "
             "test = same countries as training, test_cross = a country never seen in training.", ""]
    summary = []
    for split in args.splits:
        try:
            samples = load_split(split, limit=args.limit)
        except FileNotFoundError as e:
            print(e)
            continue
        if not samples:
            continue
        all_preds = {}
        for name, det in dets.items():
            print(f"[{split}] running {name} on {len(samples)} images ...")
            preds, ms = run(det, samples, args.conf)
            all_preds[name] = preds
            r = evaluate(preds, samples)
            summary.append([split, name, r["mAP50"], r["mAP50_95"], ms, 1000 / ms])
            lines += [f"## {split}: {name}", "",
                      md_table(["class", "type", "GT boxes", "AP50", "AP50-95", "P", "R", "F1"],
                               [[c, config.NAMES[c], v["n_gt"], v["AP50"], v["AP50_95"], v["P"],
                                 v["R"], v["F1"]] for c, v in r["per_class"].items()]), ""]
            by_c = group_by(samples, "country")
            if len(by_c) > 1:
                rows = []
                for country, idx in sorted(by_c.items()):
                    rc = evaluate([preds[i] for i in idx], [samples[i] for i in idx])
                    rows.append([country, len(idx), rc["mAP50"], rc["mAP50_95"]])
                lines += ["By country:", "", md_table(["country", "images", "mAP50", "mAP50-95"], rows), ""]
            with open(config.RESULTS_DIR / f"predictions_{name}_{split}.csv", "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["image", "class", "score", "x1", "y1", "x2", "y2"])
                for s, ps in zip(samples, preds):
                    for d in ps:
                        w.writerow([s.image.name, d.code, f"{d.score:.4f}", *[f"{v:.1f}" for v in d.box]])
        # side-by-side examples: ground truth | each method (conf 0.25)
        picks = [i for i, s in enumerate(samples) if len(s.boxes)][: args.examples]
        for i in picks:
            img = cv2.imread(str(samples[i].image))
            panels = [gt_draw(img, samples[i])]
            for name in all_preds:
                panels.append(draw(img, [d for d in all_preds[name][i] if d.score >= 0.25]))
            for p, title in zip(panels, ["ground truth", *all_preds]):
                cv2.putText(p, title, (10, p.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                            (255, 255, 255), 2, cv2.LINE_AA)
            cv2.imwrite(str(ex_dir / f"{split}_{samples[i].image.stem}.jpg"), np.hstack(panels))

    lines[3:3] = ["## Summary", "", md_table(["split", "method", "mAP50", "mAP50-95", "ms/image", "FPS"],
                                             summary), ""]
    (config.RESULTS_DIR / "evaluation.md").write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"\n-> {config.RESULTS_DIR / 'evaluation.md'} and {ex_dir}")


if __name__ == "__main__":
    main()
