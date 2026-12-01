"""Detection metrics shared by every method, so classic and YOLO are scored identically.

AP uses COCO-style 101-point interpolated precision. mAP@0.5 and
mAP@0.5:0.95 average over classes that have ground truth.
"""
from collections import defaultdict

import numpy as np

from . import config

IOU_THRESHOLDS = np.round(np.arange(0.5, 0.96, 0.05), 2)


def box_iou(a, b):
    """a (N,4), b (M,4) xyxy -> (N,M) IoU."""
    a, b = np.asarray(a, np.float32).reshape(-1, 4), np.asarray(b, np.float32).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def nms(boxes, scores, iou_thr=0.5):
    order = np.argsort(-np.asarray(scores))
    keep = []
    boxes = np.asarray(boxes, np.float32)
    while len(order):
        i = order[0]
        keep.append(int(i))
        if len(order) == 1:
            break
        ious = box_iou(boxes[i:i + 1], boxes[order[1:]])[0]
        order = order[1:][ious < iou_thr]
    return keep


def _ap101(recall, precision):
    # precision envelope, then sample at 101 recall points
    p = np.concatenate([[0], precision, [0]])
    r = np.concatenate([[0], recall, [1]])
    for i in range(len(p) - 2, -1, -1):
        p[i] = max(p[i], p[i + 1])
    xs = np.linspace(0, 1, 101)
    idx = np.searchsorted(r, xs, side="left")
    return float(np.mean([p[min(i, len(p) - 1)] for i in idx]))


def _match(preds, gts, iou_thr):
    """preds: list per image of (boxes, scores); gts: list per image of boxes.
    Returns (scores, tp flags, n_gt) pooled over images."""
    scores, tps, n_gt = [], [], 0
    for (pb, ps), gb in zip(preds, gts):
        n_gt += len(gb)
        if len(pb) == 0:
            continue
        order = np.argsort(-ps)
        pb, ps = pb[order], ps[order]
        ious = box_iou(pb, gb)
        used = np.zeros(len(gb), bool)
        for k in range(len(pb)):
            scores.append(ps[k])
            if len(gb):
                cand = np.where(~used, ious[k], -1)
                j = int(np.argmax(cand))
                if cand[j] >= iou_thr:
                    used[j] = True
                    tps.append(1)
                    continue
            tps.append(0)
    return np.array(scores), np.array(tps), n_gt


def evaluate(predictions, samples, iou_thresholds=IOU_THRESHOLDS, n_classes=len(config.CLASSES)):
    """predictions: list (per sample) of list[Detection]. samples: list[Sample].

    Returns dict with per-class AP50, AP50-95, precision/recall/F1 at the best-F1
    confidence, and the class-averaged mAP50, mAP50_95.
    """
    per_class = {}
    for c in range(n_classes):
        preds, gts = [], []
        for dets, s in zip(predictions, samples):
            d = [x for x in dets if x.cls == c]
            preds.append((np.array([x.box for x in d], np.float32).reshape(-1, 4),
                          np.array([x.score for x in d], np.float32)))
            gts.append(s.boxes[s.classes == c])
        aps = []
        best = (0.0, 0.0, 0.0, 0.0)
        n_gt = sum(len(g) for g in gts)
        for t in iou_thresholds:
            sc, tp, n_gt = _match(preds, gts, t)
            if n_gt == 0:
                aps.append(np.nan)
                continue
            if len(sc) == 0:
                aps.append(0.0)
                continue
            o = np.argsort(-sc)
            tp = tp[o]
            ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
            rec, prec = ctp / n_gt, ctp / np.maximum(ctp + cfp, 1)
            aps.append(_ap101(rec, prec))
            if abs(t - 0.5) < 1e-6:
                f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
                k = int(np.argmax(f1))
                best = (float(prec[k]), float(rec[k]), float(f1[k]), float(sc[o][k]))
        per_class[config.CLASSES[c]] = {
            "n_gt": n_gt, "AP50": aps[0], "AP50_95": float(np.nanmean(aps)) if n_gt else np.nan,
            "P": best[0], "R": best[1], "F1": best[2], "conf": best[3]}
    valid = [v for v in per_class.values() if v["n_gt"] > 0]
    return {
        "per_class": per_class,
        "mAP50": float(np.mean([v["AP50"] for v in valid])) if valid else float("nan"),
        "mAP50_95": float(np.mean([v["AP50_95"] for v in valid])) if valid else float("nan"),
        "n_images": len(samples),
    }


def group_by(samples, key):
    g = defaultdict(list)
    for i, s in enumerate(samples):
        g[getattr(s, key) or "unknown"].append(i)
    return dict(g)


def md_table(header, rows):
    fmt = lambda x: f"{x:.3f}" if isinstance(x, float) else str(x)
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(fmt(x) for x in r) + " |" for r in rows]
    return "\n".join(out)
