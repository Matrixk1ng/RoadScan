"""Make every figure for the presentation from the files on disk.

  python scripts/make_figures.py

Reads data/rdd (meta.csv + labels), runs/rdd/results.csv, results/evaluation.md and
results/robustness.md, and writes PNGs to results/figures/. Figures whose source file
is missing are skipped with a message, so it can be re-run after each eval script.
Nothing is trained and no model code is changed.
"""
import csv
import re
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import _bootstrap  # noqa: F401,E402
from roadscan import config  # noqa: E402

OUT = config.RESULTS_DIR / "figures"
SPLITS = ["train", "val", "test", "test_cross"]
SPLIT_LABEL = {"train": "train", "val": "val", "test": "test\n(seen countries)",
               "test_cross": "test_cross\n(United States, unseen)"}
METHOD_COLOR = {"yolo": "#E8A200", "classic": "#7A8597"}
METHOD_LABEL = {"yolo": "YOLO (CNN)", "classic": "Classic (HOG + SVM)"}
INK = "#23272E"
GRID = "#E3E6EA"
CLASS_RGB = {c: "#%02X%02X%02X" % tuple(reversed(bgr)) for c, bgr in config.COLORS.items()}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 15, "axes.titlesize": 17, "axes.titleweight": "bold",
    "axes.labelsize": 15, "xtick.labelsize": 14, "ytick.labelsize": 14, "legend.fontsize": 14,
    "axes.edgecolor": "#9AA1AB", "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "axes.axisbelow": True,
    "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.facecolor": "white",
})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name)
    plt.close(fig)
    print(f"  wrote {OUT / name}")


def label_bars(ax, bars, fmt="{:.3f}", size=12):
    for b in bars:
        h = b.get_height()
        ax.annotate(fmt.format(h), (b.get_x() + b.get_width() / 2, h), xytext=(0, 4),
                    textcoords="offset points", ha="center", va="bottom", fontsize=size)


# ---------------------------------------------------------------- parsing
def md_tables(path):
    """Every markdown table in a file, keyed by the nearest heading or lead-in line above it."""
    tables, key, rows, last_text = {}, None, None, ""
    for line in Path(path).read_text(encoding="utf-8").splitlines() + [""]:
        s = line.strip()
        if s.startswith("|"):
            cells = [c.strip() for c in s.strip("|").split("|")]
            if rows is None:
                rows, key = [cells], last_text
            elif not re.fullmatch(r"-+", cells[0].replace(":", "")):
                rows.append(cells)
            continue
        if rows is not None:
            hdr, body = rows[0], rows[1:]
            tables.setdefault(key, []).append([dict(zip(hdr, r)) for r in body])
            rows = None
        if s.startswith("#"):
            last_text = s.lstrip("#").strip()
        elif s:
            last_text = (last_text.split(" :: ")[0] + " :: " + s) if s.endswith(":") else last_text
    return tables


def num(x):
    try:
        return float(str(x).rstrip("%"))
    except ValueError:
        return np.nan


def label_counts():
    """Boxes per class per split from the YOLO label files."""
    out = {}
    for sp in SPLITS:
        d = config.RDD_DIR / "labels" / sp
        cnt = Counter()
        if d.exists():
            for f in d.glob("*.txt"):
                for ln in f.read_text().splitlines():
                    if ln.strip():
                        cnt[int(ln.split()[0])] += 1
        out[sp] = [cnt[i] for i in range(len(config.CLASSES))]
    return out


def images_per_split():
    n = Counter()
    with open(config.RDD_META, newline="") as f:
        for r in csv.DictReader(f):
            n[r["split"]] += 1
    return n


# ---------------------------------------------------------------- figures
def fig_dataset():
    if not config.RDD_META.exists():
        return print("  skip dataset: no meta.csv")
    imgs, boxes = images_per_split(), label_counts()
    fig, (a, b) = plt.subplots(1, 2, figsize=(15, 5.6), gridspec_kw={"width_ratios": [1, 1.35]})
    x = np.arange(len(SPLITS))
    cols = ["#5B6B7F", "#5B6B7F", "#5B6B7F", "#C0392B"]
    bars = a.bar(x, [imgs[s] for s in SPLITS], color=cols, width=0.65)
    label_bars(a, bars, "{:.0f}", 13)
    a.set_xticks(x, ["train", "val", "test", "test_cross"])
    a.set_title("Images per split")
    a.set_ylabel("images")
    a.text(3, imgs["test_cross"] * 0.5, "US only", ha="center", color="white", fontsize=13, weight="bold")
    w = 0.2
    for i, c in enumerate(config.CLASSES):
        bb = b.bar(x + (i - 1.5) * w, [boxes[s][i] for s in SPLITS], w, color=CLASS_RGB[c],
                   label=f"{c} {config.NAMES[c]}")
    b.set_xticks(x, ["train", "val", "test", "test_cross"])
    b.set_title("Damage boxes per class")
    b.set_ylabel("boxes")
    b.legend(frameon=False, fontsize=12, loc="upper left")
    fig.tight_layout()
    save(fig, "dataset.png")


def fig_damage_types():
    """One real crop per damage class: the largest labelled box in the test split."""
    best = {}
    lab_dir, img_dir = config.RDD_DIR / "labels" / "test", config.RDD_DIR / "images" / "test"
    if not lab_dir.exists():
        return print("  skip damage types: no test labels")
    for f in sorted(lab_dir.glob("*.txt")):
        for ln in f.read_text().splitlines():
            p = ln.split()
            if len(p) < 5:
                continue
            c, bw, bh = int(p[0]), float(p[3]), float(p[4])
            area = bw * bh * (0.5 if max(bw, bh) > 0.8 else 1)  # avoid crops that are the whole frame
            if area > best.get(c, (0,))[0]:
                best[c] = (area, f.stem, [float(v) for v in p[1:5]])
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.6))
    for ax, (i, c) in zip(axes, enumerate(config.CLASSES)):
        ax.axis("off")
        if i not in best:
            continue
        _, stem, (cx, cy, bw, bh) = best[i]
        img_p = next(img_dir.glob(stem + ".*"))
        img = cv2.cvtColor(cv2.imread(str(img_p)), cv2.COLOR_BGR2RGB)
        H, W = img.shape[:2]
        side = max(bw * W, bh * H) * 1.25
        x0 = int(np.clip(cx * W - side / 2, 0, max(0, W - side)))
        y0 = int(np.clip(cy * H - side / 2, 0, max(0, H - side)))
        crop = img[y0:y0 + int(side), x0:x0 + int(side)]
        ax.imshow(crop)
        ax.set_title(f"{c}  {config.NAMES[c]}", color=CLASS_RGB[c] if c != "D10" else "#C99400",
                     fontsize=16)
    fig.tight_layout()
    save(fig, "damage_types.png")


def fig_training():
    runs = sorted(config.RUNS_DIR.glob("*/results.csv"), key=lambda p: p.stat().st_mtime)
    if not runs:
        return print("  skip training: no runs/*/results.csv")
    p = config.RUNS_DIR / "rdd" / "results.csv"
    p = p if p.exists() else runs[-1]
    with open(p, newline="") as f:
        rows = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(f)]
    ep = [int(float(r["epoch"])) for r in rows]
    g = lambda k: [float(r[k]) for r in rows]
    fig, a = plt.subplots(figsize=(9.5, 5.6))
    a.plot(ep, g("metrics/mAP50(B)"), color=METHOD_COLOR["yolo"], lw=3.5, label="val mAP50")
    a.plot(ep, g("metrics/mAP50-95(B)"), color=INK, lw=3.5, label="val mAP50-95")
    a.set_title("YOLO validation accuracy per epoch (Ultralytics val)")
    a.set_xlabel("epoch")
    a.legend(frameon=False, loc="upper left")
    a.grid(True, axis="both")
    fig.tight_layout()
    save(fig, "training.png")


def fig_classic_strip():
    from roadscan.classic import ClassicDetector, maps, preprocess, propose
    from roadscan.data import load_split
    from roadscan.pipeline import draw

    if not config.CLASSIC_MODEL.exists():
        return print("  skip classic strip: no classic model")
    samples = [s for s in load_split("test") if len(s.boxes)]
    det = ClassicDetector()
    from roadscan.metrics import box_iou

    pick, best = None, -1.0
    for s in samples[:250]:  # the image where the classic boxes best overlap the real damage
        img = cv2.imread(str(s.image))
        dets = det.predict(img, conf=0.25)
        if not dets:
            continue
        iou = box_iou(np.array([d.box for d in dets], np.float32), np.asarray(s.boxes, np.float32))
        hits = int((iou.max(1) > 0.3).sum())
        score = hits - 0.25 * (len(dets) - hits)
        if score > best:
            pick, best = (s, img, dets), score
    if pick is None:
        return print("  skip classic strip: no suitable image")
    s, img, dets = pick
    gray, scale = preprocess(img)
    raw = cv2.cvtColor(cv2.resize(img, gray.shape[::-1]), cv2.COLOR_BGR2RGB)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, k)
    crack, pothole, roi = maps(gray)
    boxes, _ = propose(gray)
    prop = cv2.cvtColor(cv2.merge([crack // 2 + pothole // 2] * 3), cv2.COLOR_BGR2RGB)
    prop = np.maximum(prop, (raw * 0.45).astype(np.uint8))
    for x1, y1, x2, y2 in boxes.astype(int):
        cv2.rectangle(prop, (x1, y1), (x2, y2), (255, 200, 0), 2)
    final = cv2.cvtColor(cv2.resize(draw(img, dets), gray.shape[::-1]), cv2.COLOR_BGR2RGB)
    panels = [(raw, "1  original"), (gray, "2  CLAHE + blur"), (bh, "3  black-hat (thin dark)"),
              (prop, f"4  {len(boxes)} proposals"), (final, f"5  SVM keeps {len(dets)}")]
    fig, axes = plt.subplots(1, 5, figsize=(20, 4.3))
    for ax, (im, t) in zip(axes, panels):
        ax.imshow(im, cmap="gray" if im.ndim == 2 else None)
        ax.set_title(t, fontsize=16)
        ax.axis("off")
    fig.tight_layout()
    save(fig, "classic_strip.png")
    (OUT / "classic_strip_source.txt").write_text(f"{s.image.name}\n")


def eval_tables():
    p = config.RESULTS_DIR / "evaluation.md"
    return md_tables(p) if p.exists() else None


IOU_LEVELS = (0.1, 0.3, 0.5)


def localization(split="test", conf=0.25):
    """Share of ground-truth damages overlapped by a detection (score >= conf) at each IoU,
    plus median box side, from results/predictions_<method>_<split>.csv. Written to
    results/figures/localization_<split>.csv so every slide number has a source file."""
    from roadscan.data import load_split
    from roadscan.metrics import box_iou

    samples = {x.image.name: x for x in load_split(split)}
    out = {}
    for m in ("classic", "yolo"):
        f = config.RESULTS_DIR / f"predictions_{m}_{split}.csv"
        if not f.exists():
            continue
        preds = defaultdict(list)
        with open(f, newline="") as fh:
            for r in csv.DictReader(fh):
                if float(r["score"]) >= conf:
                    preds[r["image"]].append([float(r[k]) for k in ("x1", "y1", "x2", "y2")])
        best, side_p, side_g, n_det = [], [], [], 0
        for name, smp in samples.items():
            g = np.asarray(smp.boxes, np.float32).reshape(-1, 4)
            pr = np.asarray(preds.get(name, []), np.float32).reshape(-1, 4)
            n_det += len(pr)
            side_g += list(np.sqrt((g[:, 2] - g[:, 0]) * (g[:, 3] - g[:, 1])))
            side_p += list(np.sqrt((pr[:, 2] - pr[:, 0]) * (pr[:, 3] - pr[:, 1])))
            if len(g):
                best += list(box_iou(g, pr).max(1) if len(pr) else np.zeros(len(g)))
        best = np.array(best)
        out[m] = {**{f"gt_matched_iou{t}": float((best >= t).mean()) for t in IOU_LEVELS},
                  "detections_per_image": n_det / len(samples), "median_pred_side_px": float(np.median(side_p)),
                  "median_gt_side_px": float(np.median(side_g)), "images": len(samples), "gt_boxes": len(best),
                  "score_threshold": conf}
    if out:
        OUT.mkdir(parents=True, exist_ok=True)
        keys = list(next(iter(out.values())))
        with open(OUT / f"localization_{split}.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["method"] + keys)
            for m, v in out.items():
                w.writerow([m] + [f"{v[k]:.4f}" if isinstance(v[k], float) else v[k] for k in keys])
        print(f"  wrote {OUT / f'localization_{split}.csv'}")
    return out


def fig_main_result(t):
    summ = t.get("Summary", [[]])[0]
    if not summ:
        return print("  skip main result: no summary table")
    get = {(r["split"], r["method"]): r for r in summ}
    loc = localization("test")
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 5.9))
    x = np.arange(2)
    w = 0.36
    for j, m in enumerate(("classic", "yolo")):
        vals = [num(get[(sp, m)]["mAP50"]) if (sp, m) in get else np.nan for sp in ("test", "test_cross")]
        bars = a.bar(x + (j - 0.5) * w, vals, w, color=METHOD_COLOR[m], label=METHOD_LABEL[m])
        label_bars(a, bars, size=13)
    a.set_xticks(x, ["test\n(seen countries)", "test_cross\n(US, unseen)"], fontsize=13)
    a.set_title("mAP50 (our metric code)")
    a.set_ylim(0, max(num(r["mAP50"]) for r in summ) * 1.3)
    a.legend(frameon=False, loc="upper right", fontsize=12)
    if loc:
        xi = np.arange(len(IOU_LEVELS))
        for j, m in enumerate(("classic", "yolo")):
            if m in loc:
                vals = [100 * loc[m][f"gt_matched_iou{tt}"] for tt in IOU_LEVELS]
                bars = b.bar(xi + (j - 0.5) * w, vals, w, color=METHOD_COLOR[m])
                label_bars(b, bars, "{:.0f}%", 13)
        b.set_xticks(xi, [f"IoU ≥ {tt}" for tt in IOU_LEVELS], fontsize=13)
        b.set_ylim(0, 100)
        b.set_title("Real damages hit by a box, test")
        b.set_ylabel("% of ground-truth boxes")
    fig.tight_layout()
    save(fig, "main_result.png")


def fig_per_class(t):
    """YOLO AP50 per class, seen countries vs the unseen US (classic is 0.000 everywhere)."""
    if "test: yolo" not in t:
        return print("  skip per-class: no YOLO per-class table")
    fig, ax = plt.subplots(figsize=(7.2, 5.6))  # half-slide
    x = np.arange(len(config.CLASSES))
    w = 0.36
    for j, (split, col, lab) in enumerate((("test", "#5B6B7F", "test (seen countries)"),
                                           ("test_cross", "#C0392B", "test_cross (US, unseen)"))):
        if f"{split}: yolo" not in t:
            continue
        rows = {r["class"]: r for r in t[f"{split}: yolo"][0]}
        vals = [num(rows[c]["AP50"]) for c in config.CLASSES]
        bars = ax.bar(x + (j - 0.5) * w, vals, w, color=col, label=lab)
        label_bars(ax, bars, "{:.3f}", 12)
        for xx, c in zip(x, config.CLASSES):
            ax.annotate(f"n={rows[c]['GT boxes']}", (xx + (j - 0.5) * w, 0), xytext=(0, 4),
                        textcoords="offset points", ha="center", va="bottom", fontsize=10, color="white", rotation=90)
    ax.set_xticks(x, [f"{c}\n{config.NAMES[c].replace(' ', chr(10))}" for c in config.CLASSES])
    ax.set_ylabel("YOLO AP50")
    ax.set_ylim(0, 0.75)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    save(fig, "per_class.png")


def fig_robustness():
    p = config.RESULTS_DIR / "robustness.md"
    if not p.exists():
        return print("  skip robustness: no results/robustness.md")
    rows = next(iter(md_tables(p).values()))[0]
    # classic is 0.000 clean, so its curve (and % change) carries no information: plot YOLO only
    methods = [m for m in ("yolo",) if f"{m} mAP50" in rows[0]]
    clean = {m: num(rows[0][f"{m} mAP50"]) for m in methods}
    by = defaultdict(dict)
    for r in rows[1:]:
        by[r["corruption"]][int(num(r["severity"]))] = {m: num(r[f"{m} mAP50"]) for m in methods}
    names = list(by)
    n = len(names)
    cols = 3
    fig, axes = plt.subplots((n + cols - 1) // cols, cols, figsize=(8, 2.8 * ((n + cols - 1) // cols)),
                             sharey=True, squeeze=False)
    ymax = max([clean[m] for m in methods] + [v[m] for d in by.values() for v in d.values() for m in methods])
    for ax, name in zip(axes.flat, names):
        sev = sorted(by[name])
        for m in methods:
            ax.plot([0] + sev, [clean[m]] + [by[name][s][m] for s in sev], "-o", lw=3, ms=7,
                    color=METHOD_COLOR[m], label=METHOD_LABEL[m])
        ax.set_title(name.replace("_", " "))
        ax.set_xticks([0] + sev, ["clean"] + [str(s) for s in sev])
        ax.set_ylim(0, ymax * 1.15)
        ax.grid(True, axis="both")
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    for ax in axes[:, 0]:
        ax.set_ylabel("mAP50")
    fig.suptitle("YOLO mAP50 vs corruption severity", fontsize=16, weight="bold", y=1.03)
    fig.tight_layout()
    save(fig, "robustness.png")


def main():
    print("figures ->", OUT)
    fig_dataset()
    fig_damage_types()
    fig_training()
    fig_classic_strip()
    t = eval_tables()
    if t is None:
        print("  skip main result + per-class: run eval/evaluate.py first")
    else:
        fig_main_result(t)
        fig_per_class(t)
    fig_robustness()


if __name__ == "__main__":
    main()
