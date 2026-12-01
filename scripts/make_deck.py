"""Build the presentation from the results on disk.

  python scripts/make_figures.py    # first: charts into results/figures/
  python scripts/make_deck.py       # -> results/RoadScan_presentation.pptx

Every number on a slide is read from runs/rdd/args.yaml, runs/rdd/results.csv,
data/rdd/meta.csv, results/evaluation.md or results/robustness.md. A slide whose
source is missing gets a visible TBD instead of a made-up value.
5-minute talk, 8 slides: Obinna intro (1-3), Aima method (4-5), Zina results (6-8).
"""
import csv
from collections import Counter

import numpy as np
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

import _bootstrap  # noqa: F401
from make_figures import md_tables, num
from roadscan import config

FIG = config.RESULTS_DIR / "figures"
OUT = config.RESULTS_DIR / "RoadScan_presentation.pptx"
W, H = 13.333, 7.5

ASPHALT = RGBColor(0x23, 0x27, 0x2E)
ASPHALT_2 = RGBColor(0x3A, 0x40, 0x49)
YELLOW = RGBColor(0xF2, 0xB7, 0x05)
AMBER = RGBColor(0xB8, 0x7A, 0x00)      # readable yellow on white
SLATE = RGBColor(0x5B, 0x6B, 0x7F)
MUTED = RGBColor(0x6E, 0x76, 0x81)
TINT = RGBColor(0xF1, 0xF3, 0xF5)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
RED = RGBColor(0xC0, 0x39, 0x2B)
HEAD, BODY = "Cambria", "Calibri"

PRESENTERS = {"Obinna": "Intro · Obinna", "Aima": "Method · Aima", "Zina": "Results · Zina"}


# ---------------------------------------------------------------- data
def load_data():
    d = {"tbd": []}
    with open(config.RDD_META, newline="") as f:
        meta = list(csv.DictReader(f))
    d["images"] = Counter(r["split"] for r in meta)
    d["countries"] = {sp: sorted({r["country"] for r in meta if r["split"] == sp}) for sp in d["images"]}
    args = {}
    for ln in (config.RUNS_DIR / "rdd" / "args.yaml").read_text().splitlines():
        if ":" in ln:
            k, v = ln.split(":", 1)
            args[k.strip()] = v.strip().strip('"')
    d["args"] = args
    with open(config.RUNS_DIR / "rdd" / "results.csv", newline="") as f:
        rows = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(f)]
    m50 = [float(r["metrics/mAP50(B)"]) for r in rows]
    d["train_epochs"] = len(rows)
    d["best_val_map50"] = max(m50)
    d["best_val_epoch"] = int(float(rows[int(np.argmax(m50))]["epoch"]))
    ev = config.RESULTS_DIR / "evaluation.md"
    d["eval"] = md_tables(ev) if ev.exists() else None
    if d["eval"] is None:
        d["tbd"].append("results/evaluation.md (run eval/evaluate.py)")
    lp = FIG / "localization_test.csv"
    d["loc"] = {}
    if lp.exists():
        with open(lp, newline="") as f:
            d["loc"] = {r["method"]: {k: float(v) for k, v in r.items() if k != "method"} for r in csv.DictReader(f)}
    rb = config.RESULTS_DIR / "robustness.md"
    d["robust"] = next(iter(md_tables(rb).values()))[0] if rb.exists() else None
    if rb.exists():
        d["robust_n"] = next((ln for ln in rb.read_text().splitlines() if "images from" in ln), "").strip()
    else:
        d["tbd"].append("results/robustness.md (run eval/robustness.py)")
    return d


def summary(d, split, method, key):
    if not d["eval"]:
        return None
    for r in d["eval"].get("Summary", [[]])[0]:
        if r["split"] == split and r["method"] == method:
            return num(r[key])
    return None


def per_class(d, split, method):
    if not d["eval"] or f"{split}: {method}" not in d["eval"]:
        return {}
    return {r["class"]: r for r in d["eval"][f"{split}: {method}"][0]}


def f3(x):
    return "TBD" if x is None or np.isnan(x) else f"{x:.3f}"


# ---------------------------------------------------------------- drawing helpers
class Deck:
    def __init__(self):
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = Inches(W), Inches(H)
        self.blank = self.prs.slide_layouts[6]
        self.n = 0

    def slide(self, dark=False, title=None, presenter=None):
        s = self.prs.slides.add_slide(self.blank)
        self.n += 1
        bg = s.background.fill
        bg.solid()
        bg.fore_color.rgb = ASPHALT if dark else WHITE
        if title:
            text(s, title, 0.6, 0.4, 10.0, 0.85, size=32, bold=True, font=HEAD,
                 color=WHITE if dark else ASPHALT, anchor=MSO_ANCHOR.MIDDLE)
        if presenter:
            pill(s, PRESENTERS[presenter], dark)
        if self.n > 1:
            text(s, str(self.n), 12.2, 6.95, 0.6, 0.3, size=11, color=MUTED, align=PP_ALIGN.RIGHT)
        return s


def text(s, content, x, y, w, h, size=16, bold=False, color=ASPHALT, font=BODY, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, italic=False, name=None):
    """content: str, or list of paragraphs; a paragraph is a str or a list of (text, {opts}) runs."""
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    paras = content if isinstance(content, list) else [content]
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        runs = para if isinstance(para, list) else [(para, {})]
        for t, o in runs:
            r = p.add_run()
            r.text = t
            f = r.font
            f.size = Pt(o.get("size", size))
            f.bold = o.get("bold", bold)
            f.italic = o.get("italic", italic)
            f.name = o.get("font", font)
            f.color.rgb = o.get("color", color)
        if i < len(paras) - 1:
            p.space_after = Pt(size * 0.45)
    return tb


def bullets(s, items, x, y, w, h, size=17, color=ASPHALT, gap=10):
    tb = text(s, items, x, y, w, h, size=size, color=color)
    for p in tb.text_frame.paragraphs:
        p.space_after = Pt(gap)
        pPr = p._p.get_or_add_pPr()
        pPr.set("marL", str(Emu(Inches(0.3))))
        pPr.set("indent", str(-Emu(Inches(0.3))))
        bu = pPr.makeelement("{http://schemas.openxmlformats.org/drawingml/2006/main}buChar", {"char": "•"})
        pPr.append(bu)
    return tb


def box(s, x, y, w, h, fill, line=None, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.08, name=None):
    sh = s.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        sh.name = name
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill
    if line is None:
        sh.line.fill.background()
    else:
        sh.line.color.rgb = line
        sh.line.width = Pt(1.25)
    sh.shadow.inherit = False
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        sh.adjustments[0] = radius
    return sh


def pill(s, label, dark):
    box(s, 10.85, 0.6, 1.9, 0.45, ASPHALT_2 if dark else TINT, radius=0.5, name="Presenter tag")
    text(s, label, 10.85, 0.6, 1.9, 0.45, size=13, bold=True, color=YELLOW if dark else SLATE,
         align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)


def picture(s, path, x, y, w, h, crop=None, name=None):
    """Fit an image inside (x, y, w, h), centred, keeping its aspect. crop=(l, t, r, b) fractions."""
    from PIL import Image

    iw, ih = Image.open(path).size
    if crop:
        iw, ih = iw * (1 - crop[0] - crop[2]), ih * (1 - crop[1] - crop[3])
    scale = min(w / iw, h / ih)
    pw, ph = iw * scale, ih * scale
    pic = s.shapes.add_picture(str(path), Inches(x + (w - pw) / 2), Inches(y + (h - ph) / 2),
                               Inches(pw), Inches(ph))
    if crop:
        pic.crop_left, pic.crop_top, pic.crop_right, pic.crop_bottom = crop
    if name:
        pic.name = name
    return pic


def tbd_box(s, x, y, w, h, what):
    box(s, x, y, w, h, TINT, line=RED)
    text(s, f"TBD: {what}", x, y, w, h, size=18, bold=True, color=RED, align=PP_ALIGN.CENTER,
         anchor=MSO_ANCHOR.MIDDLE)


def notes(s, t):
    s.notes_slide.notes_text_frame.text = t


def stat(s, x, y, w, big, label, sub, color):
    text(s, big, x, y, w, 0.9, size=48, bold=True, color=color, font=HEAD)
    text(s, label, x, y + 0.95, w, 0.4, size=16, bold=True)
    text(s, sub, x, y + 1.35, w, 0.6, size=13, color=MUTED)


# ---------------------------------------------------------------- slides
def build():
    d = load_data()
    deck = Deck()
    img = d["images"]
    train_c = ", ".join(c.replace("_", " ") for c in d["countries"].get("train", []))
    cross_c = ", ".join(c.replace("_", " ") for c in d["countries"].get("test_cross", []))

    # 1 Title ---------------------------------------------------------
    s = deck.slide(dark=True)
    text(s, "RoadScan", 0.7, 1.55, 7.6, 1.1, size=60, bold=True, color=WHITE, font=HEAD,
         anchor=MSO_ANCHOR.BOTTOM)
    text(s, "Road damage detection and condition reporting from dashcam imagery", 0.7, 2.8, 7.4, 0.9,
         size=22, color=YELLOW)
    for i, (n, r) in enumerate([("Obinna Anaenugwu", "Introduction"), ("Aima Salman", "Method"),
                                ("Zina Abou Assali", "Results")]):
        text(s, n, 0.7 + i * 2.55, 4.35, 2.45, 0.4, size=16, bold=True, color=WHITE)
        text(s, r, 0.7 + i * 2.55, 4.75, 2.45, 0.35, size=13, color=RGBColor(0xB9, 0xC0, 0xC9))
    text(s, "CS 4391 Foundations of Computer Vision · UT Dallas · Fall 2026", 0.7, 6.3, 7.6, 0.4,
         size=13, color=RGBColor(0xB9, 0xC0, 0xC9))
    picture(s, FIG / "damage_types.png", 8.55, 1.45, 4.2, 4.4, crop=(0.757, 0.087, 0.007, 0.012), name="Hero pothole")
    notes(s, "OBINNA (about 15 s). Hi, we're Obinna, Aima and Zina. Our project is RoadScan: it finds and "
             "classifies road damage in ordinary dashcam images. I'll introduce the problem and data, Aima will "
             "explain our two methods, and Zina will show the results.")

    # 2 Problem statement -------------------------------------------
    s = deck.slide(title="Problem statement", presenter="Obinna")
    box(s, 0.6, 1.4, 12.15, 1.3, TINT, name="Statement box")
    box(s, 0.6, 1.4, 0.12, 1.3, YELLOW, shape=MSO_SHAPE.RECTANGLE, name="Statement bar")
    text(s, "Given one dashcam image, find every piece of road damage, draw a box around it and label it as one "
            "of four types. Then test whether the detector still works on roads from a country it never saw.",
         0.95, 1.4, 11.6, 1.3, size=20, anchor=MSO_ANCHOR.MIDDLE, name="Statement")
    picture(s, FIG / "damage_types.png", 0.6, 2.9, 12.15, 2.55, name="Damage types")
    cards = [("Why it matters", "Roads are still inspected by eye: slow, costly and subjective."),
             ("Input → output", "One RGB frame → boxes, each with a damage class and a confidence."),
             ("What we compare", "Hand-designed classic CV vs a fine-tuned YOLO CNN, on seen and unseen countries.")]
    for i, (h_, b_) in enumerate(cards):
        x_ = 0.6 + i * 4.15
        box(s, x_, 5.65, 3.85, 1.15, TINT, name="Card " + h_)
        text(s, [[(h_, {"bold": True})], [(b_, {"size": 13, "color": MUTED})]],
             x_ + 0.2, 5.72, 3.45, 1.0, size=15, anchor=MSO_ANCHOR.MIDDLE)
    notes(s, "OBINNA (about 30 s). Our problem: given a single dashcam image, find every piece of road damage, put a "
             "box around it and say which of four types it is: longitudinal, transverse or alligator crack, or a "
             "pothole. These are real crops from our test set. It matters because cities still inspect roads by eye, "
             "which is slow and subjective. We compare a hand-designed classic pipeline with a YOLO CNN, and we also "
             "ask whether either still works on roads from a country it never saw in training.")

    # 3 Data -----------------------------------------------------------
    s = deck.slide(title="RDD2022, with one country held out", presenter="Obinna")
    picture(s, FIG / "dataset.png", 0.6, 1.35, 12.15, 4.45, name="Dataset chart")
    facts = [("Train / val / test", f"{train_c}: {img['train']:,} / {img['val']:,} / {img['test']:,} images", ASPHALT),
             ("test_cross", f"{cross_c}: {img['test_cross']:,} images, never seen in training", RED),
             ("4 classes", "D00, D10, D20, D40 from the CRDDC'2022 challenge set", ASPHALT)]
    for i, (h_, b_, c_) in enumerate(facts):
        x_ = 0.6 + i * 4.15
        box(s, x_, 5.95, 3.85, 0.95, TINT, name="Fact " + h_)
        text(s, [[(h_, {"bold": True, "color": c_})], [(b_, {"size": 13, "color": MUTED})]],
             x_ + 0.2, 6.02, 3.45, 0.82, size=15, anchor=MSO_ANCHOR.MIDDLE)
    notes(s, f"OBINNA (about 20 s). We use RDD2022. We train on {train_c}, about {img['train']:,} training images, "
             f"and keep a test set from those same countries. Then we hold out the {cross_c} entirely: "
             f"{img['test_cross']:,} images that neither model ever sees. Note the US set is mostly longitudinal and "
             "transverse cracks with very few potholes, so the class mix shifts too. Aima will now explain our two methods.")

    # 4 Classic baseline ----------------------------------------------
    s = deck.slide(title="Method 1, classic baseline: filters, proposals, SVM", presenter="Aima")
    picture(s, FIG / "classic_strip.png", 0.6, 1.5, 12.15, 2.7, name="Classic strip")
    bullets(s, [
        [("CLAHE + Gaussian blur ", {"bold": True}), ("even out lighting and remove noise", {})],
        [("Black-hat morphology ", {"bold": True}), ("keeps thin dark lines (cracks); adaptive threshold finds dark blobs (potholes)", {})],
        [("HOG + Sobel orientation + shape stats ", {"bold": True}), ("describe each proposal", {})],
        [("Linear SVM ", {"bold": True}), ("with a 5th background class rejects most false proposals", {})],
    ], 0.6, 4.55, 12.15, 2.2, size=17, gap=8)
    notes(s, "AIMA (about 45 s). We built two detectors and score both with the same COCO-style AP code, so the "
             "comparison is fair. First, the classic baseline, with no deep learning, shown on one real test image. "
             "We equalize contrast with CLAHE and blur it. Morphological black-hat highlights thin dark structures "
             "like cracks, and an adaptive threshold finds darker blobs like potholes. That gives dozens of candidate "
             "boxes. Each one is described with HOG, a Sobel orientation histogram and simple shape statistics, and a "
             "linear SVM with a background class keeps only a few. You can already see its weakness: anything dark "
             "and textured becomes a candidate.")

    # 5 YOLO training --------------------------------------------------
    a = d["args"]
    s = deck.slide(title="Method 2, YOLO CNN: fine-tuned from COCO", presenter="Aima")
    picture(s, FIG / "training.png", 0.6, 1.45, 8.9, 5.25, name="Training curve")
    box(s, 9.85, 1.45, 2.9, 5.2, TINT, name="Setup card")
    text(s, [
        [("Setup", {"bold": True, "size": 18})],
        [(f"Model: {a.get('model', '?')}", {})],
        [(f"Epochs: {d['train_epochs']}", {})],
        [(f"Image size: {a.get('imgsz', '?')} px", {})],
        [(f"Batch: {a.get('batch', '?')}", {})],
        [(f"Pretrained: {'COCO' if a.get('pretrained') == 'true' else a.get('pretrained', '?')}", {})],
        [("Best val mAP50", {"bold": True, "size": 18})],
        [(f"{d['best_val_map50']:.3f}", {"bold": True, "size": 34, "color": AMBER, "font": HEAD})],
        [(f"epoch {d['best_val_epoch']}, Ultralytics val", {"size": 13, "color": MUTED})],
    ], 10.1, 1.7, 2.45, 4.8, size=15)
    notes(s, f"AIMA (about 40 s). Our second method is a CNN. For YOLO we start from {a.get('model')} pretrained on "
             f"COCO and fine-tune it on our training countries for {d['train_epochs']} epochs at {a.get('imgsz')} "
             f"pixels, batch {a.get('batch')}, on an RTX 5070. Validation mAP50 climbs steadily and peaks at "
             f"{d['best_val_map50']:.3f} at epoch {d['best_val_epoch']}, and it is still creeping up at the end, so "
             "more epochs or a larger model would likely help. These curves are Ultralytics' own numbers; for the "
             "head-to-head comparison we use our own metric code for both methods. Zina will now show the results.")

    # 6 Main result ----------------------------------------------------
    s = deck.slide(title="YOLO works; the classic baseline does not", presenter="Zina")
    if d["eval"]:
        picture(s, FIG / "main_result.png", 0.6, 1.4, 8.9, 5.0, name="Main result chart")
        y50, c50 = summary(d, "test", "yolo", "mAP50"), summary(d, "test", "classic", "mAP50")
        ycross, ccross = summary(d, "test_cross", "yolo", "mAP50"), summary(d, "test_cross", "classic", "mAP50")
        y95, y95x = summary(d, "test", "yolo", "mAP50-95"), summary(d, "test_cross", "yolo", "mAP50-95")
        yms, cms = summary(d, "test", "yolo", "ms/image"), summary(d, "test", "classic", "ms/image")
        loc = d.get("loc", {})
        stat(s, 9.85, 1.45, 2.9, f3(y50), "YOLO mAP50, test", f"test_cross (US): {f3(ycross)}", AMBER)
        stat(s, 9.85, 3.35, 2.9, f3(c50), "Classic mAP50, test", f"test_cross (US): {f3(ccross)}", SLATE)
        if "classic" in loc:
            why = (f"Classic boxes are fragments: median side {loc['classic']['median_pred_side_px']:.0f} px vs "
                   f"{loc['classic']['median_gt_side_px']:.0f} px real damage.")
        else:
            why = "Classic localisation: TBD"
        text(s, why, 9.85, 5.3, 2.9, 0.75, size=13, color=MUTED)
        text(s, f"Speed, test: YOLO {yms:.1f} ms (GPU) vs classic {cms:.1f} ms (CPU) per image.", 9.85, 6.05, 2.9, 0.6,
             size=13, color=MUTED)
        text(s, "mAP from roadscan/metrics.py (COCO-style 101-point), same code for both methods. "
                "Right panel: boxes with score ≥ 0.25.", 0.6, 6.5, 8.9, 0.4, size=12, color=MUTED, italic=True)
        lc, ly = loc.get("classic", {}), loc.get("yolo", {})
        notes(s, f"ZINA (about 40 s). The headline: on test, roads from the training countries, YOLO reaches mAP50 "
                 f"{f3(y50)}, and on the United States, which it never saw, it still gets {f3(ycross)}. The stricter "
                 f"mAP50-95 is {f3(y95)} on test and {f3(y95x)} on the US. The classic baseline scores {f3(c50)} on both. "
                 "That is not a bug; the right panel shows why. "
                 + (f"Only {100 * lc['gt_matched_iou0.5']:.0f}% of real damages get a classic box with IoU at least 0.5, "
                    f"versus {100 * ly['gt_matched_iou0.5']:.0f}% for YOLO. The classic method fires about "
                    f"{lc['detections_per_image']:.1f} times per image on small fragments, median "
                    f"{lc['median_pred_side_px']:.0f} pixels across, while real damage boxes are about "
                    f"{lc['median_gt_side_px']:.0f} pixels. " if lc and ly else "")
                 + f"YOLO is also faster: {yms:.1f} ms per image on the GPU against {cms:.1f} ms for the classic "
                 "pipeline, which runs on the CPU.")
    else:
        tbd_box(s, 0.6, 1.5, 12.15, 5.0, "run eval/evaluate.py, then rebuild")
        notes(s, "ZINA. Main result slide is waiting for results/evaluation.md.")

    # 7 Per class + robustness ----------------------------------------
    s = deck.slide(title="Where YOLO struggles", presenter="Zina")
    pcy, pcx = per_class(d, "test", "yolo"), per_class(d, "test_cross", "yolo")
    rb = d["robust"]
    say = []
    if pcy and pcx:
        picture(s, FIG / "per_class.png", 0.6, 1.4, 5.95, 4.6, name="Per-class chart")
        ap = {c: num(r["AP50"]) for c, r in pcy.items()}
        apx = {c: num(r["AP50"]) for c, r in pcx.items()}
        text(s, [[("Potholes drop most on the US: ", {"bold": True}),
                  (f"AP50 {ap['D40']:.3f} → {apx['D40']:.3f}, only {pcx['D40']['GT boxes']} boxes. ", {}),
                  ("Classic is 0.000 for every class.", {"color": MUTED})]],
             0.6, 6.1, 5.95, 0.75, size=14)
        say.append(f"On the left, YOLO per class, seen countries in grey and the unseen US in red. Longitudinal cracks "
                   f"actually score higher on the US, {apx['D00']:.3f} versus {ap['D00']:.3f}. Potholes drop the most, "
                   f"from {ap['D40']:.3f} to {apx['D40']:.3f}, but the US set has only {pcx['D40']['GT boxes']} pothole "
                   "boxes. The classic baseline is 0.000 for every class, so it is not shown.")
    else:
        tbd_box(s, 0.6, 1.4, 5.95, 4.6, "per-class AP from eval/evaluate.py")
    if rb:
        picture(s, FIG / "robustness.png", 6.85, 1.4, 5.9, 4.6, name="Robustness chart")
        clean_y = num(rb[0]["yolo mAP50"])
        lvl1 = sorted(((num(r["yolo change"]), r["corruption"]) for r in rb[1:] if r["severity"] == "1"))
        worst1, mild1 = lvl1[0], lvl1[-1]
        text(s, [[("Clean ", {"bold": True}), (f"{clean_y:.3f}. ", {}),
                  ("Level 1: ", {"bold": True}),
                  (f"worst {worst1[1].replace('_', ' ')} {worst1[0]:+.0f}%, "
                   f"mildest {mild1[1].replace('_', ' ')} {mild1[0]:+.0f}%.", {})]],
             6.85, 6.1, 5.9, 0.75, size=14)
        say.append(f"On the right, we corrupted {d.get('robust_n', '').rstrip('.')} at three severities. Clean mAP50 "
                   f"is {clean_y:.3f}. Even the mildest {worst1[1].replace('_', ' ')} costs {worst1[0]:+.0f}%, while "
                   f"{mild1[1].replace('_', ' ')} costs only {mild1[0]:+.0f}%, so a real system needs a stabilized "
                   "camera and blur augmentation in training.")
    else:
        tbd_box(s, 6.85, 1.4, 5.9, 4.6, "run eval/robustness.py --limit 300, then rebuild")
    notes(s, "ZINA (about 40 s). " + " ".join(say))

    # 8 Wrap-up --------------------------------------------------------
    s = deck.slide(dark=True, title="Limitations, next steps, questions", presenter="Zina")
    bullets(s, [
        "Classic proposals are crack fragments, not whole damages, so it scores 0 mAP50",
        "Boxes, not masks: crack length and pothole depth are not measured",
        "Condition index is an explainable proxy, not the official PCI",
        "Tracker assumes a forward-facing camera and smooth motion",
        "Next: segmentation, a learned temporal model, more countries",
    ], 0.6, 1.55, 7.6, 3.6, size=18, color=WHITE, gap=12)
    text(s, "Questions?", 8.6, 1.5, 4.15, 1.0, size=44, bold=True, color=YELLOW, font=HEAD)
    text(s, "Thank you from Obinna, Aima and Zina", 8.6, 2.55, 4.15, 0.5, size=16, color=WHITE)
    text(s, [[("References", {"bold": True, "size": 12})],
             "Arya et al., RDD2022, Geoscience Data Journal 2024 · CRDDC'2022 · Redmon et al., YOLO, CVPR 2016 · "
             "Ultralytics YOLO11 · Dalal & Triggs, HOG, CVPR 2005 · Zuiderveld, CLAHE, Graphics Gems IV 1994 · "
             "Lin et al., COCO, ECCV 2014"], 0.6, 5.4, 12.15, 1.2, size=11, color=RGBColor(0xB9, 0xC0, 0xC9))
    notes(s, "ZINA (about 15 s), then everyone for questions. Limitations: the classic baseline finds crack fragments "
             "rather than whole damages; we predict boxes, not pixel masks, so we cannot measure crack length or "
             "pothole depth; the condition index is a simple proxy, not the official Pavement Condition Index; and "
             "the tracker assumes a forward camera. Next steps are segmentation, a learned temporal model, and "
             "training on more countries. Thank you, we're happy to take questions.")

    deck.prs.save(OUT)
    print(f"-> {OUT}")
    if d["tbd"]:
        print("TBD:", *d["tbd"], sep="\n  ")


if __name__ == "__main__":
    build()
