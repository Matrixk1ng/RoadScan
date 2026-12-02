"""RoadScan demo app (opens in your browser).

  python app.py            # http://127.0.0.1:7860
  python app.py --share    # temporary public link, handy for presenting from another laptop

Photo tab: drop in a road photo, pick YOLO / classic / both, see the boxes and
the road condition score. Video tab: drop in a dashcam clip and get an annotated
video, a list of unique damages with thumbnails, and condition per stretch.
"""
import argparse
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

from roadscan import config
from roadscan.condition import rating
from roadscan.pipeline import analyze_image, available_detectors, process_video

DETS = {}


def table(dets):
    return [[d.name, round(d.score, 2), int(d.box[2] - d.box[0]), int(d.box[3] - d.box[1])]
            for d in sorted(dets, key=lambda d: -d.score)]


def run_photo(img_rgb, method, conf):
    if img_rgb is None:
        return None, None, "Upload a road photo first.", []
    bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    names = list(DETS) if method == "both" else [method]
    outs, notes, rows = [], [], []
    for n in names:
        if n not in DETS:
            notes.append(f"**{n}**: no trained model (see README)")
            outs.append(None)
            continue
        dets, idx, vis, ms = analyze_image(bgr, DETS[n], conf)
        outs.append(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
        notes.append(f"**{n}**: {len(dets)} damages, condition **{idx:.0f}/100 ({rating(idx)})**, "
                     f"{ms:.0f} ms")
        if n == names[0]:
            rows = table(dets)
    while len(outs) < 2:
        outs.append(None)
    return outs[0], outs[1], "  \n".join(notes), rows


def run_video(path, method, conf, max_seconds, progress=None, dashcam=True):
    if not path:
        return None, "Upload a dashcam video first.", [], [], None, None
    if method not in DETS:
        return None, f"No trained {method} model.", [], [], None, None
    out = Path(tempfile.mkdtemp(prefix="roadscan_"))
    t0 = time.time()
    cb = (lambda f: progress(f, desc="scanning road")) if progress is not None else None
    r = process_video(path, DETS[method], out, conf=conf, max_seconds=max_seconds, progress=cb,
                      dashcam=dashcam)
    counts = ", ".join(f"{v} {k}" for k, v in r["counts"].items() if v) or "none"
    md = (f"**{r['unique_damages']} unique damages** ({counts})  \n"
          f"Overall condition **{r['condition']:.0f}/100 ({r['rating']})**  \n"
          f"{r['frames_processed']} frames analysed at {r['ms_per_frame']:.0f} ms/frame "
          f"({time.time() - t0:.0f}s total)")
    rows = [[x["damage_id"], x["type"], x["first_seen_s"], x["last_seen_s"], x["confidence"]]
            for x in r["rows"]]
    gallery = [(str(out / x["thumbnail"]), f"#{x['damage_id']} {x['type']} @ {x['first_seen_s']}s")
               for x in r["rows"] if x["thumbnail"]]
    segs = [[s["start_s"], s["end_s"], s["condition"], s["rating"]] for s in r["segments"]]
    vid = out / "annotated.mp4"
    return (str(vid) if vid.exists() else None), md, rows, segs, gallery, str(out / "damages.csv")


def example_images(n=6):
    d = config.RDD_DIR / "images"
    for split in ("test_cross", "test", "val"):
        if (d / split).exists():
            from roadscan.data import load_split

            s = [x for x in load_split(split, limit=200) if len(x.boxes) >= 2]
            if s:
                return [[str(x.image)] for x in s[:n]]
    return []


def build():
    import gradio as gr

    methods = list(DETS) + (["both"] if len(DETS) > 1 else [])
    default = "yolo" if "yolo" in DETS else (methods[0] if methods else "yolo")
    with gr.Blocks(title="RoadScan") as demo:
        gr.Markdown("# RoadScan\nFinds and classifies road damage: longitudinal, transverse and "
                    "alligator cracks, and potholes. Then scores road condition (100 = perfect).")
        if not DETS:
            gr.Markdown("⚠️ No trained models found. Run `scripts/train_classic.py` and "
                        "`scripts/train_yolo.py` first (see TESTING.md).")
        with gr.Tab("Photo"):
            with gr.Row():
                with gr.Column(scale=1):
                    img = gr.Image(type="numpy", label="Road photo")
                    m = gr.Radio(methods or ["yolo"], value=default, label="Method")
                    c = gr.Slider(0.05, 0.9, 0.25, step=0.05, label="Confidence threshold")
                    go = gr.Button("Scan road", variant="primary")
                with gr.Column(scale=2):
                    with gr.Row():
                        out_a = gr.Image(label="Result")
                        out_b = gr.Image(label="Second method (when 'both')")
                    md = gr.Markdown()
                    tbl = gr.Dataframe(headers=["damage", "confidence", "width px", "height px"],
                                       label="Detections")
            ex = example_images()
            if ex:
                gr.Examples(ex, inputs=[img], label="Test images (country never seen in training)")
            go.click(run_photo, [img, m, c], [out_a, out_b, md, tbl])
            img.change(run_photo, [img, m, c], [out_a, out_b, md, tbl])
        with gr.Tab("Dashcam video"):
            with gr.Row():
                with gr.Column(scale=1):
                    vid = gr.Video(label="Dashcam clip")
                    vm = gr.Radio([x for x in methods if x != "both"] or ["yolo"], value=default,
                                  label="Method")
                    vc = gr.Slider(0.05, 0.9, 0.3, step=0.05, label="Confidence threshold")
                    vs = gr.Slider(5, 120, 30, step=5, label="Max seconds to analyse")
                    vd = gr.Checkbox(True, label="Windshield dashcam: scan only the road band (skip sky and hood)")
                    vgo = gr.Button("Scan video", variant="primary")
                with gr.Column(scale=2):
                    vout = gr.Video(label="Annotated video")
                    vmd = gr.Markdown()
                    vtbl = gr.Dataframe(headers=["id", "damage", "first seen (s)", "last seen (s)",
                                                 "confidence"], label="Unique damages (tracked)")
                    vseg = gr.Dataframe(headers=["from (s)", "to (s)", "condition", "rating"],
                                        label="Condition per stretch of road")
                    vgal = gr.Gallery(label="Damage thumbnails", columns=4, height=240)
                    vcsv = gr.File(label="Repair report (CSV)")

            def _video(path, method, conf, secs, dashcam, progress=gr.Progress()):
                return run_video(path, method, conf, secs, progress, dashcam)

            vgo.click(_video, [vid, vm, vc, vs, vd], [vout, vmd, vtbl, vseg, vgal, vcsv])
        with gr.Tab("How it works"):
            gr.Markdown(HOW)
    return demo


HOW = """
**Classic baseline (no deep learning)**
1. Grayscale, CLAHE contrast equalization, Gaussian blur.
2. Morphological black-hat filter highlights thin dark lines (cracks). An adaptive threshold finds regions darker than their surroundings (potholes).
3. Connected components become candidate boxes.
4. Each box is described with HOG + Sobel gradient-orientation histograms + shape statistics, and a linear SVM labels it as one of the 4 damage types or background.

**Proposed: YOLO**
A convolutional neural network detector, pretrained on COCO and fine-tuned on RDD2022 road images. It predicts boxes and classes in one pass.

**Video**
A tracker links detections across frames (IoU + constant velocity) so each pothole is counted once, then builds a repair list and condition per stretch.

**Condition index** = 100 · exp(−1.6 · Σ severity × √(damage area / road area)). Pothole severity 1.0, alligator 0.7, transverse 0.4, longitudinal 0.3.
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()
    DETS.update(available_detectors())
    print(f"[app] methods: {list(DETS) or 'none'}")
    build().launch(share=args.share, server_port=args.port)


if __name__ == "__main__":
    main()
