# RoadScan

Road damage detection and condition reporting from dashcam photos and video (CS4391 project).

Cities still find most cracks and potholes by sending crews to drive around and look.
RoadScan takes ordinary dashcam footage, finds and classifies road damage, counts each
damage once across a video, and produces a repair list plus a condition score for each
stretch of road.

**Teammates testing the demo: follow [TESTING.md](TESTING.md).**

```
road photo / dashcam frame
        │
        ├──► Classic baseline (no deep learning)
        │      grayscale → CLAHE → Gaussian blur
        │      cracks:   morphological black-hat → threshold → dilate → connected components
        │      potholes: adaptive mean threshold → morphological opening → solid blobs
        │      each candidate box → HOG + Sobel orientation histogram + shape stats
        │      → linear SVM (4 damage classes + background) → per-class NMS
        │
        └──► Proposed: YOLO CNN detector (COCO-pretrained, fine-tuned on RDD2022)
        │
        ▼
 detections → condition index (0-100)
        │
 video: IoU tracker (constant velocity) → each damage counted once
        → damages.csv (repair list + thumbnails) and segments.csv (condition per stretch)
```

Classes (RDD2022 challenge set): **D00** longitudinal crack, **D10** transverse crack,
**D20** alligator crack, **D40** pothole.

## Repo map

| Path | What it does |
|---|---|
| `app.py` | Browser demo: Photo tab, Dashcam video tab, How it works tab |
| `roadscan/classic.py` | Classic baseline: filters, proposals, HOG/Sobel features, SVM |
| `roadscan/yolo_det.py` | YOLO wrapper |
| `roadscan/metrics.py` | One mAP evaluator (AP50, AP50-95, P/R/F1) used for both methods |
| `roadscan/tracking.py` | IoU + constant-velocity tracker for video |
| `roadscan/condition.py` | Road condition index |
| `roadscan/corruptions.py` | Blur, motion blur, low light, noise, rain, JPEG |
| `roadscan/pipeline.py` | Shared image and video processing, drawing, H.264 export |
| `roadscan/synth.py` | Synthetic roads for tests (no download needed) |
| `scripts/prepare_rdd.py` | RDD2022 VOC → YOLO, in-domain and cross-country splits |
| `scripts/train_classic.py` | Train the SVM baseline (minutes, CPU) |
| `scripts/train_yolo.py` | Fine-tune YOLO (GPU recommended) |
| `scripts/predict.py` | Command line: image, folder or video → annotated output + CSV |
| `scripts/make_synthetic.py` | Fake RDD-style dataset + dashcam clip |
| `eval/evaluate.py` | Both methods on `test` and `test_cross`, per class and per country |
| `eval/robustness.py` | mAP50 under each corruption and severity |
| `tests/` | Unit tests + end-to-end smoke test |

## Setup

Python 3.10 or newer.

```bash
python -m venv .venv            # macOS: python3 -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

**NVIDIA GPU (Windows/Linux):** the default torch is CPU only. For training, install the CUDA build
(RTX 50-series needs CUDA 12.8):

```bash
pip uninstall -y torch torchvision
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
python -c "import torch; print(torch.cuda.is_available())"   # True
```

Apple Silicon uses the GPU (`mps`) automatically.

Check everything runs (no downloads, about 3 minutes):

```bash
python -m pytest -q tests
python tests/e2e_smoke.py
```

## Get the data (RDD2022)

The country zips are linked from the RDD2022 GitHub page (sekilab/RoadDamageDetector). Download:

- `RDD2022_Japan.zip`, `RDD2022_India.zip`, `RDD2022_Czech.zip` (training countries)
- `RDD2022_United_States.zip` (held-out country)

Extract them all into one folder, for example `C:\datasets\RDD2022`. Then:

```bash
python scripts/prepare_rdd.py --src C:/datasets/RDD2022 --train-countries Japan India Czech --test-countries United_States
```

It prints image and box counts per split. Add `--max-per-country 2000` for a smaller, faster version.

## Train

```bash
python scripts/train_classic.py                 # a few minutes on CPU
python scripts/train_yolo.py --epochs 50        # GPU, see below for time
```

Rough YOLO time on an RTX 5070 with `yolo11n` at 640 px: a few minutes per epoch on the full
three-country set. For a quick run use `--epochs 20 --fraction 0.3`. If you run out of GPU memory use
`--batch 8`. For better accuracy at some speed cost use `--model yolo11s.pt`.

Weights land in `models/yolo_best.pt` and `models/classic_svm.joblib`. Teammates who only want to
run the demo can copy these two files into their own `models/` folder.

## Demo

```bash
python app.py
```

Opens http://127.0.0.1:7860. Use `--share` for a temporary public link (handy for presenting from
another machine). The Photo tab has example images from the held-out country if you ran
`prepare_rdd.py`.

Command line instead:

```bash
python scripts/predict.py path/to/road.jpg
python scripts/predict.py path/to/dashcam.mp4 --conf 0.3
```

## Evaluate (for the report)

| What | Command | Output |
|---|---|---|
| mAP50, mAP50-95, per class P/R/F1, per country, speed | `python eval/evaluate.py` | `results/evaluation.md`, `results/examples/*.jpg` |
| Robustness to blur, motion blur, low light, noise, rain, JPEG | `python eval/robustness.py --limit 300` | `results/robustness.md`, `results/corruption_examples.jpg` |
| Video counting + condition report | `python scripts/predict.py clip.mp4` | `results/predict/<clip>/` |

- `test` uses the same countries as training. `test_cross` is the United States, never seen in
  training, which measures how well each method generalizes to new roads, cameras and lighting.
- Both methods go through the same `roadscan/metrics.py`, so numbers are directly comparable.
- The example images show ground truth, YOLO and classic side by side, good for the report figures.
- Ablation ideas that need no new code: `train_yolo.py --scratch` (no COCO pretraining),
  `--fraction 0.1/0.3/1.0` (data size), `--model yolo11s.pt` (bigger network).

## Condition index

`index = 100 · exp(−1.6 · Σ severity × √(damage box area / road area))`, with severity pothole 1.0,
alligator 0.7, transverse 0.4, longitudinal 0.3. 85+ good, 65+ fair, 40+ poor, below 40 very poor.
This is a simple, explainable proxy, not the official Pavement Condition Index, which requires
physical measurements.

## Limitations

- Boxes, not pixel masks, so crack length and pothole depth are not measured.
- The classic baseline assumes the road is in the lower 70% of the frame.
- The tracker assumes a forward-facing camera and smooth motion.
