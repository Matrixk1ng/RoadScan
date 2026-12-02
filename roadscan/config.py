"""Shared paths and constants."""
import os
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parent.parent
# RS_ROOT lets tests point data/model paths at a scratch folder.
ROOT = Path(os.environ.get("RS_ROOT", PKG_ROOT))
DATA_DIR = ROOT / "data"
RDD_DIR = DATA_DIR / "rdd"            # converted YOLO-format dataset
RDD_YAML = RDD_DIR / "data.yaml"
RDD_META = RDD_DIR / "meta.csv"       # image, country, split
MODEL_DIR = ROOT / "models"
CLASSIC_MODEL = MODEL_DIR / "classic_svm.joblib"
YOLO_MODEL = MODEL_DIR / "yolo_best.pt"
RESULTS_DIR = ROOT / "results"
RUNS_DIR = ROOT / "runs"

# RDD2022 damage classes used in the CRDDC challenge (others like D43, D44, D50, Repair are dropped)
CLASSES = ["D00", "D10", "D20", "D40"]
NAMES = {"D00": "longitudinal crack", "D10": "transverse crack",
         "D20": "alligator crack", "D40": "pothole"}
# BGR colors for drawing
COLORS = {"D00": (255, 170, 40), "D10": (60, 200, 255), "D20": (200, 80, 255), "D40": (40, 40, 240)}
# How bad each damage type is for the condition index (pothole worst)
# Windshield dashcams (e.g. a 16:9 2560x1440 clip) show sky on top and the car's hood at the
# bottom, so the road is a thin band. RDD2022 photos are mostly road. In dashcam mode we cut
# this band out (top, bottom, left, right as fractions of the frame) and run YOLO at a larger
# size so cracks are big enough for the model to see.
DASHCAM_ROI = (0.40, 0.64, 0.10, 0.90)
DASHCAM_IMGSZ = 1280
SEVERITY = {"D00": 0.3, "D10": 0.4, "D20": 0.7, "D40": 1.0}

COUNTRIES = ["Japan", "India", "Czech", "Norway", "United_States", "China_MotorBike", "China_Drone"]
DEFAULT_YOLO = "yolo11n.pt"


def best_device():
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"
