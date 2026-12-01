"""Annotations: Pascal VOC (RDD2022 raw), YOLO txt (converted), and a common in-memory form."""
import csv
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from . import config

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


@dataclass
class Detection:
    box: tuple          # x1, y1, x2, y2 in pixels
    cls: int            # index into config.CLASSES
    score: float = 1.0
    track_id: int | None = None

    @property
    def code(self):
        return config.CLASSES[self.cls]

    @property
    def name(self):
        return config.NAMES[self.code]

    @property
    def area(self):
        x1, y1, x2, y2 = self.box
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)


@dataclass
class Sample:
    image: Path
    boxes: np.ndarray = field(default_factory=lambda: np.zeros((0, 4), np.float32))  # xyxy px
    classes: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    country: str = ""


# ---------------------------------------------------------------- VOC
def parse_voc(xml_path, classes=config.CLASSES):
    """Returns (width, height, boxes xyxy, class indices). Unknown classes are dropped."""
    root = ET.parse(xml_path).getroot()
    size = root.find("size")
    w = int(float(size.findtext("width", "0"))) if size is not None else 0
    h = int(float(size.findtext("height", "0"))) if size is not None else 0
    boxes, cls = [], []
    for obj in root.iter("object"):
        name = (obj.findtext("name") or "").strip()
        if name not in classes:
            continue
        bb = obj.find("bndbox")
        if bb is None:
            continue
        x1, y1, x2, y2 = (float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
        if x2 <= x1 or y2 <= y1:
            continue
        boxes.append((x1, y1, x2, y2))
        cls.append(classes.index(name))
    return w, h, np.array(boxes, np.float32).reshape(-1, 4), np.array(cls, np.int64)


def write_voc(path, image_name, w, h, boxes, classes):
    objs = "".join(
        f"<object><name>{config.CLASSES[c]}</name><bndbox><xmin>{b[0]:.0f}</xmin>"
        f"<ymin>{b[1]:.0f}</ymin><xmax>{b[2]:.0f}</xmax><ymax>{b[3]:.0f}</ymax></bndbox></object>"
        for b, c in zip(boxes, classes))
    Path(path).write_text(f"<annotation><filename>{image_name}</filename><size><width>{w}</width>"
                          f"<height>{h}</height><depth>3</depth></size>{objs}</annotation>")


# ---------------------------------------------------------------- YOLO
def write_yolo(path, w, h, boxes, classes):
    lines = []
    for (x1, y1, x2, y2), c in zip(boxes, classes):
        x1, x2 = np.clip([x1, x2], 0, w)
        y1, y2 = np.clip([y1, y2], 0, h)
        if x2 - x1 < 1 or y2 - y1 < 1:
            continue
        lines.append(f"{c} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} "
                     f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
    Path(path).write_text("\n".join(lines) + ("\n" if lines else ""))


def read_yolo(path, w, h):
    boxes, cls = [], []
    p = Path(path)
    if p.exists():
        for line in p.read_text().split("\n"):
            parts = line.split()
            if len(parts) != 5:
                continue
            c, cx, cy, bw, bh = int(parts[0]), *map(float, parts[1:])
            boxes.append(((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h))
            cls.append(c)
    return np.array(boxes, np.float32).reshape(-1, 4), np.array(cls, np.int64)


def label_path_for(image_path):
    """YOLO convention: .../images/<split>/x.jpg -> .../labels/<split>/x.txt"""
    p = Path(image_path)
    parts = list(p.parts)
    idx = len(parts) - 1 - parts[::-1].index("images")
    parts[idx] = "labels"
    return Path(*parts).with_suffix(".txt")


def load_split(split, root=None, meta_csv=None, limit=0):
    """Samples of a converted split (train, val, test, test_cross)."""
    root = Path(root or config.RDD_DIR)
    meta_csv = Path(meta_csv or root / "meta.csv")
    countries = {}
    if meta_csv.exists():
        with open(meta_csv, newline="") as f:
            countries = {r["image"]: r["country"] for r in csv.DictReader(f)}
    img_dir = root / "images" / split
    if not img_dir.exists():
        raise FileNotFoundError(f"{img_dir} missing. Run scripts/prepare_rdd.py first.")
    out = []
    for p in sorted(img_dir.iterdir()):
        if p.suffix.lower() not in IMG_EXTS:
            continue
        w, h = Image.open(p).size
        b, c = read_yolo(label_path_for(p), w, h)
        out.append(Sample(p, b, c, countries.get(p.name, "")))
        if limit and len(out) >= limit:
            break
    return out
