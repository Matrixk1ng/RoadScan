"""Synthetic road images with cracks and potholes, written in the RDD2022 folder layout.

Used by the tests and the smoke test so everything runs without downloading
RDD2022. The images are crude on purpose: they check the plumbing, not accuracy.
"""
from pathlib import Path

import cv2
import numpy as np

from . import config
from .data import write_voc


def _asphalt(rng, h, w, horizon):
    base = rng.uniform(85, 125)
    img = rng.normal(base, 18, (h, w)).astype(np.float32)
    img = cv2.GaussianBlur(img, (0, 0), 1.2) + rng.normal(0, 6, (h, w))
    sky = np.linspace(200, 160, horizon)[:, None] + rng.normal(0, 3, (horizon, w))
    img[:horizon] = sky
    bgr = np.stack([img * 1.03, img, img * 0.97], -1)
    if horizon:
        bgr[:horizon, :, 0] += 25  # bluish sky
    return bgr


def _walk(rng, start, direction, length, jitter):
    pts = [np.array(start, np.float32)]
    d = np.array(direction, np.float32)
    for _ in range(int(length / 8)):
        d = d + rng.normal(0, jitter, 2)
        d /= np.linalg.norm(d) + 1e-6
        pts.append(pts[-1] + 8 * d)
    return np.array(pts)


def _draw_crack(img, pts, rng, darkness):
    for a, b in zip(pts[:-1], pts[1:]):
        cv2.line(img, tuple(map(int, a)), tuple(map(int, b)), (darkness,) * 3,
                 int(rng.integers(2, 4)), cv2.LINE_AA)


def _box(pts, pad, w, h):
    x1, y1 = pts.min(0) - pad
    x2, y2 = pts.max(0) + pad
    return [max(0, x1), max(0, y1), min(w - 1, x2), min(h - 1, y2)]


def make_image(rng, h=640, w=640, n_damage=None):
    horizon = int(h * rng.uniform(0.25, 0.4))
    img = _asphalt(rng, h, w, horizon)
    boxes, classes = [], []
    n = rng.integers(1, 4) if n_damage is None else n_damage
    for _ in range(n):
        c = int(rng.integers(0, 4))
        dark = float(rng.uniform(25, 50))
        if c == 0:  # longitudinal: runs along the road (vertical in a dashcam view)
            p = _walk(rng, (rng.uniform(80, w - 80), rng.uniform(horizon + 30, h - 220)), (0, 1),
                      rng.uniform(150, 260), 0.25)
            _draw_crack(img, p, rng, dark)
            boxes.append(_box(p, 4, w, h))
        elif c == 1:  # transverse: across the road
            p = _walk(rng, (rng.uniform(40, w - 300), rng.uniform(horizon + 40, h - 40)), (1, 0),
                      rng.uniform(160, 280), 0.25)
            _draw_crack(img, p, rng, dark)
            boxes.append(_box(p, 4, w, h))
        elif c == 2:  # alligator: a patch of interconnected cracks
            s = rng.uniform(110, 170)
            x0, y0 = rng.uniform(20, w - s - 20), rng.uniform(horizon + 20, h - s - 20)
            for _ in range(14):
                a = (x0 + rng.uniform(0, s), y0 + rng.uniform(0, s))
                ang = rng.uniform(0, np.pi)
                p = _walk(rng, a, (np.cos(ang), np.sin(ang)), rng.uniform(30, 70), 0.5)
                p = np.clip(p, [x0, y0], [x0 + s, y0 + s])
                _draw_crack(img, p, rng, dark)
            boxes.append([x0, y0, x0 + s, y0 + s])
        else:  # pothole: dark irregular blob with a lighter rim
            cx, cy = rng.uniform(80, w - 80), rng.uniform(horizon + 60, h - 60)
            ax, ay = rng.uniform(30, 70), rng.uniform(18, 40)
            ang = np.linspace(0, 2 * np.pi, 24, endpoint=False)
            r = 1 + rng.normal(0, 0.12, 24)
            poly = np.stack([cx + ax * r * np.cos(ang), cy + ay * r * np.sin(ang)], 1).astype(np.int32)
            cv2.fillPoly(img, [poly], (dark + 15,) * 3, cv2.LINE_AA)
            cv2.polylines(img, [poly], True, (150,) * 3, 2, cv2.LINE_AA)
            boxes.append(_box(poly.astype(np.float32), 3, w, h))
        classes.append(c)
    img = np.clip(img, 0, 255).astype(np.uint8)
    return img, np.array(boxes, np.float32).reshape(-1, 4), np.array(classes, np.int64)


def make_rdd_like(root, countries=("Japan", "United_States"), per_country=20, seed=0, empty_frac=0.1):
    """Write root/<country>/train/images/*.jpg and root/<country>/train/annotations/xmls/*.xml."""
    rng = np.random.default_rng(seed)
    root = Path(root)
    for country in countries:
        img_dir = root / country / "train" / "images"
        xml_dir = root / country / "train" / "annotations" / "xmls"
        img_dir.mkdir(parents=True, exist_ok=True)
        xml_dir.mkdir(parents=True, exist_ok=True)
        for i in range(per_country):
            n = 0 if rng.random() < empty_frac else None
            img, b, c = make_image(rng, n_damage=n)
            name = f"{country}_{i:06d}.jpg"
            cv2.imwrite(str(img_dir / name), img)
            write_voc(xml_dir / f"{country}_{i:06d}.xml", name, img.shape[1], img.shape[0], b, c)
    return root


def make_video(path, seconds=3, fps=15, seed=0):
    """Fake dashcam clip: a long synthetic road scrolling toward the camera."""
    rng = np.random.default_rng(seed)
    tiles = [make_image(rng, 640, 640)[0][250:] for _ in range(4)]
    strip = np.vstack(tiles[::-1])
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (640, 480))
    sky = np.full((90, 640, 3), (215, 190, 185), np.uint8)
    n = int(seconds * fps)
    for t in range(n):
        y = int((strip.shape[0] - 390) * (1 - t / max(n - 1, 1)))
        out.write(np.vstack([sky, strip[y:y + 390]]))
    out.release()
    return path
