"""Classic computer-vision baseline (no deep learning).

1. Preprocess:  grayscale -> CLAHE (local contrast) -> Gaussian blur (denoise)
2. Road ROI:    ignore the top of the frame (sky, cars, buildings)
3. Proposals:
     cracks   = morphological black-hat (thin dark structures) -> threshold
                -> dilate to join crack fragments -> connected components
     potholes = adaptive mean threshold (regions darker than surroundings)
                -> morphological opening -> solid blobs
4. Classify each proposal with hand-designed features:
     HOG (histograms of gradient orientation) + Sobel orientation histogram
     + shape stats (aspect ratio, fill ratio, darkness contrast, edge density)
   fed to a linear SVM with a 5th "background" class to reject false proposals.
5. Per-class non-maximum suppression.
"""
from pathlib import Path

import cv2
import numpy as np

from . import config
from .data import Detection
from .metrics import box_iou, nms

BG = len(config.CLASSES)  # background label for the SVM
WORK_W = 640


class ClassicParams:
    horizon = 0.30          # fraction of the image height treated as non-road
    blackhat_k = 15         # structuring element size, ~ max crack width to catch
    crack_sigma = 2.5       # threshold = mean + sigma * std of black-hat response
    join_k = 9              # dilation that merges crack fragments into one proposal
    pothole_block = 51      # adaptive threshold neighbourhood
    pothole_c = 12          # how much darker than the neighbourhood
    min_area = 250          # proposal box area in work pixels


def preprocess(bgr):
    scale = WORK_W / bgr.shape[1]
    img = cv2.resize(bgr, (WORK_W, int(round(bgr.shape[0] * scale))), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    return gray, scale


def maps(gray, p=ClassicParams):
    """Binary crack map and pothole map, plus the road ROI mask."""
    h, w = gray.shape
    roi = np.zeros_like(gray)
    roi[int(h * p.horizon):] = 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (p.blackhat_k, p.blackhat_k))
    bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, k)
    vals = bh[roi > 0].astype(np.float32)
    thr = vals.mean() + p.crack_sigma * vals.std() if vals.size else 255
    crack = ((bh > thr) & (roi > 0)).astype(np.uint8) * 255
    crack = cv2.morphologyEx(crack, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    dark = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV,
                                 p.pothole_block, p.pothole_c)
    dark = cv2.bitwise_and(dark, roi)
    pothole = cv2.morphologyEx(dark, cv2.MORPH_OPEN,
                               cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    return crack, pothole, roi


def propose(gray, p=ClassicParams):
    crack, pothole, _ = maps(gray, p)
    boxes = []
    joined = cv2.dilate(crack, np.ones((p.join_k, p.join_k), np.uint8))
    for m, solid in ((joined, False), (pothole, True)):
        n, _, stats, _ = cv2.connectedComponentsWithStats(m, 8)
        for i in range(1, n):
            x, y, bw, bh, area = stats[i]
            if bw * bh < p.min_area or min(bw, bh) < 8:
                continue
            if solid and area / (bw * bh) < 0.45:  # potholes are filled blobs
                continue
            boxes.append((x, y, x + bw, y + bh))
    boxes = np.array(boxes, np.float32).reshape(-1, 4)
    if len(boxes) > 1:  # drop near-duplicates, keep the larger
        area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        boxes = boxes[nms(boxes, area, 0.6)]
    return boxes, crack


class _NumpyHOG:
    """Fallback for OpenCV 5.x, which dropped cv2.HOGDescriptor.

    Same layout as HOGDescriptor((64,64),(16,16),(8,8),(8,8),9): 8x8-px cells,
    2x2-cell blocks with 1-cell stride, 9 unsigned bins, L2-Hys block norm
    -> 7*7*4*9 = 1764 features.
    """

    cell, bins = 8, 9

    def compute(self, img):
        img = img.astype(np.float32)
        gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=1)
        gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=1)
        mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)
        ang = ang % 180.0
        # linear vote between the two nearest orientation bins
        pos = ang / (180.0 / self.bins) - 0.5
        lo = np.floor(pos).astype(int)
        frac = pos - lo
        lo_bin, hi_bin = lo % self.bins, (lo + 1) % self.bins
        h, w = img.shape
        ny, nx = h // self.cell, w // self.cell
        cy = np.minimum(np.arange(h) // self.cell, ny - 1)[:, None].repeat(w, 1)
        cx = np.minimum(np.arange(w) // self.cell, nx - 1)[None, :].repeat(h, 0)
        hist = np.zeros((ny, nx, self.bins), np.float32)
        np.add.at(hist, (cy, cx, lo_bin), mag * (1 - frac))
        np.add.at(hist, (cy, cx, hi_bin), mag * frac)
        out = []
        for by in range(ny - 1):
            for bx in range(nx - 1):
                v = hist[by:by + 2, bx:bx + 2].ravel()
                v = v / (np.linalg.norm(v) + 1e-6)
                v = np.minimum(v, 0.2)
                out.append(v / (np.linalg.norm(v) + 1e-6))
        return np.concatenate(out).astype(np.float32)


if hasattr(cv2, "HOGDescriptor"):
    _HOG = cv2.HOGDescriptor((64, 64), (16, 16), (8, 8), (8, 8), 9)
else:
    _HOG = _NumpyHOG()


def features(gray, crack, box):
    h, w = gray.shape
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    crop = gray[y1:y2, x1:x2]
    hog = _HOG.compute(cv2.resize(crop, (64, 64))).ravel()
    gx = cv2.Sobel(crop, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(crop, cv2.CV_32F, 0, 1, ksize=3)
    mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    ori = np.histogram(ang % 180, bins=4, range=(0, 180), weights=mag)[0]
    ori = ori / (ori.sum() + 1e-6)
    pad = 8
    ring = gray[max(0, y1 - pad):min(h, y2 + pad), max(0, x1 - pad):min(w, x2 + pad)]
    bw, bh = x2 - x1, y2 - y1
    extra = np.array([
        np.log(bw / bh), (bw * bh) / (w * h), (crack[y1:y2, x1:x2] > 0).mean(),
        (ring.mean() - crop.mean()) / 50.0, (cv2.Canny(crop, 50, 150) > 0).mean(),
        (y1 + y2) / 2 / h,
    ], np.float32)
    return np.concatenate([hog, ori.astype(np.float32), extra])


class ClassicDetector:
    name = "classic"

    def __init__(self, model_path=config.CLASSIC_MODEL, model=None):
        import joblib

        m = model if model is not None else joblib.load(model_path)
        self.scaler, self.svm = m["scaler"], m["svm"]

    def predict(self, bgr, conf=0.0):
        gray, scale = preprocess(bgr)
        boxes, crack = propose(gray)
        feats, kept = [], []
        for b in boxes:
            f = features(gray, crack, b)
            if f is not None:
                feats.append(f)
                kept.append(b)
        if not feats:
            return []
        d = self.svm.decision_function(self.scaler.transform(np.stack(feats)))
        e = np.exp(2 * (d - d.max(1, keepdims=True)))
        prob = e / e.sum(1, keepdims=True)
        dets = []
        for b, pr in zip(kept, prob):
            c = int(np.argmax(pr[:BG]))
            if np.argmax(pr) == BG or pr[c] < conf:
                continue
            dets.append(Detection(tuple(float(v / scale) for v in b), c, float(pr[c])))
        out = []
        for c in range(BG):  # per-class NMS
            dc = [d for d in dets if d.cls == c]
            if dc:
                out += [dc[i] for i in nms([d.box for d in dc], [d.score for d in dc], 0.5)]
        return out


def build_training_set(samples, max_bg_per_image=6, seed=0, verbose=True):
    """Features for GT boxes (+ jittered copies) and for proposals labelled by IoU."""
    rng = np.random.default_rng(seed)
    X, y = [], []
    for k, s in enumerate(samples):
        bgr = cv2.imread(str(s.image))
        if bgr is None:
            continue
        gray, scale = preprocess(bgr)
        props, crack = propose(gray)
        gt = s.boxes * scale
        for b, c in zip(gt, s.classes):
            for j in range(3):  # the GT box and two jittered copies
                wh = np.r_[b[2] - b[0], b[3] - b[1], b[2] - b[0], b[3] - b[1]]
                bb = b if j == 0 else b + rng.normal(0, 0.06, 4) * wh
                f = features(gray, crack, bb)
                if f is not None:
                    X.append(f)
                    y.append(int(c))
        ious = box_iou(props, gt)
        n_bg = 0
        for i, b in enumerate(props):
            best = ious[i].max() if ious.shape[1] else 0.0
            if best >= 0.4:
                lab = int(s.classes[int(ious[i].argmax())])
            elif best < 0.1 and n_bg < max_bg_per_image:
                lab, n_bg = BG, n_bg + 1
            else:
                continue
            f = features(gray, crack, b)
            if f is not None:
                X.append(f)
                y.append(lab)
        if verbose and (k + 1) % 500 == 0:
            print(f"  features from {k + 1}/{len(samples)} images")
    return np.stack(X), np.array(y)


def train(samples, C=0.05, verbose=True):
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import LinearSVC

    X, y = build_training_set(samples, verbose=verbose)
    if verbose:
        counts = {(config.CLASSES + ["background"])[i]: int((y == i).sum()) for i in range(BG + 1)}
        print(f"training linear SVM on {len(y)} examples {counts}")
    scaler = StandardScaler().fit(X)
    svm = LinearSVC(C=C, class_weight="balanced", max_iter=5000, dual="auto")
    svm.fit(scaler.transform(X), y)
    if len(svm.classes_) != BG + 1:
        raise ValueError(f"training data is missing classes, have {svm.classes_}")
    return {"scaler": scaler, "svm": svm}


def save(model, path=config.CLASSIC_MODEL):
    import joblib

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
