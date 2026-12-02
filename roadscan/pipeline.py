"""Shared inference: load detectors, annotate images, process dashcam video into a report."""
import csv
import shutil
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np

from . import config
from .condition import condition_index, rating, stretch_condition
from .tracking import IoUTracker


def load_detector(name, weights=None):
    if name == "yolo":
        from .yolo_det import YoloDetector

        return YoloDetector(weights or config.YOLO_MODEL)
    if name == "classic":
        from .classic import ClassicDetector

        return ClassicDetector(weights or config.CLASSIC_MODEL)
    raise ValueError(f"unknown method {name}, use yolo or classic")


def available_detectors(verbose=True):
    out = {}
    for name, path in (("yolo", config.YOLO_MODEL), ("classic", config.CLASSIC_MODEL)):
        if Path(path).exists():
            try:
                out[name] = load_detector(name)
            except Exception as e:
                if verbose:
                    print(f"[roadscan] could not load {name}: {e}")
        elif verbose:
            print(f"[roadscan] no {name} model at {path}")
    return out


def draw(bgr, dets, index=None, show_ids=False, index_label="condition"):
    img = bgr.copy()
    t = max(1, round(img.shape[1] / 500))
    for d in dets:
        x1, y1, x2, y2 = map(int, d.box)
        col = config.COLORS[d.code]
        cv2.rectangle(img, (x1, y1), (x2, y2), col, 2 * t)
        label = f"{d.name} {d.score:.2f}" + (f" #{d.track_id}" if show_ids and d.track_id else "")
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5 * t, t)
        cv2.rectangle(img, (x1, max(0, y1 - th - 6)), (x1 + tw + 4, y1), col, -1)
        cv2.putText(img, label, (x1 + 2, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * t,
                    (255, 255, 255), t, cv2.LINE_AA)
    if index is not None:
        txt = f"{index_label} {index:.0f}/100 ({rating(index)})"
        cv2.rectangle(img, (0, 0), (int(330 * t * 0.9), 30 * t), (30, 30, 30), -1)
        cv2.putText(img, txt, (8, 21 * t), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * t, (255, 255, 255), t,
                    cv2.LINE_AA)
    return img


def roi_box(shape, roi=config.DASHCAM_ROI):
    h, w = shape[:2]
    t, b, l, r = roi
    return int(l * w), int(t * h), int(r * w), int(b * h)


def detect_road_band(frame, detector, conf, roi=config.DASHCAM_ROI, imgsz=config.DASHCAM_IMGSZ):
    """Run the detector on the road band only, then shift boxes back to frame coordinates.

    Returns (detections, band_h, band_w) so the condition index is measured against the road.
    """
    from .data import Detection

    x0, y0, x1, y1 = roi_box(frame.shape, roi)
    old = getattr(detector, "imgsz", None)
    if old is not None:
        detector.imgsz = imgsz
    try:
        dets = detector.predict(frame[y0:y1, x0:x1], conf=conf)
    finally:
        if old is not None:
            detector.imgsz = old
    dets = [Detection((d.box[0] + x0, d.box[1] + y0, d.box[2] + x0, d.box[3] + y0), d.cls, d.score)
            for d in dets]
    return dets, y1 - y0, x1 - x0


def analyze_image(bgr, detector, conf=0.25):
    t0 = time.perf_counter()
    dets = detector.predict(bgr, conf=conf)
    ms = (time.perf_counter() - t0) * 1e3
    idx = condition_index(dets, *bgr.shape[:2])
    return dets, idx, draw(bgr, dets, idx), ms


def to_browser_mp4(src, dst):
    """Re-encode to H.264 so browsers (and the Gradio app) can play it."""
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        exe = shutil.which("ffmpeg")
    if not exe:
        shutil.copy(src, dst)
        return False
    r = subprocess.run([exe, "-y", "-loglevel", "error", "-i", str(src), "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dst)])
    if r.returncode != 0:
        shutil.copy(src, dst)
        return False
    return True


def process_video(path, detector, out_dir, conf=0.25, stride=None, segment_s=2.0,
                  max_seconds=0, progress=None, dashcam=False):
    """Detect + track damage through a dashcam video.

    Writes to out_dir: annotated.mp4, damages.csv (one row per unique damage),
    segments.csv (condition per stretch of road), thumbs/<id>.jpg.
    dashcam=True detects on the road band only (config.DASHCAM_ROI), for windshield
    cameras whose frames are mostly sky and hood.
    Returns a summary dict.
    """
    out_dir = Path(out_dir)
    (out_dir / "thumbs").mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    stride = stride or max(1, int(round(fps / 10)))  # ~10 processed frames per second
    tracker = IoUTracker()
    raw = out_dir / "_raw.mp4"
    writer, frames, idx_log, times = None, {}, [], []
    road_area = None
    i = k = 0
    while True:
        ok, frame = cap.read()
        if not ok or (max_seconds and i / fps > max_seconds):
            break
        if i % stride == 0:
            t0 = time.perf_counter()
            if dashcam:
                raw_dets, bh, bw = detect_road_band(frame, detector, conf)
                dets = tracker.update(raw_dets, k)
                ci = condition_index(dets, bh, bw, horizon=0.0)
                road_area = bh * bw
            else:
                dets = tracker.update(detector.predict(frame, conf=conf), k)
                ci = condition_index(dets, *frame.shape[:2])
                road_area = frame.shape[0] * frame.shape[1] * 0.7  # same horizon as condition_index
            times.append(time.perf_counter() - t0)
            idx_log.append((i / fps, ci))
            vis = draw(frame, dets, ci, show_ids=True, index_label="this frame")
            if dashcam:
                x0, y0, x1, y1 = roi_box(frame.shape)
                cv2.rectangle(vis, (x0, y0), (x1, y1), (200, 200, 200), max(1, frame.shape[1] // 800))
            if writer is None:
                writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), fps / stride,
                                         (vis.shape[1], vis.shape[0]))
            writer.write(vis)
            for d in dets:  # keep the frame where each track is most confident
                t = next((t for t in tracker.active if t.id == d.track_id), None)
                if t is not None and t.best_frame == k:
                    frames[t.id] = frame.copy()
            k += 1
            if progress and n_total:
                progress(min(i / n_total, 1.0))
        i += 1
    cap.release()
    if writer is not None:
        writer.release()
        to_browser_mp4(raw, out_dir / "annotated.mp4")
        raw.unlink(missing_ok=True)

    rows = []
    for t in sorted(tracker.confirmed(), key=lambda t: t.first):
        code = config.CLASSES[t.cls]
        thumb = ""
        if t.id in frames:
            x1, y1, x2, y2 = map(int, t.best_box)
            f = frames[t.id]
            pad = 20
            crop = f[max(0, y1 - pad):y2 + pad, max(0, x1 - pad):x2 + pad]
            if crop.size:
                thumb = f"thumbs/{t.id}.jpg"
                cv2.imwrite(str(out_dir / thumb), crop)
        rows.append({"damage_id": t.id, "class": code, "type": config.NAMES[code],
                     "first_seen_s": round(t.first * stride / fps, 2),
                     "last_seen_s": round(t.last * stride / fps, 2), "frames": t.hits,
                     "confidence": round(t.best_score, 3), "thumbnail": thumb})
    with open(out_dir / "damages.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["damage_id", "class", "type", "first_seen_s",
                                          "last_seen_s", "frames", "confidence", "thumbnail"])
        w.writeheader()
        w.writerows(rows)

    # condition per stretch: every confirmed damage seen on the stretch counts once
    segs = []
    if idx_log:
        end = idx_log[-1][0]
        spans = [(t.first * stride / fps, t.last * stride / fps, config.CLASSES[t.cls],
                  float((t.best_box[2] - t.best_box[0]) * (t.best_box[3] - t.best_box[1])))
                 for t in tracker.confirmed()]
        for s in np.arange(0, end + 1e-6, segment_s):
            e = s + segment_s
            if not any(s <= ts < e for ts, _ in idx_log):
                continue
            m = stretch_condition([(c, a) for t0, t1, c, a in spans if t0 < e and t1 >= s], road_area)
            segs.append({"start_s": round(float(s), 1), "end_s": round(float(e), 1),
                         "condition": round(m, 1), "rating": rating(m)})
    with open(out_dir / "segments.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["start_s", "end_s", "condition", "rating"])
        w.writeheader()
        w.writerows(segs)

    counts = {config.NAMES[c]: sum(r["class"] == c for r in rows) for c in config.CLASSES}
    overall = float(np.mean([s["condition"] for s in segs])) if segs else 100.0
    return {"video": str(path), "frames_processed": k, "stride": stride,
            "ms_per_frame": 1e3 * float(np.mean(times)) if times else 0.0,
            "unique_damages": len(rows), "counts": counts, "condition": overall,
            "rating": rating(overall), "rows": rows, "segments": segs, "out_dir": str(out_dir)}
