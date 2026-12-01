"""Proposed method: YOLO CNN detector fine-tuned on RDD2022 (Ultralytics)."""
from . import config
from .data import Detection


class YoloDetector:
    name = "yolo"

    def __init__(self, weights=config.YOLO_MODEL, imgsz=640, device=None):
        from ultralytics import YOLO

        self.model = YOLO(str(weights))
        self.imgsz = imgsz
        self.device = device or config.best_device()
        names = self.model.names  # {idx: name}
        # map the model's class order onto config.CLASSES
        self.map = {i: config.CLASSES.index(n) for i, n in names.items() if n in config.CLASSES}
        if not self.map:
            raise ValueError(f"{weights} has classes {names}, expected {config.CLASSES}. "
                             "Train it with scripts/train_yolo.py")

    def predict(self, bgr, conf=0.05):
        r = self.model.predict(bgr, imgsz=self.imgsz, conf=conf, device=self.device,
                               verbose=False)[0]
        out = []
        if r.boxes is None:
            return out
        for xyxy, c, s in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy(),
                              r.boxes.conf.cpu().numpy()):
            if int(c) in self.map:
                out.append(Detection(tuple(float(v) for v in xyxy), self.map[int(c)], float(s)))
        return out
