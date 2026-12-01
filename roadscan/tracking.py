"""Simple multi-object tracker so one pothole seen in 30 frames is counted once.

Greedy matching on IoU (plus a center-distance fallback, since damage slides
down the frame as the car drives forward), with a constant-velocity guess of
where each box will be next. Tracks need `min_hits` frames to count, which
filters out one-frame false positives.
"""
import numpy as np

from .metrics import box_iou


class Track:
    def __init__(self, tid, det, frame):
        self.id, self.cls = tid, det.cls
        self.box = np.array(det.box, np.float32)
        self.vel = np.zeros(4, np.float32)
        self.hits, self.missed = 1, 0
        self.first, self.last = frame, frame
        self.best_score, self.best_frame, self.best_box = det.score, frame, self.box.copy()
        self.cls_votes = {det.cls: det.score}

    def predicted(self):
        return self.box + self.vel

    def update(self, det, frame):
        b = np.array(det.box, np.float32)
        self.vel = 0.5 * self.vel + 0.5 * (b - self.box)
        self.box, self.last = b, frame
        self.hits += 1
        self.missed = 0
        self.cls_votes[det.cls] = self.cls_votes.get(det.cls, 0) + det.score
        self.cls = max(self.cls_votes, key=self.cls_votes.get)
        if det.score > self.best_score:
            self.best_score, self.best_frame, self.best_box = det.score, frame, b.copy()


class IoUTracker:
    def __init__(self, iou_thr=0.2, max_missed=8, min_hits=3, center_frac=0.6):
        self.iou_thr, self.max_missed, self.min_hits = iou_thr, max_missed, min_hits
        self.center_frac = center_frac
        self.active, self.finished, self.next_id = [], [], 1

    def update(self, dets, frame):
        preds = np.array([t.predicted() for t in self.active], np.float32).reshape(-1, 4)
        db = np.array([d.box for d in dets], np.float32).reshape(-1, 4)
        ious = box_iou(db, preds)
        if len(db) and len(preds):  # center distance fallback, scaled by box size
            dc = (db[:, None, :2] + db[:, None, 2:]) / 2 - (preds[None, :, :2] + preds[None, :, 2:]) / 2
            size = np.maximum(preds[None, :, 2] - preds[None, :, 0], preds[None, :, 3] - preds[None, :, 1])
            near = np.linalg.norm(dc, axis=2) < self.center_frac * size
            ious = np.where((ious < self.iou_thr) & near, self.iou_thr, ious)
        used_t, used_d = set(), set()
        for flat in np.argsort(-ious, axis=None):
            i, j = divmod(int(flat), max(len(preds), 1))
            if not len(preds) or ious[i, j] < self.iou_thr or i in used_d or j in used_t:
                continue
            self.active[j].update(dets[i], frame)
            dets[i].track_id = self.active[j].id
            used_d.add(i)
            used_t.add(j)
        for j, t in enumerate(self.active):
            if j not in used_t:
                t.missed += 1
                t.box = t.predicted()
        for i, d in enumerate(dets):
            if i not in used_d:
                t = Track(self.next_id, d, frame)
                d.track_id = t.id
                self.next_id += 1
                self.active.append(t)
        still = []
        for t in self.active:
            (self.finished if t.missed > self.max_missed else still).append(t)
        self.active = still
        return dets

    def confirmed(self):
        return [t for t in self.finished + self.active if t.hits >= self.min_hits]
