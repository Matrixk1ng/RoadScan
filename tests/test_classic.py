import cv2
import numpy as np

from roadscan.classic import ClassicDetector, maps, preprocess, propose, train
from roadscan.data import Sample
from roadscan.metrics import box_iou, evaluate
from roadscan.synth import make_image


def _samples(tmp_path, n, seed):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        img, b, c = make_image(rng)
        p = tmp_path / f"{seed}_{i}.jpg"
        cv2.imwrite(str(p), img)
        out.append(Sample(p, b, c))
    return out


def test_filters_find_a_pothole_and_ignore_the_sky():
    rng = np.random.default_rng(1)
    img = None
    while img is None:
        im, b, c = make_image(rng, n_damage=1)
        if c[0] == 3:
            img, box = im, b[0]
    gray, scale = preprocess(img)
    crack, pothole, roi = maps(gray)
    assert roi[: int(0.25 * roi.shape[0])].max() == 0  # top of frame excluded
    props, _ = propose(gray)
    assert box_iou(props, box[None] * scale).max() > 0.4


def test_classic_trains_and_beats_chance(tmp_path):
    train_s, test_s = _samples(tmp_path, 40, 0), _samples(tmp_path, 15, 1)
    det = ClassicDetector(model=train(train_s, verbose=False))
    preds = [det.predict(cv2.imread(str(s.image)), conf=0.001) for s in test_s]
    r = evaluate(preds, test_s)
    assert r["mAP50"] > 0.2, r  # synthetic data, loose bound: checks the pipeline works
    assert r["per_class"]["D40"]["AP50"] > 0.5
    assert all(0 <= d.score <= 1 for p in preds for d in p)
