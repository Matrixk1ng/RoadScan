import numpy as np
import pytest

from roadscan import config
from roadscan.condition import condition_index, rating, stretch_condition
from roadscan.corruptions import CORRUPTIONS
from roadscan.data import Detection, Sample, parse_voc, read_yolo, write_voc, write_yolo
from roadscan.metrics import box_iou, evaluate, nms
from roadscan.tracking import IoUTracker


def S(boxes, classes):
    return Sample(None, np.array(boxes, np.float32).reshape(-1, 4), np.array(classes, np.int64))


def D(box, c, s=0.9):
    return Detection(tuple(box), c, s)


# ---------------------------------------------------------------- metrics
def test_iou():
    assert box_iou([[0, 0, 10, 10]], [[0, 0, 10, 10]])[0, 0] == pytest.approx(1)
    assert box_iou([[0, 0, 10, 10]], [[5, 0, 15, 10]])[0, 0] == pytest.approx(50 / 150)
    assert box_iou([[0, 0, 1, 1]], [[5, 5, 6, 6]])[0, 0] == 0


def test_perfect_and_empty_predictions():
    samples = [S([[10, 10, 50, 50], [60, 60, 90, 90]], [0, 3]), S([[0, 0, 30, 30]], [1])]
    perfect = [[D(b, int(c)) for b, c in zip(s.boxes, s.classes)] for s in samples]
    r = evaluate(perfect, samples)
    assert r["mAP50"] == pytest.approx(1) and r["mAP50_95"] == pytest.approx(1)
    assert np.isnan(r["per_class"]["D20"]["AP50"])  # no GT for D20: excluded from the mean
    r = evaluate([[] for _ in samples], samples)
    assert r["mAP50"] == 0


def test_wrong_class_and_duplicates_count_as_false_positives():
    samples = [S([[10, 10, 50, 50]], [0])]
    r = evaluate([[D([10, 10, 50, 50], 3)]], samples)  # right place, wrong class
    assert r["per_class"]["D00"]["AP50"] == 0
    r = evaluate([[D([10, 10, 50, 50], 0, 0.9), D([11, 11, 50, 50], 0, 0.8)]], samples)
    pc = r["per_class"]["D00"]
    assert pc["AP50"] == pytest.approx(1) and pc["P"] == pytest.approx(1)  # best F1 point ignores the dup


def test_loose_box_passes_050_not_095():
    samples = [S([[0, 0, 100, 100]], [3])]
    r = evaluate([[D([0, 0, 100, 140], 3)]], samples)  # IoU = 0.714
    assert r["per_class"]["D40"]["AP50"] == pytest.approx(1)
    assert r["mAP50_95"] < 0.6


def test_nms():
    keep = nms([[0, 0, 10, 10], [1, 1, 10, 10], [50, 50, 60, 60]], [0.9, 0.8, 0.7])
    assert keep == [0, 2]


# ---------------------------------------------------------------- annotations
def test_voc_and_yolo_roundtrip(tmp_path):
    boxes = np.array([[10, 20, 110, 220], [300, 300, 400, 380]], np.float32)
    cls = np.array([2, 3])
    write_voc(tmp_path / "a.xml", "a.jpg", 640, 480, boxes, cls)
    # unknown classes in real RDD XMLs (D43, Repair) must be dropped
    txt = (tmp_path / "a.xml").read_text().replace(
        "</annotation>", "<object><name>Repair</name><bndbox><xmin>1</xmin><ymin>1</ymin>"
                         "<xmax>5</xmax><ymax>5</ymax></bndbox></object></annotation>")
    (tmp_path / "a.xml").write_text(txt)
    w, h, b, c = parse_voc(tmp_path / "a.xml")
    assert (w, h) == (640, 480) and list(c) == [2, 3] and np.allclose(b, boxes)
    write_yolo(tmp_path / "a.txt", w, h, b, c)
    b2, c2 = read_yolo(tmp_path / "a.txt", w, h)
    assert np.allclose(b2, boxes, atol=0.01) and list(c2) == [2, 3]


# ---------------------------------------------------------------- condition
def test_condition_index():
    clean = condition_index([], 640, 640)
    crack = condition_index([D([100, 300, 110, 500], 0)], 640, 640)
    hole = condition_index([D([100, 300, 200, 400], 3)], 640, 640)
    assert clean == 100 and hole < crack < 100 and rating(clean) == "good"
    many = condition_index([D([x, 400, x + 80, 480], 3) for x in range(0, 600, 100)], 640, 640)
    assert 0 < many < hole and rating(many) in ("poor", "very poor")


# ---------------------------------------------------------------- tracking
def test_tracker_counts_one_pothole_once():
    tr = IoUTracker(min_hits=3)
    for f in range(20):  # pothole slides down the frame as the car drives
        y = 200 + 12 * f
        dets = [D([300, y, 360, y + 40], 3)]
        if f == 7:
            dets = []  # one missed detection
        if f == 3:
            dets.append(D([50, 50, 60, 60], 0))  # one-frame false positive
        tr.update(dets, f)
    tracks = tr.confirmed()
    assert len(tracks) == 1 and config.CLASSES[tracks[0].cls] == "D40"


def test_tracker_separates_two_damages():
    tr = IoUTracker(min_hits=2)
    for f in range(6):
        tr.update([D([100, 200 + 10 * f, 150, 240 + 10 * f], 0),
                   D([400, 200 + 10 * f, 460, 240 + 10 * f], 3)], f)
    assert len(tr.confirmed()) == 2


# ---------------------------------------------------------------- corruptions
@pytest.mark.parametrize("name", list(CORRUPTIONS))
def test_corruptions_keep_shape(name):
    img = np.random.default_rng(0).integers(0, 255, (120, 160, 3), dtype=np.uint8)
    for s in (1, 2, 3):
        out = CORRUPTIONS[name](img, s)
        assert out.shape == img.shape and out.dtype == np.uint8


def test_stretch_condition_counts_each_damage_once():
    road = 1000 * 300
    assert stretch_condition([], road) == 100
    one = stretch_condition([("D20", 200 * 150)], road)
    six = stretch_condition([("D20", 200 * 150)] * 6, road)
    assert 0 < six < one < 100 and rating(six) == "very poor"
