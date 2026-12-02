"""Road condition index (0-100, higher is better) from detected damage.

Each detection adds severity(class) * sqrt(area fraction of the road region).
sqrt makes one big pothole count less than many scattered ones of the same
total area. The load is squashed with an exponential, so the index never goes
negative and the first damage costs the most points.

This is a simple, explainable proxy, not the official PCI standard used by
road agencies (which needs physical measurements).
"""
import math

from . import config

LAMBDA = 1.6


def damage_load(dets, img_h, img_w, horizon=0.3):
    road = img_w * img_h * (1 - horizon)
    return sum(config.SEVERITY[d.code] * math.sqrt(min(d.area / road, 1.0)) for d in dets)


def condition_index(dets, img_h, img_w, horizon=0.3):
    return 100.0 * math.exp(-LAMBDA * damage_load(dets, img_h, img_w, horizon))


def stretch_condition(damages, road_area):
    """Condition of one stretch of road from the unique damages seen on it.

    damages: (class code, box area in px) per tracked damage, each counted once.
    A video detector misses damage on many single frames, so averaging per-frame
    scores makes a bad road look good; counting every damage the tracker confirmed
    on the stretch does not.
    """
    load = sum(config.SEVERITY[c] * math.sqrt(min(a / road_area, 1.0)) for c, a in damages)
    return 100.0 * math.exp(-LAMBDA * load)


def rating(index):
    if index >= 85:
        return "good"
    if index >= 65:
        return "fair"
    if index >= 40:
        return "poor"
    return "very poor"
