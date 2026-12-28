"""Compare centre and object size priorities using the same locator output."""

import numpy as np


WINDOW = (.12, .12, .88, .88)
MIN_CONFIDENCE = .20
RULES = {
    "selected": (.50, 18),
    "near": (.50, 48),
    "nearest": (.50, 96),
    "neutral": (0., 48),
    "neutral_near": (0., 96),
}


def estimates(locator, photo):
    boxes, scores = locator.vehicle_boxes(photo, WINDOW)
    if not len(scores):
        return dict.fromkeys(RULES, (.5, .5, 1., 1., 0.))
    distance = np.square(boxes[:, :2] - .5).sum(axis=1)
    area = boxes[:, 2:].prod(axis=1)
    views = {}
    for name, (area_power, centrality) in RULES.items():
        size = .05 + np.power(area, area_power) if area_power else 1.
        choice = np.argmax(scores * size * np.exp(-centrality * distance))
        views[name] = (*map(float, boxes[choice]), float(scores[choice]))
    return views
