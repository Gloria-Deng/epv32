"""Order existing vehicle boxes without running a second localization pass."""

import numpy as np


NO_BOX = (.5, .5, 1., 1., 0.)
TARGET_COLUMN = {"car": 0, "truck": 2}
REQUESTED_EVIDENCE = (.12, .25)


def base_priority(boxes, scores):
    distance = np.square(boxes[:, :2] - .5).sum(axis=1)
    area = boxes[:, 2:].prod(axis=1)
    return scores * (.05 + np.sqrt(area)) * np.exp(-18 * distance)


def selected_box(boxes, scores, priority):
    if not len(scores):
        return NO_BOX
    winner = int(np.argmax(priority))
    return (*map(float, boxes[winner]), float(scores[winner]))


def target_priority(boxes, scores, class_scores, target, minimum, ratio):
    prior = base_priority(boxes, scores)
    probability = class_scores[:, TARGET_COLUMN[target]]
    accepted = (scores >= .20) & (probability >= minimum) & (probability >= ratio * scores)
    if not np.any(accepted):
        return prior, False
    offset = np.square(boxes[:, :2] - .5).sum(axis=1)
    area = boxes[:, 2:].prod(axis=1)
    return np.where(accepted, probability * (.07 + np.sqrt(area)) * np.exp(-10 * offset), 0.), True
