"""Integer reference for the four-quadrant CIFAR-10 classifier."""

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
from typing import NamedTuple

import numpy as np


CAT, DOG = 3, 5


def int8_parameters(graph):
    first, second = [layer for layer in graph.layers if layer.kind == "conv2d"]
    classifier = graph.layers[-1]
    return {
        "a0_scale": 1 / 127,
        "W1q": np.asarray(first.weights).reshape(16, 9, 16),
        "W2q": np.asarray(second.weights).reshape(16, 9, 16),
        "Wfq": np.asarray(classifier.weights).reshape(10, 16),
        "B1": first.bias, "B2": second.bias, "Bf": classifier.bias,
        "M1": first.multiplier, "M2": second.multiplier, "Mf": classifier.multiplier,
        "shifts": (first.shift, second.shift, classifier.shift),
    }


def load_head(path):
    with np.load(path) as head:
        return head["weights"], head["bias"], head["multiplier"], int(head["shift"])


def quadrant_features(second_layer, include_mean=False, include_centre=False):
    count, height, width, channels = second_layer.shape
    region_h, region_w = height // 2, width // 2
    regions = second_layer.reshape(count, 2, region_h, 2, region_w, channels)
    peaks = regions.max(axis=(2, 4)).reshape(count, 4 * channels)
    if not include_mean:
        return peaks
    area = region_h * region_w
    means = ((regions.sum(axis=(2, 4), dtype=np.int32) + area // 2) // area).reshape(count, 4 * channels)
    if include_centre:
        inner = second_layer[:, region_h - 1:region_h + 1, region_w - 1:region_w + 1]
        centre = (inner.sum(axis=(1, 2), dtype=np.int32) + 2) // 4
        return np.concatenate((peaks, means, centre), axis=1)
    return np.concatenate((peaks, means), axis=1)


def centre_peaks(layer):
    y, x = layer.shape[1]//2, layer.shape[2]//2
    return layer[:, y-1:y+1, x-1:x+1].max(axis=(1, 2))


def quantize_head(weights, bias, second_layer, activation_scale):
    from .train_cifar_int8 import pick_layer_shift

    weight_scale = np.abs(weights).max(axis=1) / 127
    int_weights = np.rint(weights / weight_scale[:, None]).astype(np.int8)
    accumulator_scale = activation_scale * weight_scale
    int_bias = np.rint(bias / accumulator_scale).astype(np.int32)
    pooled = quadrant_features(second_layer, include_mean=weights.shape[1] >= 128,
                               include_centre=weights.shape[1] == 144)
    acc = pooled.astype(np.int64) @ int_weights.astype(np.int64).T + int_bias
    output_scale = np.abs(acc * accumulator_scale).max() / 127
    shift, multiplier, _ = pick_layer_shift(accumulator_scale / output_scale, "quadrant classifier")
    return int_weights, int_bias, multiplier, shift


class PetAmendment(NamedTuple):
    weights: np.ndarray
    bias: np.ndarray
    multiplier: np.ndarray
    shift: int
    sources: int
    distance: int
    lead: int
    separation: int


def load_pet_amendment(path):
    with np.load(path) as head:
        if "pet_sources" in head:
            return PetAmendment(head["pet_weights"], head["pet_bias"], head["pet_multiplier"], *(
                int(head["pet_"+name]) for name in ("shift", "sources", "distance", "lead", "separation")))
    return None


def apply_pet_amendment(pooled, scores, model):
    from .train_cifar_int8 import requant_int8

    first = scores.argmax(1)
    lead = scores.max(1).astype(np.int16)
    pet = scores[:, [CAT, DOG]].max(1)
    selected = np.flatnonzero(((model.sources >> first) & 1) & (lead-pet <= model.distance))
    sums = pooled[selected].astype(np.int64) @ model.weights.T.astype(np.int64) + model.bias
    amended = requant_int8(sums, model.multiplier, model.shift, 0).astype(np.int16)
    strength = amended.max(1)
    apply = (strength > lead[selected] + model.lead) & (
        np.abs(amended[:, 0]-amended[:, 1]) >= model.separation)
    labels = np.where(amended[:, 0] >= amended[:, 1], CAT, DOG)
    scores[selected[apply], labels[apply]] = strength[apply]
    return scores


class PairRefiners(NamedTuple):
    classes: np.ndarray
    weights: np.ndarray
    bias: np.ndarray
    margin: np.ndarray
    lower: np.ndarray
    upper: np.ndarray


def load_pair_refiners(path):
    with np.load(path) as head:
        if "animal_pairs" in head:
            return PairRefiners(head["animal_pairs"], *(head["pair_"+key] for key in (
                "weights", "bias", "margin", "lower", "upper")))
    return None


def refine_pairs(pooled, scores, model):
    order = np.argsort(-scores.astype(np.int16), axis=1, kind="stable")[:, :2]
    first, second = order.T
    lead = np.take_along_axis(scores.astype(np.int16), order, axis=1)
    gap = lead[:, 0]-lead[:, 1]
    for pair, weights, bias, margin, lower, upper in zip(*model, strict=True):
        use = (np.minimum(first, second) == pair[0]) & (np.maximum(first, second) == pair[1])
        eligible = np.flatnonzero(use & (gap > 0) & (gap <= margin))
        vote = pooled[eligible].astype(np.int32) @ weights.astype(np.int32) + bias
        swap = ((first[eligible] == pair[0]) & (vote > upper)) | ((first[eligible] == pair[1]) & (vote < -lower))
        rows = eligible[swap]
        a, b = first[rows], second[rows]
        scores[rows, a], scores[rows, b] = scores[rows, b], scores[rows, a]
    return scores


def scores_from_features(second_layer, head, pet_amendment=None, pair_refiners=None):
    from .train_cifar_int8 import requant_int8

    weights, bias, multiplier, shift = head

    pooled = quadrant_features(second_layer, include_mean=weights.shape[1] >= 128,
                               include_centre=weights.shape[1] == 144)
    accumulators = pooled.astype(np.int64) @ weights.astype(np.int64).T + bias
    scores = requant_int8(accumulators, multiplier, shift, 0)
    if pet_amendment is not None:
        scores = apply_pet_amendment(pooled, scores, pet_amendment)
    return scores if pair_refiners is None else refine_pairs(pooled, scores, pair_refiners)
