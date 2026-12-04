"""Integer reference for the four-quadrant CIFAR-10 classifier."""

import numpy as np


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


def quadrant_features(second_layer, include_mean=False):
    regions = second_layer.reshape(-1, 2, 2, 2, 2, 16)
    peaks = regions.max(axis=(2, 4)).reshape(-1, 64)
    if not include_mean:
        return peaks
    means = ((regions.sum(axis=(2, 4), dtype=np.int32) + 2) // 4).reshape(-1, 64)
    return np.concatenate((peaks, means), axis=1)


def quantize_head(weights, bias, second_layer, activation_scale):
    from .train_cifar_int8 import pick_layer_shift

    weight_scale = np.abs(weights).max(axis=1) / 127
    int_weights = np.rint(weights / weight_scale[:, None]).astype(np.int8)
    accumulator_scale = activation_scale * weight_scale
    int_bias = np.rint(bias / accumulator_scale).astype(np.int32)
    pooled = quadrant_features(second_layer, include_mean=weights.shape[1] == 128)
    acc = pooled.astype(np.int64) @ int_weights.astype(np.int64).T + int_bias
    output_scale = np.abs(acc * accumulator_scale).max() / 127
    shift, multiplier, _ = pick_layer_shift(accumulator_scale / output_scale, "quadrant classifier")
    return int_weights, int_bias, multiplier, shift


def scores_from_features(second_layer, head):
    from .train_cifar_int8 import requant_int8

    weights, bias, multiplier, shift = head
    # Within each quadrant keep the convolution's channel order.
    pooled = quadrant_features(second_layer, include_mean=weights.shape[1] == 128)
    accumulators = pooled.astype(np.int64) @ weights.astype(np.int64).T + bias
    return requant_int8(accumulators, multiplier, shift, 0)
