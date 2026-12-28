"""Fit one INT8 classification row using frozen four-quadrant features."""

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
from functools import partial
from pathlib import Path
from shutil import copyfile

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits

from diagnose_cifar_transfer import raw_images, table
from train_cifar_int8 import forward_int8, requant_int8
from train_cifar_multiview import read_bundle
from train_cifar_quadrants import ROOT, split_indices
from train_cifar_transfer import pixels, stl_split
from tools.cifar_quadrants import centre_peaks, quadrant_features


CAT = 3
PROTECTED = (1, 5, 9)
SOURCES = ("cifar", "cifar102", "stl", "coco")
TEMPERATURE = 6.


def load_parts(args):
    cifar, cy = raw_images(args.cifar)
    validation, training = split_indices(len(cy))
    stl, sy = raw_images(args.stl)
    stl_train, stl_dev = stl_split(sy)
    return ((cifar[training], cy[training]), raw_images(args.shift_train),
            (stl[stl_train], sy[stl_train]), raw_images(args.coco_train)), (
                (cifar[validation], cy[validation]), raw_images(args.shift_dev),
                (stl[stl_dev], sy[stl_dev]), raw_images(args.coco_dev))


def extract(model, parts, include_centre_peaks=False):
    params, head = model
    output = []
    for images, labels in parts:
        reduced = pixels(images, 12)
        features = []
        for batch in reduced.split(256):
            _, layers = forward_int8(batch.numpy(), params, want_layers=True)
            layer = layers["l2"]
            pooled = quadrant_features(layer, include_mean=True)
            if include_centre_peaks:
                pooled = np.c_[pooled, centre_peaks(layer)]
            features.append(pooled)
        inputs = np.concatenate(features)
        weight, bias, multiplier, shift = head
        scores = requant_int8(inputs[:, :weight.shape[1]].astype(np.int64) @ weight.astype(np.int64).T + bias,
                              multiplier, shift, 0)
        output.append((inputs, scores, labels))
    return output


def decoded_row(head):
    weights, bias, multiplier, shift = head
    factor = float(multiplier[CAT]) / 2.**(31+shift)
    return np.r_[weights[CAT].astype(np.float64)*factor*127, bias[CAT]*factor]


def quantize_row(theta, head):
    weights, bias, multiplier, shift = head
    support = (2**31-1)/2.**(31+shift)
    raw = theta[:-1]/127
    unit = min(support, max(float(np.abs(raw).max()/127), 2.**-(31+shift)))
    row = np.clip(np.rint(raw/unit), -127, 127).astype(np.int8)
    corrected = [weights.copy(), bias.copy(), multiplier.copy(), shift]
    corrected[0][CAT] = row
    corrected[1][CAT] = int(round(theta[-1]/unit))
    corrected[2][CAT] = int(round(unit*2.**(31+shift)))
    return corrected


def competitors(scores):
    omitted = scores.astype(np.int16)
    omitted[:, CAT] = -129
    index = omitted.argmax(1)
    maximum = omitted[np.arange(len(scores)), index]
    return maximum + np.where(index < CAT, .5, -.5)


def train_data(parts, protect, dog_weight, target_mass):
    input_rows, labels, cuts, mass = [], [], [], []
    for features, scores, truth in parts:
        target = truth == CAT
        risk = (scores.argmax(1) == truth) & np.isin(truth, PROTECTED)
        protective_weight = np.where(truth == 5, protect*dog_weight, protect)
        relative = np.where(risk, protective_weight, 1.) * ~target
        weights = target * (target_mass/target.sum()) + relative * ((1-target_mass)/relative.sum())
        input_rows.append(features.astype(np.float64)/127)
        labels.append(target)
        cuts.append(competitors(scores))
        mass.append(weights/len(parts))
    x = np.concatenate(input_rows)
    x = np.c_[x, np.ones(len(x))]
    return x, np.concatenate(labels), np.concatenate(cuts), np.concatenate(mass)


def loss(theta, anchor, ridge, dataset):
    x, labels, cuts, weight = dataset
    delta = theta-anchor
    relative = (x @ theta - cuts)/TEMPERATURE
    difference = np.logaddexp(0, relative) - labels*relative
    value = weight @ difference + ridge * (delta @ delta)/len(delta)
    gradient = x.T @ (weight*(expit(relative)-labels))/TEMPERATURE + 2*ridge*delta/len(delta)
    return value, gradient


def evaluate(parts, head):
    rows = []
    weights, bias, multiplier, shift = head
    for features, scores, labels in parts:
        edited = scores.copy()
        sums = features.astype(np.int64) @ weights[CAT].astype(np.int64) + bias[CAT]
        edited[:, CAT] = requant_int8(sums, multiplier[CAT], shift, 0)
        prediction = edited.argmax(1)
        success = prediction == labels
        rows.append((int(success.sum()), *(int(success[labels == cls].sum()) for cls in (CAT, *PROTECTED))))
    return rows


def details(tag, control, scores, validation):
    row = {"candidate": tag}
    for name, (_, _, labels), old, new in zip(SOURCES, validation, control, scores, strict=True):
        for group, l, a, b in zip(("all", "cat", "car", "dog", "truck"), (None, CAT, *PROTECTED), old, new, strict=True):
            count = len(labels) if l is None else int((labels == l).sum())
            row.update({f"{name}_{group}": b, f"{name}_{group}_delta": b-a, f"{name}_{group}_n": count})
    return row


def score(row):
    cat = [row[f"{src}_cat_delta"]/row[f"{src}_cat_n"] for src in SOURCES]
    loss = [row[f"{src}_{cls}_delta"]/row[f"{src}_{cls}_n"] for src in SOURCES for cls in ("car", "dog", "truck")]
    total = [row[f"{src}_all_delta"]/row[f"{src}_all_n"] for src in SOURCES]
    truck = sum(row[f"{src}_truck_delta"] for src in SOURCES)

    return (min(cat), np.mean(cat) + np.mean(loss), min(total), truck)


def best_head(rows):
    permitted = []
    for row, head in rows:
        dog_vehicle = [row[f"{src}_{cls}_delta"]/row[f"{src}_{cls}_n"]
                       for src in SOURCES for cls in ("car", "dog", "truck")]
        dogs = [row[f"{src}_dog_delta"]/row[f"{src}_dog_n"] for src in SOURCES]
        if np.mean(dog_vehicle) >= -.012 and np.mean(dogs) >= -.016:
            permitted.append((row, head))
    return max(permitted, key=lambda row: score(row[0]))


def save(out, source, fixed, corrected):
    out.mkdir(exist_ok=True)
    mask = np.arange(len(fixed[0])) != CAT
    if any(not np.array_equal(a[mask], b[mask]) for a, b in zip(fixed[:3], corrected[:3], strict=True)):
        raise ValueError("A frozen classifier row changed")
    weights, bias, multiplier, shift = corrected
    np.savez(out/"cifar_quadrants.npz", weights=weights, bias=bias, multiplier=multiplier, shift=shift)
    copyfile(source/"cifar_int8.h", out/"cifar_int8.h")


def compare_one(name, path, train, validation, out):
    model = read_bundle(path)
    _, head = model
    examples = extract(model, train)
    development = extract(model, validation)
    before = evaluate(development, head)
    anchor = decoded_row(head)
    rows = [(details("original", before, before, development), head)]
    threshold = []
    for amount in (-2, 2, 4, 6, 8):
        old_weights, old_bias, old_multiplier, shift = head
        bias = old_bias.copy()
        bias[CAT] += round(amount*2.**(31+shift)/int(old_multiplier[CAT]))
        edited = (old_weights, bias, old_multiplier, shift)
        row = details(f"bias_{amount}", before, evaluate(development, edited), development)
        threshold.append((row, edited))
    for protect, dogs, ridge in ((3., 1., .03), (3., 2., .01), (3., 3., .003), (3., 5., .003)):
        for mass in (.16, .23):
            features = train_data(examples, protect, dogs, mass)
            solve = partial(loss, anchor=anchor, ridge=ridge, dataset=features)
            fitted = minimize(solve, anchor, method="L-BFGS-B", jac=True, options={"maxiter": 140})
            if not np.isfinite(fitted.fun):
                raise ValueError("Non-finite classification fit")
            for alpha in (.35, .65, 1.):
                label = f"row_dog{dogs:g}_ridge{ridge:g}_cat{mass:g}_alpha{alpha:g}"
                edited = quantize_row(anchor + alpha*(fitted.x-anchor), head)
                rows.append((details(label, before, evaluate(development, edited), development), edited))
    best, learned = best_head(rows)
    def match_cat_gain(entry):
        return sum(abs(entry[0][f"{src}_cat_delta"]-best[f"{src}_cat_delta"]) for src in SOURCES)
    bias_only, simple = min(threshold, key=match_cat_gain)
    save(out/f"{name}_learned", path, head, learned)
    save(out/f"{name}_bias", path, head, simple)
    table(out/f"{name}_development.csv", [row for row, _ in (*rows, *threshold)])
    print(name, "choice", best["candidate"], "bias control", bias_only["candidate"], flush=True)
    return (dict(parent=name, mode="learned", **best), dict(parent=name, mode="bias", **bias_only))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cifar", "stl", "coco-train", "coco-dev", "shift-train", "shift-dev", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--vehicle", type=Path, default=ROOT/"03_实验与结果/results/bench/image_cifar102_adaptation_20261205/vehicle_selected")
    parser.add_argument("--mixed", type=Path, default=ROOT/"03_实验与结果/results/bench/image_resolution_20261205/mixed12")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    training, validation = load_parts(args)
    choices = []
    with threadpool_limits(limits=4, user_api="blas"):
        for name in ("vehicle", "mixed"):
            choices.extend(compare_one(name, getattr(args, name), training, validation, args.out))
    table(args.out/"selection.csv", choices)


if __name__ == "__main__":
    main()
