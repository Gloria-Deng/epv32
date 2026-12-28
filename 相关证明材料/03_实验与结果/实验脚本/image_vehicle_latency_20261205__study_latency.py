"""Compare vehicle locating policies before sending a fixed input to the FPGA."""

import argparse
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import numpy as np
from PIL import Image, ImageOps


STUDY = Path(__file__).resolve().parents[1]/"image_vehicle_locator_20261205"
sys.path.insert(0, str(STUDY))
from evaluate_locator import load_csv, prediction, save_csv
from eval_cifar_flip import image_reference
from reference_locator import ReferenceLocator
from vehicle_locator import ORDINARY, frame, selected_view, with_context


FULL_MODEL = "416_fp32"
MODELS = ("224_fp32", "288_fp32", "288_int8", "352_fp32", "352_int8", "416_int8", FULL_MODEL)


def read_photos(sets, name):
    rows = load_csv(sets/f"{name}.csv")
    photos = []
    for row in rows:
        with Image.open(row["local_photo"]) as original:
            photos.append(ImageOps.exif_transpose(original).convert("RGB"))
    return rows, photos, np.asarray([int(row["label"]) for row in rows])


def estimate_images(model, photos):
    locator = ReferenceLocator(model, optimized=True)
    locator.locate(photos[0])
    positions, times = [], []
    for photo in photos:
        started = perf_counter()
        positions.append(locator.locate(photo))
        times.append((perf_counter()-started)*1e3)
    return np.asarray(positions), np.asarray(times)


def contextualize(photo, estimated, ordinary):
    view = selected_view(estimated, 1.35, .45)
    return with_context(photo, view, ordinary, 26)


def prepare_views(args, photos, names):
    ordinary = np.stack([frame(photo, ORDINARY) for photo in photos])
    results = {}
    for name in names:
        estimated, times = estimate_images(args.models/f"{name}.onnx", photos)
        composed = np.stack([contextualize(photo, loc, original)
                             for photo, loc, original in zip(photos, estimated, ordinary, strict=True)])
        results[name] = (estimated, times, composed)
        print(name, "median locator ms", round(median(times), 4), flush=True)
    return ordinary, results


def use_full(estimated, confidence, size):
    return (estimated[:, 3] < confidence) | (estimated[:, 2] < size)


def case(name, model, labels, predictions, duration, fallbacks, confidence=0., size=0.):
    correct = predictions == labels
    return dict(name=name, model=model, cars=int(correct[labels == 1].sum()),
                trucks=int(correct[labels == 9].sum()), correct=int(correct.sum()),
                locator_mean_ms=round(float(np.mean(duration)), 4),
                locator_p50_ms=round(float(np.median(duration)), 4),
                locator_p95_ms=round(float(np.percentile(duration, 95)), 4),
                full_count=int(np.count_nonzero(fallbacks)), minimum_confidence=confidence, minimum_side=size)


def pick(rows, reference):
    meeting_both = [row for row in rows if all(row[key] >= reference[key] for key in ("cars", "trucks"))]
    if meeting_both:
        return min(meeting_both, key=lambda row: row["locator_mean_ms"])
    return max(rows, key=lambda row: (min(row["cars"]-reference["cars"], row["trucks"]-reference["trucks"]),
                                      row["correct"], -row["locator_mean_ms"]))


def select(args):
    _, photos, labels = read_photos(args.sets, "development")
    ordinary, views = prepare_views(args, photos, MODELS)
    side, reference = image_reference(args.classifier, verify=True)
    predict = {name: prediction(reference, value[2], labels, side) for name, value in views.items()}
    zeros = np.zeros(len(labels))
    baseline = case("ordinary", "", labels, prediction(reference, ordinary, labels, side), zeros, zeros)
    fixed = [case("fixed", name, labels, predict[name], views[name][1], zeros) for name in MODELS]
    fallback_cases = []
    for name in MODELS[:-1]:
        estimated, elapsed, _ = views[name]
        for confidence in (.55, .68, .80):
            for size in (.14, .21, .28):
                mask = use_full(estimated, confidence, size)
                predicted = np.where(mask, predict[FULL_MODEL], predict[name])
                duration = elapsed+np.where(mask, views[FULL_MODEL][1], 0)
                fallback_cases.append(case("cascade", name, labels, predicted, duration, mask, confidence, size))
    control = fixed[-1]
    fast = pick(fixed[:-1], control)
    cascade = pick(fallback_cases, control)
    save_csv(args.out/"development.csv", [baseline, *fixed, *fallback_cases])
    save_csv(args.out/"selected.csv", [control, fast, cascade])
    print("Selected on development", control, fast, cascade, flush=True)


def pack(args):
    policies = load_csv(args.out/"selected.csv")
    names = list(dict.fromkeys(row["model"] for row in policies))
    buckets, captures, marks, manifest = [], [], [], []
    offset = 0
    for cohort in args.subsets:
        rows, photos, labels = read_photos(args.sets, cohort)
        ordinary, variants = prepare_views(args, photos, names)
        sequences = {"ordinary": ordinary}
        for policy in policies:
            name, model = policy["name"], policy["model"]
            estimate, times, prepared = variants[model]
            fallback = np.zeros(len(rows), dtype=bool)
            if name == "cascade":
                fallback = use_full(estimate, float(policy["minimum_confidence"]), float(policy["minimum_side"]))
                prepared = np.where(fallback[:, None, None, None], variants[FULL_MODEL][2], prepared)
                times = times+np.where(fallback, variants[FULL_MODEL][1], 0.)
            key = "original" if model == FULL_MODEL else name
            sequences[key] = prepared
            for meta, ms, bigger in zip(rows, times, fallback, strict=True):
                meta[key+"_locator_ms"] = float(ms)
                meta[key+"_fallback"] = int(bigger)
        manifest.extend(dict(cohort=cohort, photo=row["photo"], group=row["group"], label=int(row["label"]),
                             **{k:v for k,v in row.items() if k.endswith(("_ms","_fallback"))}) for row in rows)
        for label, pixels in sequences.items():
            marks.append(dict(cohort=cohort, method=label, start=offset, stop=offset+len(labels)))
            buckets.append(pixels)
            captures.append(labels)
            offset += len(labels)
    save_csv(args.out/"board_ranges.csv", marks)
    save_csv(args.out/"board_manifest.csv", manifest)
    np.savez_compressed(args.out/"board_inputs.npz",images=np.concatenate(buckets),labels=np.concatenate(captures))


def summarize(args):
    capture = load_csv(args.capture)
    frames = load_csv(args.out/"board_manifest.csv")
    marks = load_csv(args.out/"board_ranges.csv")
    rows = []
    for mark in marks:
        cohort, method = mark["cohort"], mark["method"]
        start, stop = int(mark["start"]), int(mark["stop"])
        images = [row for row in frames if row["cohort"] == cohort]
        scores = capture[start:stop]
        labels = np.asarray([int(row["label"]) for row in images])
        np.testing.assert_array_equal(labels, [int(row["label"]) for row in scores])
        guessed = np.asarray([int(row["final_prediction"]) for row in scores])
        for image, label in zip(images, guessed, strict=True):
            image[method+"_prediction"] = int(label)
        cycles = np.asarray([int(row["image_cycles"]) for row in scores])
        assert {int(row["conv2_cycles"]) for row in scores} == {29579}
        assert {int(row["inference_count"]) for row in scores} == {1}
        cost = [float(row[method+"_locator_ms"]) for row in images] if method != "ordinary" else np.zeros(len(labels))
        falls = [int(row[method+"_fallback"]) for row in images] if method != "ordinary" else np.zeros(len(labels))
        candidates = case(method, "", labels, guessed, cost, falls)
        rows.append(dict(cohort=cohort, images=len(scores), **candidates,
                         mean_cycles=round(float(np.mean(cycles)), 3), p95_cycles=float(np.percentile(cycles,95))))
    save_csv(args.out/"board_by_source.csv", rows)
    save_csv(args.out/"board_per_photo.csv", frames)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("select","pack","summarize"))
    parser.add_argument("--models",type=Path)
    parser.add_argument("--sets",type=Path)
    parser.add_argument("--classifier",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--subsets",nargs="+",default=("bdd_held","a2d2","iruvd"))
    parser.add_argument("--capture",type=Path)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    {"select":select,"pack":pack,"summarize":summarize}[args.mode](args)


if __name__ == "__main__":
    main()
