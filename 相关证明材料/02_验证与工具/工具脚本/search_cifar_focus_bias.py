"""Search small INT8 bias moves for car/truck/cat/dog with source guards."""

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from diagnose_cifar_transfer import table
from eval_cifar_flip import CLASSES
from fit_cifar_focus_rows import FOCUS, SOURCES, measure
from train_cifar_cat_row import load_parts
from train_cifar_multiview import read_bundle
from train_cifar_pet_rows import export


def shifted(head, label, score_offset):
    weights, bias, multiplier, shift = head
    bias = bias.copy()
    bias[label] += round(score_offset * 2.**(31+shift) / int(multiplier[label]))
    return weights, bias, multiplier, shift


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cifar", "stl", "coco-train", "coco-dev", "shift-train", "shift-dev", "base", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--guard", type=Path, nargs="+", required=True)
    parser.add_argument("--start", type=Path, help="optional modified head to start bias search from")
    parser.add_argument("--radius", type=int, default=12)
    parser.add_argument("--freeze-car", action="store_true", help="keep the automobile row at the base values")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    training, validation = load_parts(args)
    model = read_bundle(args.base)
    _, original = model
    guards = [read_bundle(path)[1] for path in args.guard]
    with threadpool_limits(limits=4, user_api="blas"):

        from train_cifar_cat_row import extract
        development = [(features.astype(np.int64), scores, truth)
                       for features, scores, truth in extract(model, validation)]
        good = [truth == scores.argmax(1) for _, scores, truth in development]
        original_row = measure(development, original, good)
        guard_rows = [measure(development, head, good) for head in guards]

    def floors(source, category):
        key = f"{source}_{category}"
        return max(row[key] for row in guard_rows)

    def assess(head):
        row = measure(development, head, good)
        total_ok = all(row[f"{source}_all"] >= original_row[f"{source}_all"] for source in SOURCES)
        target_ok = all(row[f"{source}_{CLASSES[label]}"] >= original_row[f"{source}_{CLASSES[label]}"]
                        for source in SOURCES for label in (3, 5))
        target_ok &= row["coco_truck"] >= original_row["coco_truck"]
        car_ok = (all(row[f"{source}_automobile"] >= original_row[f"{source}_automobile"]
                      for source in SOURCES) if args.freeze_car else True)
        truck_gain = row["cifar102_truck"] - original_row["cifar102_truck"]
        passed = total_ok and target_ok and car_ok and truck_gain > 0
        source_ok = sum(row[f"{source}_all"] >= original_row[f"{source}_all"] for source in SOURCES)
        car_ok_count = sum(row[f"{source}_automobile"] >= original_row[f"{source}_automobile"]
                           for source in SOURCES)
        target_ok_count = sum(row[f"{source}_{CLASSES[label]}"] >= original_row[f"{source}_{CLASSES[label]}"]
                              for source in SOURCES for label in (3, 5))
        target_ok_count += row["coco_truck"] >= original_row["coco_truck"]
        target_gain = sum(row[f"{source}_{CLASSES[label]}_delta"]
                          for source in SOURCES for label in FOCUS)
        worst_total = min(row[f"{source}_all_delta"] / row[f"{source}_all_n"] for source in SOURCES)
        rank = (passed, source_ok, car_ok_count, truck_gain, target_ok_count, target_gain, worst_total,
                sum(row[f"{source}_all_delta"] for source in SOURCES))
        return dict(candidate="", passes=passed, truck_gain=truck_gain, source_ok=source_ok,
                    car_ok=car_ok, car_ok_count=car_ok_count,
                    target_ok_count=target_ok_count, rank=rank, **row)

    current = read_bundle(args.start)[1] if args.start else original
    if args.freeze_car:
        weights, bias, multiplier, shift = current
        weights, bias, multiplier = weights.copy(), bias.copy(), multiplier.copy()
        weights[1], bias[1], multiplier[1] = original[0][1], original[1][1], original[2][1]
        current = weights, bias, multiplier, shift
    best_row = assess(current)
    best_head = current
    rows = []
    for round_index in range(4):
        changed = False
        for label in FOCUS:
            if args.freeze_car and label == 1:
                continue
            round_best = None
            for offset in range(-args.radius, args.radius + 1):
                head = shifted(current, label, offset)
                row = assess(head)
                row["candidate"] = f"round{round_index}_{CLASSES[label]}_{offset:+d}"
                rows.append(row)
                if round_best is None or row["rank"] > round_best[0]:
                    round_best = row["rank"], row, head
            _, row, head = round_best
            if row["rank"] > best_row["rank"]:
                best_row, best_head = row, head
            if head is not current:
                current = head
                changed = True
        if not changed:
            break
    best_row["candidate"] = "best_bias_search"
    export(args.out / ("selected" if best_row["passes"] else "best_constrained"), args.base, best_head)
    table(args.out / "development.csv", rows)
    criterion = ("source totals, automobile, cat/dog non-decreasing; COCO truck non-decreasing; CIFAR-10.2 truck strictly higher"
                 if args.freeze_car else
                 "source totals non-decreasing vs base; cat/dog non-decreasing in all sources; COCO truck non-decreasing; CIFAR-10.2 truck strictly higher")
    selection = dict(choice=best_row, base=original_row,
                     criterion=criterion,
                     exported="selected" if best_row["passes"] else "best_constrained")
    (args.out / "selection.json").write_text(json.dumps(selection, ensure_ascii=False, indent=2) + "\n",
                                               encoding="utf-8")
    print("SELECTED", best_row["candidate"], best_row["passes"], best_row["rank"], flush=True)


if __name__ == "__main__":
    main()
