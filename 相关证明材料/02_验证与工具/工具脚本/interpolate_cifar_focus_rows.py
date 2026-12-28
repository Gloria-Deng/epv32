"""Interpolate focus rows between a base and a constrained candidate."""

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
from train_cifar_cat_row import extract, load_parts
from train_cifar_multiview import read_bundle
from train_cifar_pet_rows import decode, encode, export


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cifar", "stl", "coco-train", "coco-dev", "shift-train", "shift-dev", "base", "candidate", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--steps", type=int, default=20)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    _, validation = load_parts(args)
    model = read_bundle(args.base)
    _, base = model
    _, candidate = read_bundle(args.candidate)
    with threadpool_limits(limits=4, user_api="blas"):
        development = [(features.astype(np.int64), scores, truth)
                       for features, scores, truth in extract(model, validation)]
        good = [truth == scores.argmax(1) for _, scores, truth in development]
        base_row = measure(development, base, good)
        start, end = decode(base, FOCUS), decode(candidate, FOCUS)
        rows = []
        for step in range(args.steps + 1):
            amount = step / args.steps
            head = encode(start + amount * (end - start), base, FOCUS)
            row = measure(development, head, good)
            total_ok = all(row[f"{source}_all"] >= base_row[f"{source}_all"] for source in SOURCES)
            target_ok = all(row[f"{source}_{CLASSES[label]}"] >= base_row[f"{source}_{CLASSES[label]}"]
                            for source in SOURCES for label in (3, 5))
            target_ok &= row["coco_truck"] >= base_row["coco_truck"]
            truck_gain = row["cifar102_truck"] - base_row["cifar102_truck"]
            passed = total_ok and target_ok and truck_gain > 0
            source_ok = sum(row[f"{source}_all"] >= base_row[f"{source}_all"] for source in SOURCES)
            target_gain = sum(row[f"{source}_{CLASSES[label]}_delta"]
                              for source in SOURCES for label in (3, 5))
            worst_total = min(row[f"{source}_all_delta"] / row[f"{source}_all_n"] for source in SOURCES)
            rank = (passed, source_ok, truck_gain, target_gain, worst_total,
                    sum(row[f"{source}_all_delta"] for source in SOURCES), -amount)
            rows.append((dict(candidate=f"alpha{amount:g}", alpha=amount, passes=passed,
                              truck_gain=truck_gain, source_ok=source_ok, rank=rank, **row), head))
    rows.sort(key=lambda item: item[0]["rank"], reverse=True)
    chosen, head = rows[0]
    export(args.out / ("selected" if chosen["passes"] else "best_constrained"), args.base, head)
    table(args.out / "development.csv", [row for row, _ in rows])
    selection = dict(choice=chosen, base=base_row,
                     criterion="source totals non-decreasing vs base; cat/dog non-decreasing in all sources; COCO truck non-decreasing; CIFAR-10.2 truck strictly higher",
                     exported="selected" if chosen["passes"] else "best_constrained")
    (args.out / "selection.json").write_text(json.dumps(selection, ensure_ascii=False, indent=2) + "\n",
                                               encoding="utf-8")
    print("SELECTED", chosen["candidate"], chosen["passes"], chosen["rank"], flush=True)


if __name__ == "__main__":
    main()
