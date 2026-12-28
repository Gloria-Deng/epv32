#!/usr/bin/env python3
"""Compare normal -RoadFraming Aerial entry replies with saved road INT8 references."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

CLASSES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")
ROOT = Path(__file__).resolve().parents[3]


def read_csv(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    answers = {row["road_target_id"]: row for row in read_csv(ROOT / "03_实验与结果/results/bench/road333_attribution/road333_answers.csv")}
    cases = read_csv(Path(__file__).with_name("day9_normal_entry_cases.csv"))
    results = []
    for case in cases:
        target_id, mode = case["road_target_id"], case["mode"]
        log = args.logs / f"{target_id}_{mode}.log"
        replies = [json.loads(line) for line in log.read_text(encoding="utf-8-sig").splitlines() if line.startswith("{")]
        if len(replies) != 1:
            raise RuntimeError(f"{log}: expected one JSON reply, got {len(replies)}")
        reply = replies[0]
        expected = [int(answers[target_id][f"{mode}_score_{name}"]) for name in CLASSES]
        expected_prediction = int(answers[target_id][f"{mode}_prediction"])
        results.append({
            "road_target_id": target_id, "mode": mode, "photo": case["photo"],
            "score_differences": sum(a != b for a, b in zip(reply["scores"], expected, strict=True)),
            "prediction_difference": int(reply["label"] != CLASSES[expected_prediction]),
            "board_scores": reply["scores"], "reference_scores": expected,
            "board_cycles": reply["cycles"], "passes": reply["passes"],
        })
    summary = {
        "cases": len(results), "score_differences": sum(r["score_differences"] for r in results),
        "prediction_differences": sum(r["prediction_difference"] for r in results),
        "all_identical": all(not r["score_differences"] and not r["prediction_difference"] for r in results),
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return int(not summary["all_identical"])


if __name__ == "__main__":
    raise SystemExit(main())
