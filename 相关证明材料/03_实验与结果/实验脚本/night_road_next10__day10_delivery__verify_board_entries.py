#!/usr/bin/env python3
"""Compare the final normal image and road entry replies with the accepted receipt."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

CLASSES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def one_reply(path):
    replies = [json.loads(line) for line in Path(path).read_text(encoding="utf-8-sig").splitlines() if line.startswith("{")]
    if len(replies) != 1:
        raise ValueError(f"{path}: expected one JSON reply, got {len(replies)}")
    return replies[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--logs", type=Path, required=True)
    parser.add_argument("--previous-receipt", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    previous = json.loads(args.previous_receipt.read_text(encoding="utf-8"))
    image = one_reply(args.logs / "image.log")
    old_image = previous["board_entries"]["image"]
    image_result = dict(
        prediction=image["label"], cycles=image["cycles"], scores=image["scores"],
        reference_prediction=old_image["prediction"], reference_cycles=old_image["cycles"],
        reference_scores=old_image["scores"],
        score_differences=sum(a != b for a, b in zip(image["scores"], old_image["scores"], strict=True)),
        prediction_difference=int(image["label"] != old_image["prediction"]),
        cycle_difference=int(image["cycles"] - old_image["cycles"]))
    answers = {row["road_target_id"]: row for row in read_csv(args.repo / "03_实验与结果/results/bench/road333_attribution/road333_answers.csv")}
    cases = read_csv(args.repo / "03_实验与结果/results/bench/next10_delivery_20261216/day9_normal_entry_cases.csv")
    road_results = []
    for case in cases:
        target_id, mode = case["road_target_id"], case["mode"]
        reply = one_reply(args.logs / "road" / f"{target_id}_{mode}.log")
        expected = [int(answers[target_id][f"{mode}_score_{name}"]) for name in CLASSES]
        expected_prediction = int(answers[target_id][f"{mode}_prediction"])
        road_results.append(dict(
            road_target_id=target_id, mode=mode, photo=case["photo"],
            score_differences=sum(a != b for a, b in zip(reply["scores"], expected, strict=True)),
            prediction_difference=int(reply["label"] != CLASSES[expected_prediction]),
            board_scores=reply["scores"], reference_scores=expected,
            board_cycles=reply["cycles"], passes=reply["passes"]))
    result = dict(
        status="pass" if image_result["score_differences"] == 0 and image_result["prediction_difference"] == 0
               and all(not row["score_differences"] and not row["prediction_difference"] for row in road_results) else "fail",
        image=image_result,
        road=dict(cases=len(road_results), manual=sum(row["mode"] == "manual" for row in road_results),
                  auto=sum(row["mode"] == "auto" for row in road_results),
                  score_differences=sum(row["score_differences"] for row in road_results),
                  prediction_differences=sum(row["prediction_difference"] for row in road_results),
                  results=road_results))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["status"] != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
