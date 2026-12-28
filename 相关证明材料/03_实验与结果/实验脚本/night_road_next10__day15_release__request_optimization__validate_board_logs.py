#!/usr/bin/env python3
"""Read real PowerShell logs as strict UTF-8 and validate every returned object."""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROUNDING_TOLERANCE_MS = .01


def read_log(folder, name):
    text = (folder / name).read_text(encoding="utf-8")
    if "\ufffd" in text:
        raise AssertionError(f"Replacement character in {name}")
    rows = [json.loads(line) for line in text.splitlines() if line.startswith("{")]
    return text, rows


def validate_group(objects, summary=None):
    checks = {
        "object_count": bool(objects),
        "object_order": [row.get("object_index", 0) for row in objects] == list(range(len(objects))),
    }
    if summary is not None:
        checks["object_count"] = checks["object_count"] and len(objects) == int(summary["object_count"])
        checks["classification_calls"] = int(summary["classification_calls"]) == len(objects)
    prepare_ms = float(objects[0]["prepare_ms"])
    checks["same_prepare_time"] = all(abs(float(row["prepare_ms"]) - prepare_ms) <= ROUNDING_TOLERANCE_MS
                                      for row in objects)
    if summary is None:
        row = objects[0]
        checks["object_0_elapsed"] = (
            abs(float(row["elapsed_ms"]) - prepare_ms - float(row["board_request_ms"]))
            <= ROUNDING_TOLERANCE_MS
        )
        return checks
    submit = summary.get("road_submit")
    cumulative_ms = 0.
    for row in objects:
        wait_ms = float(row["board_request_ms"])
        if submit == "sequential":
            cumulative_ms += wait_ms
        elif submit == "batch":
            cumulative_ms = wait_ms
        else:
            raise AssertionError(f"Unknown road_submit: {submit}")
        expected_ms = prepare_ms + cumulative_ms
        checks[f"object_{row['object_index']}_elapsed"] = (
            abs(float(row["elapsed_ms"]) - expected_ms) <= ROUNDING_TOLERANCE_MS
        )
    if summary is not None:
        whole_ms = float(summary["whole_request_ms"])
        checks["last_elapsed_not_after_whole"] = float(objects[-1]["elapsed_ms"]) <= whole_ms + .001
        checks["whole_covers_prepare_and_submit"] = (
            whole_ms + ROUNDING_TOLERANCE_MS >= prepare_ms + float(summary["board_submit_ms"])
        )
    return checks


def grouped_requests(rows):
    objects = [row for row in rows if "object_index" in row]
    summaries = [row for row in rows if "whole_request_ms" in row]
    groups = []
    offset = 0
    for summary in summaries:
        count = int(summary["object_count"])
        groups.append((objects[offset:offset + count], summary))
        offset += count
    if offset != len(objects):
        raise AssertionError("Object replies do not match whole-request summaries")
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", type=Path, default=HERE / "03_实验与结果/results/board_outputs_day17",
                        help="directory containing the five current real-board logs")
    parser.add_argument("--out", type=Path, default=HERE / "03_实验与结果/results/board_output_validation.json")
    args = parser.parse_args()
    texts, rows = {}, {}
    for name in ("single.log", "multi_sequential.log", "multi_batch.log", "unlocated.log",
                 "image_keyword_image.log"):
        texts[name], rows[name] = read_log(args.logs, name)

    single = rows["single.log"]
    sequential_groups = grouped_requests(rows["multi_sequential.log"])
    batch_groups = grouped_requests(rows["multi_batch.log"])
    unlocated_groups = grouped_requests(rows["unlocated.log"])
    switched_groups = grouped_requests(rows["image_keyword_image.log"])
    sequential = sequential_groups[0][0]
    batch = batch_groups[0][0]
    unlocated = unlocated_groups[0][0]
    switched = [row for group, _ in switched_groups for row in group]
    keywords = [row for row in rows["image_keyword_image.log"] if row.get("model") == "kws"]

    checks = {
        "single_reply": len(single) == 1 and len(single[0]["road"]["selected_box"]) == 5,
        "single_elapsed": validate_group(single)["object_0_elapsed"],
        "multi_three_objects": len(sequential) == len(batch) == 3,
        "multi_selected_box_five_items": all(len(row["road"]["selected_box"]) == 5
                                             for row in sequential + batch),
        "multi_pixels_four_items": all(len(row["road"]["selected_box_pixels"]) == 4
                                       for row in sequential + batch),
        "sequential_batch_scores_equal": [row["scores"] for row in sequential]
                                         == [row["scores"] for row in batch],
        "sequential_batch_boxes_equal": [row["road"]["selected_box"] for row in sequential]
                                        == [row["road"]["selected_box"] for row in batch],
        "sequential_batch_status_equal": [row["road_status"] for row in sequential]
                                        == [row["road_status"] for row in batch],
        "unlocated_one_fallback": len(unlocated) == 1 and unlocated[0]["road_status"] == "not_located"
                                  and not unlocated[0]["road_reported_vehicle"]
                                  and unlocated[0]["road"]["selected_box"] is None,
        "switch_two_requests": len(switched_groups) == 2,
        "switch_six_object_replies": len(switched) == 6 and len(keywords) == 1,
        "switch_scores_equal": [row["scores"] for row in switched[:3]]
                              == [row["scores"] for row in switched[3:]],
        "chinese_car_preserved": any("汽车" in text for text in texts.values()),
        "chinese_unlocated_preserved": "未定位" in texts["unlocated.log"],
        "all_strict_utf8_without_replacement": True,
    }
    timing_groups = {
        "multi_sequential": sequential_groups,
        "multi_batch": batch_groups,
        "unlocated": unlocated_groups,
        "image_keyword_image": switched_groups,
    }
    for name, groups in timing_groups.items():
        for index, (objects, summary) in enumerate(groups):
            for label, passed in validate_group(objects, summary).items():
                checks[f"{name}_{index}/{label}"] = passed

    result = {
        "all_passed": all(checks.values()),
        "checks": checks,
        "logs": args.logs.resolve().relative_to(HERE).as_posix()
                if args.logs.resolve().is_relative_to(HERE) else str(args.logs.resolve()),
        "single_selected_box_items": len(single[0]["road"]["selected_box"]),
        "multi_selected_box_items": [len(row["road"]["selected_box"]) for row in batch],
        "multi_confidences": [row["road"]["selected_box"][4] for row in batch],
        "unlocated_classification_calls": 1,
        "image_keyword_image_object_replies": len(switched),
        "timing_scope": "batch board_request_ms starts at the common batch write; sequential sums independent waits",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
