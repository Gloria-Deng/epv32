#!/usr/bin/env python3
"""Summarize one measurement directory without rerunning or reading other results."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from summarize_performance import write_summaries

METRICS = ("prepare_ms", "board_submit_ms", "whole_request_ms")


def read_rows(out):
    with (out / "per_request.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    counts = {}
    for row in rows:
        signature = json.loads(row.get("signature") or "[]")
        row["selected_box_count"] = sum(
            isinstance(item.get("selected_box_pixels"), list)
            and len(item["selected_box_pixels"]) == 4
            for item in signature
        )
        row["whole_image_fallback"] = row["selected_box_count"] == 0
        row["actual_crop_count"] = int(row.get("actual_crop_count") or row["classification_calls"])
        if row.get("repeat_index"):
            row["repeat_index"] = int(row["repeat_index"])
        else:
            key = (row["workload"], row["variant"], row["image"], row["round"])
            row["repeat_index"] = counts.get(key, 0)
            counts[key] = row["repeat_index"] + 1
    return rows


def stats(rows, key):
    values = [float(row[key]) for row in rows]
    if not values:
        return {"samples": 0}
    return {"samples": len(values), "median": float(np.median(values)),
            "p95": float(np.percentile(values, 95)), "min": min(values), "max": max(values)}


def request_counts(rows):
    return {
        "requests": len(rows),
        "images": len({row["image"] for row in rows}),
        "classification_calls": sum(int(row["classification_calls"]) for row in rows),
        "locator_forwards": sum(int(row["locator_forwards"]) for row in rows),
        "candidate_cache_hits": sum(int(row["candidate_cache_hits"]) for row in rows),
        "actual_crop_count": sum(int(row["actual_crop_count"]) for row in rows),
        "selected_box_count": sum(int(row["selected_box_count"]) for row in rows),
        "whole_image_fallbacks": sum(row["whole_image_fallback"] for row in rows),
    }


def pair_key(row):
    return (row["workload"], row["image"], int(row["round"]), row["repeat_index"],
            row["selected_box_count"])


def comparison_result(left_rows, right_rows, left_variant, right_variant, paired,
                      difference, pairing, left_role="", right_role=""):
    result = {
        "left_variant": left_variant, "right_variant": right_variant,
        "left_role": left_role, "right_role": right_role,
        "difference": difference, "pairing": pairing, "paired_samples": len(paired),
        "left_samples": len(left_rows),
        "right_samples": len(right_rows),
        "images": len({left_row["image"] for left_row, _ in paired}),
        "selected_box_count": paired[0][0]["selected_box_count"] if paired else None,
        "left": request_counts(left_rows), "right": request_counts(right_rows),
        "metrics": {},
    }
    for metric in METRICS:
        differences = [float(right_row[metric]) - float(left_row[metric])
                       for left_row, right_row in paired]
        speedups = [float(left_row[metric]) / float(right_row[metric])
                    for left_row, right_row in paired
                    if float(left_row[metric]) > 0 and float(right_row[metric]) > 0]
        result["metrics"][metric] = {
            "left": stats(left_rows, metric), "right": stats(right_rows, metric),
            "paired_difference": {
                "samples": len(differences),
                "median": float(np.median(differences)) if differences else None,
                "p95": float(np.percentile(differences, 95)) if differences else None,
                "right_faster_pairs": sum(value < 0 for value in differences),
                "left_faster_pairs": sum(value > 0 for value in differences),
                "equal_pairs": sum(value == 0 for value in differences),
                "median_right_over_left_ratio": float(np.median(
                    [float(right_row[metric]) / float(left_row[metric])
                     for left_row, right_row in paired if float(left_row[metric]) > 0]))
                    if any(float(left_row[metric]) > 0 for left_row, _ in paired) else None,
                "median_log2_speedup": float(np.median(np.log2(speedups))) if speedups else None,
            },
        }
    return result


def compare(rows, left_variant, right_variant):
    """Pair by photo, round, repeat and effective box count; difference is right-left."""
    grouped = {}
    for row in rows:
        if row["variant"] in (left_variant, right_variant):
            grouped.setdefault(pair_key(row), {}).setdefault(row["variant"], []).append(row)
    paired = [(group[left_variant][0], group[right_variant][0])
              for _, group in sorted(grouped.items())
              if len(group.get(left_variant, [])) == len(group.get(right_variant, [])) == 1]
    left_rows = [row for row in rows if row["variant"] == left_variant]
    right_rows = [row for row in rows if row["variant"] == right_variant]
    return comparison_result(
        left_rows, right_rows, left_variant, right_variant, paired,
        "right_minus_left_ms",
        "same workload, image, round, repeat_index, submit variants and effective box count",
        left_role="sequential request", right_role="batch request")


def repeated_occurrences(rows):
    variants = sorted({row["variant"] for row in rows})
    return {
        f"repeat_{repeat_index}": {
            variant: side_summary([row for row in rows
                                   if row["variant"] == variant
                                   and row["repeat_index"] == repeat_index])
            for variant in variants
        }
        for repeat_index in (0, 1)
    }


def repeated_occurrences_by_effective_boxes(rows):
    return {str(count): repeated_occurrences(
        [row for row in rows if row["selected_box_count"] == count])
        for count in (0, 1)}


def repeated_cross_submit(rows):
    return {f"repeat_{repeat_index}": by_effective_boxes(
        [row for row in rows if row["repeat_index"] == repeat_index],
        "new_sequential", "new_batch", (0, 1))
        for repeat_index in (0, 1)}


def repeated_same_submit(rows, variant):
    selected = [row for row in rows if row["variant"] == variant]
    result = {}
    for count in (0, 1):
        first_rows = [row for row in selected
                      if row["repeat_index"] == 0 and row["selected_box_count"] == count]
        second_rows = [row for row in selected
                       if row["repeat_index"] == 1 and row["selected_box_count"] == count]
        grouped = {}
        for repeat_index, repeat_rows in ((0, first_rows), (1, second_rows)):
            for row in repeat_rows:
                key = (row["workload"], row["image"], int(row["round"]))
                grouped.setdefault(key, {}).setdefault(repeat_index, []).append(row)
        paired = [(group[0][0], group[1][0]) for _, group in sorted(grouped.items())
                  if len(group.get(0, [])) == len(group.get(1, [])) == 1]
        result[str(count)] = comparison_result(
            first_rows, second_rows, variant, variant, paired,
            "second_minus_first_ms_within_submit",
            "same workload, image, round, submit variant and effective box count",
            left_role="first request (repeat_index=0)",
            right_role="immediate second request (repeat_index=1)")
    return result


def by_effective_boxes(rows, left_variant, right_variant, counts):
    return {str(count): compare([row for row in rows if row["selected_box_count"] == count],
                                left_variant, right_variant)
            for count in counts}


def side_summary(rows):
    return {**request_counts(rows), **{metric: stats(rows, metric) for metric in METRICS}}


def legacy_compatibility(rows):
    """Keep the historical report's top-level request-analysis fields."""
    if not any(row["variant"].startswith("old") for row in rows):
        return {}
    repeated_rows = [row for row in rows if row["workload"] == "repeated_image"]
    repeated = {}
    for variant in ("old", "new"):
        for repeat_index in (0, 1):
            selected = [row for row in repeated_rows
                        if row["variant"] == variant and row["repeat_index"] == repeat_index]
            repeated[f"{variant}/request_{repeat_index + 1}"] = {
                **stats(selected, "whole_request_ms"),
                "locator_forwards": sum(int(row["locator_forwards"]) for row in selected),
                "candidate_cache_hits": sum(int(row["candidate_cache_hits"]) for row in selected),
            }
    paired = []
    for key in sorted({(row["image"], int(row["round"])) for row in repeated_rows
                       if row["variant"] == "old" and row["repeat_index"] == 1}):
        old = [row for row in repeated_rows if row["variant"] == "old" and row["repeat_index"] == 1
               and (row["image"], int(row["round"])) == key]
        new = [row for row in repeated_rows if row["variant"] == "new" and row["repeat_index"] == 1
               and (row["image"], int(row["round"])) == key]
        if len(old) == len(new) == 1:
            paired.append(float(new[0]["whole_request_ms"]) - float(old[0]["whole_request_ms"]))
    repeated["paired_second_request_new_minus_old_ms"] = {
        "samples": len(paired), "median": float(np.median(paired)) if paired else None,
        "p95": float(np.percentile(paired, 95)) if paired else None,
        "improved_pairs": sum(value < 0 for value in paired),
    }
    multi = {}
    for variant in ("old_sequential", "new_sequential", "new_batch"):
        multi[variant] = stats([row for row in rows if row["workload"] == "multi_object"
                                and row["variant"] == variant], "whole_request_ms")
    paired = []
    groups = {(row["image"], int(row["round"])) for row in rows
              if row["workload"] == "multi_object"}
    for image, round_id in sorted(groups):
        old = [row for row in rows if row["workload"] == "multi_object"
               and row["variant"] == "old_sequential" and row["image"] == image
               and int(row["round"]) == round_id]
        new = [row for row in rows if row["workload"] == "multi_object"
               and row["variant"] == "new_batch" and row["image"] == image
               and int(row["round"]) == round_id]
        if len(old) == len(new) == 1:
            paired.append(float(new[0]["whole_request_ms"]) - float(old[0]["whole_request_ms"]))
    multi["paired_batch_minus_old_sequential_ms"] = {
        "samples": len(paired), "median": float(np.median(paired)) if paired else None,
        "p95": float(np.percentile(paired, 95)) if paired else None,
        "improved_pairs": sum(value < 0 for value in paired),
    }
    different = {variant: stats([row for row in rows if row["workload"] == "different_images"
                                 and row["variant"] == variant], "whole_request_ms")
                 for variant in ("old", "new")}
    return {"repeated_image": repeated, "multi_object": multi, "different_images": different}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True,
                        help="measurement directory containing per_request.csv")
    args = parser.parse_args()
    out = args.out.resolve()
    rows = read_rows(out)
    current = [row for row in rows if row["variant"].startswith("new_")
               and row["workload"] != "historical_multi_object"]
    multi = [row for row in current if row["workload"] == "multi_object"]
    different = [row for row in current if row["workload"] == "different_images"]
    repeated = [row for row in current if row["workload"] == "repeated_image"]
    keyword = [row for row in current if row["workload"] == "after_keyword"]
    historical_workloads = {row["workload"] for row in rows if row["variant"].startswith("old_")}
    historical = [row for row in rows if row["variant"].startswith("old_")
                  or row["workload"] in historical_workloads]
    result = {
        "source": str(out / "per_request.csv"),
        "rows": len(rows),
        "same_version": {
            "scope": "current same-version comparisons; each section states its difference direction in comparison_notes",
            "effective_box_source": "signature[].selected_box_pixels",
            "classification_calls_note": "classification_calls is reported separately and is not used for effective-box grouping",
            "comparison_notes": {
                "multi_object_by_effective_boxes": "跨方式：同图同轮，batch 减 sequential，首次与重复轮次按原记录全部配对",
                "different_images_single_object_by_effective_boxes": "跨方式：连续不同图同图同轮，batch 减 sequential",
                "repeated_image_cross_submit_by_repeat_index_and_effective_boxes": "跨方式：同图立即重复各自相同 repeat_index，batch 减 sequential",
                "repeated_image_immediate_repeat_by_effective_boxes": "旧字段：跨方式，首次与第二次合并后 batch 减 sequential，仅供兼容",
                "repeated_image_same_submit_second_minus_first_by_effective_boxes": "同方式：同图同轮，第二次 repeat_index=1 减首次 repeat_index=0",
            },
            "multi_object_by_effective_boxes": by_effective_boxes(
                multi, "new_sequential", "new_batch", (0, 1, 2, 3)),
            "different_images_single_object_by_effective_boxes": by_effective_boxes(
                different, "new_sequential", "new_batch", (0, 1)),
            "repeated_image_by_repeat_index": repeated_occurrences(repeated),
            "repeated_image_by_repeat_index_and_effective_boxes": repeated_occurrences_by_effective_boxes(
                repeated),
            "repeated_image_cross_submit_by_repeat_index_and_effective_boxes": repeated_cross_submit(
                repeated),
            "repeated_image_same_submit_second_minus_first_by_effective_boxes": {
                variant: repeated_same_submit(repeated, variant)
                for variant in ("new_sequential", "new_batch")
            },
            "repeated_image_immediate_repeat_by_effective_boxes": by_effective_boxes(
                repeated, "new_sequential", "new_batch", (0, 1)),
            "after_keyword": {
                "comparable": False,
                "reason": "sequential is the first image after the keyword; batch follows sequential on the same board, so this pair cannot compare keyword-switch latency",
                "variants": {
                    variant: side_summary([row for row in keyword if row["variant"] == variant])
                    for variant in ("new_sequential", "new_batch")
                },
            },
        },
        "historical_old_to_new": {
            "available": bool(historical),
            "scope": "separate old-versus-current comparison; not part of the same-version conclusion",
            "overall_by_submit": {
                submit: compare([row for row in historical if row["submit"] == submit],
                                f"old_{submit}", f"new_{submit}")
                for submit in ("sequential", "batch")
            },
            "old_sequential_vs_new_batch": compare(historical, "old_sequential", "new_batch"),
            "by_submit_and_effective_boxes": {
                submit: by_effective_boxes([row for row in historical if row["submit"] == submit],
                                           f"old_{submit}", f"new_{submit}", (0, 1, 2, 3))
                for submit in ("sequential", "batch")
            },
        },
        "workloads": {},
        **legacy_compatibility(rows),
    }
    for workload, variant in sorted({(row["workload"], row["variant"]) for row in rows}):
        selected = [row for row in rows if row["workload"] == workload and row["variant"] == variant]
        result["workloads"][f"{workload}/{variant}"] = {
            **request_counts(selected),
            "actual_crop_counts": {str(count): sum(row["actual_crop_count"] == count for row in selected)
                                   for count in (1, 2, 3)},
            "selected_box_counts": {str(count): sum(row["selected_box_count"] == count for row in selected)
                                    for count in (0, 1, 2, 3)},
            "candidate_cache_hits": sum(int(row["candidate_cache_hits"]) for row in selected),
            **{metric: stats(selected, metric) for metric in METRICS},
        }
    (out / "paired_analysis.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_summaries(out, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
