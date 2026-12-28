#!/usr/bin/env python3
"""Render readable performance tables from one paired_analysis.json directory."""
import argparse
import csv
import json
from pathlib import Path


METRICS = (("whole_request_ms", "整请求"), ("board_submit_ms", "板端提交"))
FIELDS = (
    "scenario", "effective_box_count", "metric", "variant", "images", "pairs",
    "sequential_images", "batch_images", "classification_calls", "locator_forwards",
    "sequential_classification_calls", "batch_classification_calls",
    "sequential_locator_forwards", "batch_locator_forwards",
    "sequential_median_ms", "sequential_p95_ms", "batch_median_ms", "batch_p95_ms",
    "batch_minus_sequential_median_ms", "batch_faster_pairs", "comparison_status", "note",
    "comparison", "repeat_index", "pairing", "left_variant", "right_variant",
    "left_repeat_index", "right_repeat_index", "left_images", "right_images",
    "left_requests", "right_requests", "left_classification_calls", "right_classification_calls",
    "left_locator_forwards", "right_locator_forwards", "left_candidate_cache_hits",
    "right_candidate_cache_hits", "candidate_cache_hits", "variant_median_ms", "variant_p95_ms",
    "left_median_ms", "left_p95_ms", "right_median_ms", "right_p95_ms",
    "right_minus_left_median_ms", "right_minus_left_p95_ms", "right_faster_pairs",
    "right_faster_role",
)


def number(value):
    return "—" if value is None or value == "" else f"{float(value):.5f}"


def count_text(value):
    return "—" if value is None or value == "" else str(value)


def blank_row():
    return {field: "" for field in FIELDS}


def cross_rows(scenario, comparison, key, counts, same_version):
    section = same_version.get(key, {})
    rows = []
    for box_count in counts:
        item = section.get(str(box_count))
        if item is None:
            continue
        for metric_name, label in METRICS:
            metric = item["metrics"][metric_name]
            paired = metric["paired_difference"]
            left = item.get("left", {})
            right = item.get("right", {})
            left_images = left.get("images", item.get("images", ""))
            right_images = right.get("images", item.get("images", ""))
            row = blank_row()
            row.update({
                "scenario": scenario,
                "effective_box_count": box_count,
                "metric": label,
                "comparison": comparison,
                "pairing": item.get(
                    "pairing", "旧版同图同轮，按实际裁剪数配对"
                    if "旧版按实际裁剪数" in scenario else "同图同轮，按有效框数配对"),
                "images": item.get("images", ""),
                "pairs": paired["samples"],
                "sequential_images": left_images,
                "batch_images": right_images,
                "classification_calls": "",
                "locator_forwards": "",
                "sequential_classification_calls": left.get("classification_calls", ""),
                "batch_classification_calls": right.get("classification_calls", ""),
                "sequential_locator_forwards": left.get("locator_forwards", ""),
                "batch_locator_forwards": right.get("locator_forwards", ""),
                "sequential_median_ms": metric["left"].get("median"),
                "sequential_p95_ms": metric["left"].get("p95"),
                "batch_median_ms": metric["right"].get("median"),
                "batch_p95_ms": metric["right"].get("p95"),
                "batch_minus_sequential_median_ms": paired["median"],
                "batch_faster_pairs": paired["right_faster_pairs"],
                "comparison_status": "paired",
                "note": ("旧版按实际裁剪数分组，分类次数另列；差值为 batch 减 sequential"
                         if "旧版按实际裁剪数" in scenario else
                         "有效框数按 signature 统计，分类次数另列；差值为 batch 减 sequential"),
                "left_variant": item.get("left_variant", "new_sequential"),
                "right_variant": item.get("right_variant", "new_batch"),
                "left_repeat_index": item.get("left_repeat_index", ""),
                "right_repeat_index": item.get("right_repeat_index", ""),
                "left_images": left_images,
                "right_images": right_images,
                "left_requests": left.get("requests", item.get("left_samples", "")),
                "right_requests": right.get("requests", item.get("right_samples", "")),
                "left_classification_calls": left.get("classification_calls", ""),
                "right_classification_calls": right.get("classification_calls", ""),
                "left_locator_forwards": left.get("locator_forwards", ""),
                "right_locator_forwards": right.get("locator_forwards", ""),
                "left_candidate_cache_hits": left.get("candidate_cache_hits", ""),
                "right_candidate_cache_hits": right.get("candidate_cache_hits", ""),
                "left_median_ms": metric["left"].get("median"),
                "left_p95_ms": metric["left"].get("p95"),
                "right_median_ms": metric["right"].get("median"),
                "right_p95_ms": metric["right"].get("p95"),
                "right_minus_left_median_ms": paired["median"],
                "right_minus_left_p95_ms": paired.get("p95"),
                "right_faster_pairs": paired["right_faster_pairs"],
                "right_faster_role": "batch",
            })
            rows.append(row)
    return rows


def occurrence_rows(same_version):
    rows = []
    all_boxes = same_version.get("repeated_image_by_repeat_index", {})
    by_boxes = same_version.get("repeated_image_by_repeat_index_and_effective_boxes", {})
    for repeat_index in (0, 1):
        repeat_key = f"repeat_{repeat_index}"
        groups = [("全部", all_boxes.get(repeat_key, {}))]
        groups.extend((box_count, by_boxes.get(str(box_count), {}).get(repeat_key, {}))
                      for box_count in (0, 1))
        for box_count, variants in groups:
            for variant, item in variants.items():
                for metric_name, label in METRICS:
                    metric = item.get(metric_name, {})
                    row = blank_row()
                    row.update({
                        "scenario": "同图立即重复，各次单独统计",
                        "effective_box_count": box_count,
                        "metric": label,
                        "variant": variant,
                        "comparison": "per_occurrence",
                        "repeat_index": repeat_index,
                        "images": item["images"],
                        "classification_calls": item["classification_calls"],
                        "locator_forwards": item["locator_forwards"],
                        "candidate_cache_hits": item.get("candidate_cache_hits", 0),
                        "variant_median_ms": metric.get("median"),
                        "variant_p95_ms": metric.get("p95"),
                        "comparison_status": "not_paired",
                        "note": "各次独立统计；全部为两种有效框数合计，不与单列分组相加",
                        "left_requests": item["requests"],
                        "left_classification_calls": item["classification_calls"],
                        "left_locator_forwards": item["locator_forwards"],
                        "left_candidate_cache_hits": item.get("candidate_cache_hits", 0),
                    })
                    rows.append(row)
    return rows


def same_submit_rows(same_version):
    rows = []
    sections = same_version.get(
        "repeated_image_same_submit_second_minus_first_by_effective_boxes", {})
    for variant, by_boxes in sections.items():
        for box_count in (0, 1):
            item = by_boxes.get(str(box_count))
            if item is None:
                continue
            for metric_name, label in METRICS:
                metric = item["metrics"][metric_name]
                paired = metric["paired_difference"]
                left = item["left"]
                right = item["right"]
                row = blank_row()
                row.update({
                    "scenario": "同图立即重复，同方式第二次减首次",
                    "effective_box_count": box_count,
                    "metric": label,
                    "comparison": "within_submit_second_minus_first",
                    "pairing": item["pairing"],
                    "images": item["images"],
                    "pairs": paired["samples"],
                    "comparison_status": "paired",
                    "note": "同图同轮同提交方式；差值为第二次减首次，负数表示第二次更快",
                    "left_variant": variant,
                    "right_variant": variant,
                    "left_repeat_index": 0,
                    "right_repeat_index": 1,
                    "left_images": left["images"],
                    "right_images": right["images"],
                    "left_requests": left["requests"],
                    "right_requests": right["requests"],
                    "left_classification_calls": left["classification_calls"],
                    "right_classification_calls": right["classification_calls"],
                    "left_locator_forwards": left["locator_forwards"],
                    "right_locator_forwards": right["locator_forwards"],
                    "left_candidate_cache_hits": left.get("candidate_cache_hits", 0),
                    "right_candidate_cache_hits": right.get("candidate_cache_hits", 0),
                    "left_median_ms": metric["left"].get("median"),
                    "left_p95_ms": metric["left"].get("p95"),
                    "right_median_ms": metric["right"].get("median"),
                    "right_p95_ms": metric["right"].get("p95"),
                    "right_minus_left_median_ms": paired["median"],
                    "right_minus_left_p95_ms": paired.get("p95"),
                    "right_faster_pairs": paired["right_faster_pairs"],
                    "right_faster_role": "immediate second request",
                })
                rows.append(row)
    return rows


def keyword_rows(same_version):
    rows = []
    keyword = same_version.get("after_keyword")
    if not keyword:
        return rows
    for variant, item in keyword.get("variants", {}).items():
        for metric_name, label in METRICS:
            metric = item.get(metric_name, {})
            row = blank_row()
            row.update({
                "scenario": "关键词切换（单列，不比较）",
                "effective_box_count": item["selected_box_count"] // item["requests"]
                if item["requests"] else "",
                "metric": label,
                "variant": variant,
                "comparison": "not_comparable",
                "images": item["images"],
                "classification_calls": item["classification_calls"],
                "locator_forwards": item["locator_forwards"],
                "candidate_cache_hits": item.get("candidate_cache_hits", 0),
                "variant_median_ms": metric["median"],
                "variant_p95_ms": metric["p95"],
                "comparison_status": "not_comparable",
                "note": keyword["reason"],
                "left_requests": item["requests"],
                "left_classification_calls": item["classification_calls"],
                "left_locator_forwards": item["locator_forwards"],
                "left_candidate_cache_hits": item.get("candidate_cache_hits", 0),
            })
            if variant == "new_sequential":
                row.update({
                    "sequential_images": item["images"],
                    "sequential_median_ms": metric["median"],
                    "sequential_p95_ms": metric["p95"],
                })
            elif variant == "new_batch":
                row.update({
                    "batch_images": item["images"],
                    "batch_median_ms": metric["median"],
                    "batch_p95_ms": metric["p95"],
                })
            rows.append(row)
    return rows


def build_rows(analysis):
    same_version = analysis["same_version"]
    rows = []
    multi_key = "multi_object_by_effective_boxes"
    multi_counts = (0, 1, 2, 3)
    multi_scenario = "多框，跨方式（batch 减 sequential）"
    if multi_key not in same_version and "multi_object_by_actual_crops" in same_version:
        multi_key = "multi_object_by_actual_crops"
        multi_counts = (1, 2, 3)
        multi_scenario = "多框，跨方式（旧版按实际裁剪数）"
    rows.extend(cross_rows(multi_scenario, "cross_submit", multi_key, multi_counts, same_version))
    rows.extend(cross_rows(
        "连续不同图，单框设置，跨方式（batch 减 sequential）", "cross_submit",
        "different_images_single_object_by_effective_boxes", (0, 1), same_version))
    for repeat_index in (0, 1):
        repeat_rows = cross_rows(
            f"同图立即重复，第{repeat_index + 1}次，跨方式（batch 减 sequential）",
            "cross_submit_same_repeat",
            "repeated_image_cross_submit_by_repeat_index_and_effective_boxes",
            (0, 1), {**same_version,
                     "repeated_image_cross_submit_by_repeat_index_and_effective_boxes":
                         same_version.get(
                             "repeated_image_cross_submit_by_repeat_index_and_effective_boxes", {})
                         .get(f"repeat_{repeat_index}", {})})
        for row in repeat_rows:
            row["repeat_index"] = repeat_index
            row["left_repeat_index"] = repeat_index
            row["right_repeat_index"] = repeat_index
        rows.extend(repeat_rows)
    rows.extend(occurrence_rows(same_version))
    rows.extend(same_submit_rows(same_version))
    rows.extend(cross_rows(
        "同图立即重复，跨方式（首次与第二次合并，旧字段）", "cross_submit_pooled_repeats",
        "repeated_image_immediate_repeat_by_effective_boxes", (0, 1), same_version))
    rows.extend(keyword_rows(same_version))
    return rows


def add_cross_table(lines, rows):
    group_label = "实际裁剪数" if "旧版按实际裁剪数" in rows[0]["scenario"] else "有效框数"
    lines.extend([
        f"| {group_label} | 口径 | 图片数 逐次/批量 | 配对数 | 逐次分类/定位/候选命中 | 批量分类/定位/候选命中 | 逐次中位/P95 | 批量中位/P95 | 配对差值中位/P95 | 批量更快 |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in rows:
        left_hits = row["left_candidate_cache_hits"]
        right_hits = row["right_candidate_cache_hits"]
        lines.append(
            f"| {row['effective_box_count']} | {row['metric']} | "
            f"{count_text(row['sequential_images'])}/{count_text(row['batch_images'])} | {row['pairs']} | "
            f"{count_text(row['sequential_classification_calls'])}/{count_text(row['sequential_locator_forwards'])}/{count_text(left_hits)} | "
            f"{count_text(row['batch_classification_calls'])}/{count_text(row['batch_locator_forwards'])}/{count_text(right_hits)} | "
            f"{number(row['sequential_median_ms'])}/{number(row['sequential_p95_ms'])} | "
            f"{number(row['batch_median_ms'])}/{number(row['batch_p95_ms'])} | "
            f"{number(row['right_minus_left_median_ms'])}/{number(row['right_minus_left_p95_ms'])} | "
            f"{row['batch_faster_pairs']}/{row['pairs']} |"
        )


def render_markdown(analysis, rows):
    lines = [
        "# 同版本性能汇总",
        "",
        f"数据来源：{Path(analysis.get('source', 'paired_analysis.json')).name}。中位、P95 和差值单位均为 ms。",
        "新版有效框数从 signature 的 selected_box_pixels 统计；旧版 multi_object_by_actual_crops 按实际裁剪数分组，表头单独注明。classification_calls 单独列出，不用于分组。",
        "跨方式表只比较 batch 减 sequential；同方式表只比较同图同轮第二次减首次。两类差值没有混用。",
        "配对数按图片、轮次、提交方式和有效框数核对；负差值表示右侧请求更快。",
    ]
    sections = []
    for row in rows:
        if row["scenario"] not in sections:
            sections.append(row["scenario"])
    for scenario in sections:
        selected = [row for row in rows if row["scenario"] == scenario]
        lines.extend(["", f"## {scenario}", ""])
        if scenario == "同图立即重复，各次单独统计":
            lines.extend([
                "各次独立统计，不做配对。分类/定位/候选命中均为该次请求合计；全部行为两种有效框数合计。",
                "",
                "| 有效框数 | 次数 | 方式 | 口径 | 图片数 | 请求数 | 分类次数 | 定位次数 | 候选命中 | 中位/P95 |",
                "|---:|---:|---|---|---:|---:|---:|---:|---:|---:|",
            ])
            for row in selected:
                lines.append(
                    f"| {row['effective_box_count']} | 第{row['repeat_index'] + 1}次 | {row['variant']} | "
                    f"{row['metric']} | {row['images']} | {row['left_requests']} | "
                    f"{row['classification_calls']} | {row['locator_forwards']} | "
                    f"{row['candidate_cache_hits']} | "
                    f"{number(row['variant_median_ms'])}/{number(row['variant_p95_ms'])} |"
                )
        elif scenario == "同图立即重复，同方式第二次减首次":
            lines.extend([
                "两侧提交方式相同，按同图同轮配对；差值为第二次减首次，负数表示第二次更快。",
                "",
                "| 方式 | 有效框数 | 口径 | 图片数 首次/第二次 | 配对数 | 首次分类/定位/候选命中 | 第二次分类/定位/候选命中 | 首次中位/P95 | 第二次中位/P95 | 配对差值中位/P95 | 第二次更快 |",
                "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ])
            for row in selected:
                lines.append(
                    f"| {row['left_variant']} | {row['effective_box_count']} | {row['metric']} | "
                    f"{row['left_images']}/{row['right_images']} | {row['pairs']} | "
                    f"{row['left_classification_calls']}/{row['left_locator_forwards']}/{row['left_candidate_cache_hits']} | "
                    f"{row['right_classification_calls']}/{row['right_locator_forwards']}/{row['right_candidate_cache_hits']} | "
                    f"{number(row['left_median_ms'])}/{number(row['left_p95_ms'])} | "
                    f"{number(row['right_median_ms'])}/{number(row['right_p95_ms'])} | "
                    f"{number(row['right_minus_left_median_ms'])}/{number(row['right_minus_left_p95_ms'])} | "
                    f"{row['right_faster_pairs']}/{row['pairs']} |"
                )
        elif scenario == "关键词切换（单列，不比较）":
            lines.extend([
                "sequential 是关键词后的第一张图，batch 在同一块板上紧随 sequential，起点不同，不进入跨方式切换耗时比较。",
                "",
                "| 有效框数 | 口径 | 方式 | 图片数 | 分类次数 | 定位次数 | 候选命中 | 中位/P95 |",
                "|---:|---|---|---:|---:|---:|---:|---:|",
            ])
            for row in selected:
                lines.append(
                    f"| {row['effective_box_count']} | {row['metric']} | {row['variant']} | "
                    f"{row['images']} | {row['classification_calls']} | {row['locator_forwards']} | "
                    f"{row['candidate_cache_hits']} | "
                    f"{number(row['variant_median_ms'])}/{number(row['variant_p95_ms'])} |"
                )
        else:
            add_cross_table(lines, selected)
    return "\n".join(lines) + "\n"


def write_summaries(out, analysis):
    out = Path(out)
    rows = build_rows(analysis)
    with (out / "性能汇总.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    markdown = render_markdown(analysis, rows)
    (out / "性能汇总.md").write_text(markdown, encoding="utf-8")
    return markdown


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True,
                        help="directory containing paired_analysis.json")
    args = parser.parse_args()
    out = args.out.resolve()
    analysis = json.loads((out / "paired_analysis.json").read_text(encoding="utf-8"))
    print(write_summaries(out, analysis), end="")


if __name__ == "__main__":
    main()
