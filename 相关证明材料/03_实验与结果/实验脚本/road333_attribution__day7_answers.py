#!/usr/bin/env python3
"""Merge localization and three-view classification into the 333-target answer table."""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
CLASS_NAMES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def as_int(value):
    return int(value)


def groups(rows):
    yield "total", "all", rows
    for source in ("mio", "traffic"):
        yield "source", source, [r for r in rows if r["source"] == source]
    for label, name in ((1, "automobile"), (9, "truck")):
        yield "class", name, [r for r in rows if r["label"] == label]
    for source in ("mio", "traffic"):
        for label, name in ((1, "automobile"), (9, "truck")):
            yield "source_class", f"{source}_{name}", [r for r in rows if r["source"] == source and r["label"] == label]


def category_counts(rows, category):
    return sum(category(r) for r in rows)


def main():
    index = {r["road_target_id"]: r for r in read_csv(OUT / "road333_index.csv")}
    day3 = {r["road_target_id"]: r for r in read_csv(OUT / "day3_targets.csv")}
    day5 = defaultdict(dict)
    for row in read_csv(OUT / "day5_views.csv"):
        day5[row["road_target_id"]][row["view"]] = row
    frames = read_csv(OUT / "day3_frames.csv")
    all_annotations = read_csv(OUT / "day3_all_annotations.csv")
    annotations_by_frame = defaultdict(list)
    for row in all_annotations:
        annotations_by_frame[int(row["frame_number"])].append(row)

    rows = []
    for target_id in sorted(index):
        base, loc, views = index[target_id], day3[target_id], day5[target_id]
        assert set(views) == {"archived", "manual", "auto"}
        best_annotation = max(annotations_by_frame[int(loc["frame_number"])],
                              key=lambda r: (float(r["chosen_iou"]), r["annotation_id"]))
        old_selected, geometric_selected = as_int(loc["old_rule_matched"]), as_int(loc["geometric_matched"])
        manual_correct, auto_correct = as_int(views["manual"]["correct"]), as_int(views["auto"]["correct"])
        if not old_selected:
            table1_old = "not_selected"
        elif not auto_correct:
            table1_old = "selected_auto_wrong"
        else:
            table1_old = "selected_auto_correct"
        if not geometric_selected:
            table1_geometric = "not_selected"
        elif not auto_correct:
            table1_geometric = "selected_auto_wrong"
        else:
            table1_geometric = "selected_auto_correct"
        table2_old = ("selected_manual_correct" if old_selected else "not_selected_manual_correct") if manual_correct else \
                     ("selected_manual_wrong" if old_selected else "not_selected_manual_wrong")
        table2_geometric = ("selected_manual_correct" if geometric_selected else "not_selected_manual_correct") if manual_correct else \
                           ("selected_manual_wrong" if geometric_selected else "not_selected_manual_wrong")
        if manual_correct and auto_correct:
            table3 = "both_correct"
        elif manual_correct:
            table3 = "manual_only"
        elif auto_correct:
            table3 = "auto_only"
        else:
            table3 = "both_wrong"
        row = {
            "road_target_id": target_id, "npz_index": int(base["npz_index"]), "npz_id": base["npz_id"],
            "source": base["source"], "split": base["split"], "group": base["group"], "date": base["date"],
            "frame": base["frame"], "photo": base["photo"], "target": base["target"],
            "target_number": int(base["target_number"]), "frame_target_count": int(loc["frame_target_count"]),
            "label": int(base["label"]), "class_name": base["class_name"],
            "image_path": base["image_path"], "archive_member": base["archive_member"],
            "image_width": int(base["image_width"]), "image_height": int(base["image_height"]),
            "manual_left_px": float(base["manual_left"]), "manual_top_px": float(base["manual_top"]),
            "manual_width_px": float(base["manual_width"]), "manual_height_px": float(base["manual_height"]),
            "best_candidate_010_id": loc["best_candidate_010_id"],
            "best_candidate_010_confidence": float(loc["best_candidate_010_confidence"]),
            "best_candidate_010_iou": float(loc["best_candidate_010_iou"]),
            "best_candidate_020_id": loc["best_candidate_020_id"],
            "best_candidate_020_confidence": float(loc["best_candidate_020_confidence"]),
            "best_candidate_020_iou": float(loc["best_candidate_020_iou"]),
            "candidate_count": int(loc["candidate_count"]), "candidate_count_ge_020": int(loc["candidate_count_ge_020"]),
            "formal_iou": float(loc["formal_iou"]), "chosen_confidence": float(loc["chosen_confidence"]),
            "chosen_left_px": float(loc["chosen_left_px"]), "chosen_top_px": float(loc["chosen_top_px"]),
            "chosen_width_px": float(loc["chosen_width_px"]), "chosen_height_px": float(loc["chosen_height_px"]),
            "returned_full_image": int(loc["returned_full_image"]), "locator_found": int(loc["locator_found"]),
            "attribution": loc["attribution"], "reorder_only_candidate_possible": int(loc["reorder_only_candidate_possible"]),
            "old_rule_state": loc["old_rule_state"], "old_rule_selected": old_selected,
            "old_rule_best_target_id": loc["old_rule_best_target_id"],
            "geometric_selected": geometric_selected, "geometric_winner_id": loc["geometric_winner_id"],
            "match_rules_differ": int(old_selected != geometric_selected),
            "chosen_best_annotation_id": best_annotation["annotation_id"],
            "chosen_best_annotation_label": int(best_annotation["label"]),
            "chosen_best_annotation_iou": float(best_annotation["chosen_iou"]),
            "archived_prediction": int(views["archived"]["prediction"]), "archived_correct": int(views["archived"]["correct"]),
            "manual_prediction": int(views["manual"]["prediction"]), "manual_correct": manual_correct,
            "auto_prediction": int(views["auto"]["prediction"]), "auto_correct": auto_correct,
            "manual_predicted_class_name": views["manual"]["predicted_class_name"],
            "auto_predicted_class_name": views["auto"]["predicted_class_name"],
            "table1_old_rule": table1_old, "table1_geometric": table1_geometric,
            "table2_old_rule": table2_old, "table2_geometric": table2_geometric, "table3_manual_vs_auto": table3,
            "board_final_prediction": int(base["board_final_prediction"]),
            "board_correct": int(base["board_correct"]),
            "manual_int8_sha256": views["manual"]["int8_sha256"],
            "auto_int8_sha256": views["auto"]["int8_sha256"],
        }
        for name in CLASS_NAMES:
            row[f"manual_score_{name}"] = int(views["manual"][f"score_{name}"])
            row[f"auto_score_{name}"] = int(views["auto"][f"score_{name}"])
            row[f"archived_score_{name}"] = int(views["archived"][f"score_{name}"])
        rows.append(row)
    assert len(rows) == 333
    write_csv(OUT / "road333_answers.csv", rows)

    differences = []
    for row in rows:
        if not row["match_rules_differ"]:
            continue
        if row["old_rule_selected"] and not row["geometric_selected"]:
            explanation = (f"旧规则按最大重叠标注的类别判定本车；几何口径把唯一选框记给重叠更大或同重叠编号更小的"
                           f"{row['geometric_winner_id'] or '其它标注'}，本车未获唯一名额。")
        else:
            explanation = (f"旧规则因最大重叠标注类别为{row['chosen_best_annotation_label']}且类别条件未通过而未记本车；"
                           f"几何口径只按IoU>=0.50并优先最大重叠，把唯一选框记给本车。")
        differences.append({
            "road_target_id": row["road_target_id"], "npz_id": row["npz_id"], "source": row["source"],
            "frame": row["frame"], "photo": row["photo"], "label": row["label"],
            "old_rule_selected": row["old_rule_selected"], "geometric_selected": row["geometric_selected"],
            "formal_iou": row["formal_iou"], "old_rule_best_target_id": row["old_rule_best_target_id"],
            "geometric_winner_id": row["geometric_winner_id"],
            "chosen_best_annotation_id": row["chosen_best_annotation_id"],
            "chosen_best_annotation_iou": row["chosen_best_annotation_iou"], "explanation": explanation,
        })
    if differences:
        write_csv(OUT / "day7_match_differences.csv", differences)
    else:
        (OUT / "day7_match_differences.csv").write_text(
            "road_target_id,npz_id,source,frame,photo,label,old_rule_selected,geometric_selected,formal_iou,old_rule_best_target_id,geometric_winner_id,chosen_best_annotation_id,chosen_best_annotation_iou,explanation\n",
            encoding="utf-8")

    table_definitions = {
        "table1_selection_auto": (
            ("not_selected", lambda r, selected: not selected),
            ("selected_auto_wrong", lambda r, selected: selected and not r["auto_correct"]),
            ("selected_auto_correct", lambda r, selected: selected and r["auto_correct"]),
        ),
        "table2_selection_manual": (
            ("selected_manual_correct", lambda r, selected: selected and r["manual_correct"]),
            ("selected_manual_wrong", lambda r, selected: selected and not r["manual_correct"]),
            ("not_selected_manual_correct", lambda r, selected: not selected and r["manual_correct"]),
            ("not_selected_manual_wrong", lambda r, selected: not selected and not r["manual_correct"]),
        ),
    }
    for table_name, definitions in table_definitions.items():
        output = []
        for rule, selected_key in (("old_rule", "old_rule_selected"), ("geometric", "geometric_selected")):
            for group_type, group, subset in groups(rows):
                for category, predicate in definitions:
                    count = category_counts(subset, lambda r: predicate(r, bool(r[selected_key])))
                    output.append({"matching_rule": rule, "group_type": group_type, "group": group,
                                   "category": category, "count": count, "denominator": len(subset)})
        write_csv(OUT / f"day7_{table_name}.csv", output)

    table3_output = []
    for group_type, group, subset in groups(rows):
        for category in ("both_correct", "manual_only", "auto_only", "both_wrong"):
            count = category_counts(subset, lambda r: r["table3_manual_vs_auto"] == category)
            table3_output.append({"group_type": group_type, "group": group, "category": count and category or category,
                                  "count": count, "denominator": len(subset)})
    write_csv(OUT / "day7_table3_manual_vs_auto.csv", table3_output)

    error_rows = []
    for view in ("archived", "manual", "auto"):
        for group_type, group, subset in groups(rows):
            counts = Counter()
            for row in subset:
                truth, prediction = row["label"], row[f"{view}_prediction"]
                if prediction == truth:
                    counts["correct"] += 1
                elif truth == 1 and prediction == 9:
                    counts["car_as_truck"] += 1
                elif truth == 9 and prediction == 1:
                    counts["truck_as_car"] += 1
                else:
                    counts["vehicle_as_other8"] += 1
            for category in ("correct", "car_as_truck", "truck_as_car", "vehicle_as_other8"):
                error_rows.append({"view": view, "group_type": group_type, "group": group,
                                   "category": category, "count": counts[category], "denominator": len(subset)})
    write_csv(OUT / "day7_error_types.csv", error_rows)

    targets_by_frame = defaultdict(list)
    for row in rows:
        targets_by_frame[int(day3[row["road_target_id"]]["frame_number"])].append(row)
    frame_rows = []
    for frame in frames:
        frame_number = int(frame["frame_number"])
        subset = targets_by_frame[frame_number]
        good010 = [r for r in subset if r["best_candidate_010_iou"] >= .5]
        good020 = [r for r in subset if r["best_candidate_020_iou"] >= .5]
        old_selected = [r for r in subset if r["old_rule_selected"]]
        geometric_selected = [r for r in subset if r["geometric_selected"]]
        formal_overlaps = [r for r in subset if r["locator_found"] and r["formal_iou"] >= .5]
        limited = [r for r in good010 if r not in old_selected] if len(old_selected) == 1 else []
        overlap_pairs = 0
        for i, left in enumerate(subset):
            for right in subset[i + 1:]:
                ax0, ay0 = left["manual_left_px"], left["manual_top_px"]
                ax1, ay1 = ax0 + left["manual_width_px"], ay0 + left["manual_height_px"]
                bx0, by0 = right["manual_left_px"], right["manual_top_px"]
                bx1, by1 = bx0 + right["manual_width_px"], by0 + right["manual_height_px"]
                inter = max(0., min(ax1, bx1) - max(ax0, bx0)) * max(0., min(ay1, by1) - max(ay0, by0))
                union = left["manual_width_px"] * left["manual_height_px"] + right["manual_width_px"] * right["manual_height_px"] - inter
                overlap_pairs += int(union > 0 and inter / union >= .5)
        primary = min(subset, key=lambda r: r["target_number"])
        frame_rows.append({
            "frame_number": frame_number, "source": frame["source"], "frame": frame["frame"], "photo": frame["photo"],
            "target_count": len(subset), "primary_road_target_id": primary["road_target_id"],
            "primary_label": primary["label"], "forward_calls": int(frame["forward_calls"]),
            "candidate_count": int(frame["candidate_count"]), "candidate_count_ge_020": int(frame["candidate_count_ge_020"]),
            "locator_found": int(frame["locator_found"]), "returned_full_image": int(frame["returned_full_image"]),
            "targets_with_candidate_010": len(good010), "targets_with_candidate_020": len(good020),
            "candidate_good_target_ids": "|".join(r["road_target_id"] for r in good010),
            "old_rule_selected_count": len(old_selected), "geometric_selected_count": len(geometric_selected),
            "old_rule_selected_ids": "|".join(r["road_target_id"] for r in old_selected),
            "formal_box_overlap_target_count": len(formal_overlaps),
            "formal_box_overlap_target_ids": "|".join(r["road_target_id"] for r in formal_overlaps),
            "annotated_overlap_pairs_ge_050": overlap_pairs,
            "single_box_limited_target_count": len(limited),
            "single_box_limited_target_ids": "|".join(r["road_target_id"] for r in limited),
            "reorder_possible_target_count": sum(r["reorder_only_candidate_possible"] for r in subset),
            "any_old_rule_selected": int(bool(old_selected)),
            "any_geometric_selected": int(bool(geometric_selected)),
            "any_auto_correct": int(any(r["auto_correct"] for r in subset)),
            "any_old_rule_selected_and_auto_correct": int(any(r["old_rule_selected"] and r["auto_correct"] for r in subset)),
            "any_geometric_selected_and_auto_correct": int(any(r["geometric_selected"] and r["auto_correct"] for r in subset)),
        })
    write_csv(OUT / "day7_frames.csv", frame_rows)
    write_csv(OUT / "day7_multi_target_frames.csv", [r for r in frame_rows if r["target_count"] > 1])

    def total_category(filename, category, matching_rule=None):
        values = read_csv(OUT / filename)
        if matching_rule:
            values = [r for r in values if r["matching_rule"] == matching_rule]
        return next(int(r["count"]) for r in values if r["group_type"] == "total" and r["category"] == category)

    summary = {
        "targets": len(rows), "frames": len(frame_rows),
        "table1_old_rule": {name: total_category("day7_table1_selection_auto.csv", name, "old_rule")
                            for name in ("not_selected", "selected_auto_wrong", "selected_auto_correct")},
        "table1_geometric": {name: total_category("day7_table1_selection_auto.csv", name, "geometric")
                             for name in ("not_selected", "selected_auto_wrong", "selected_auto_correct")},
        "table2_old_rule": {name: total_category("day7_table2_selection_manual.csv", name, "old_rule")
                            for name in ("selected_manual_correct", "selected_manual_wrong", "not_selected_manual_correct", "not_selected_manual_wrong")},
        "table2_geometric": {name: total_category("day7_table2_selection_manual.csv", name, "geometric")
                             for name in ("selected_manual_correct", "selected_manual_wrong", "not_selected_manual_correct", "not_selected_manual_wrong")},
        "table3": {name: total_category("day7_table3_manual_vs_auto.csv", name)
                   for name in ("both_correct", "manual_only", "auto_only", "both_wrong")},
        "match_rule_differences": len(differences),
        "attribution": dict(Counter(r["attribution"] for r in rows)),
        "reorder_only_candidate_possible_targets": sum(r["reorder_only_candidate_possible"] for r in rows),
        "reorder_only_candidate_possible_frames": len({(r["source"], r["frame"], r["photo"]) for r in rows if r["reorder_only_candidate_possible"]}),
        "single_box_limited_targets": sum(r["single_box_limited_target_count"] for r in frame_rows),
        "single_box_limited_frames": sum(r["single_box_limited_target_count"] > 0 for r in frame_rows),
        "multi_target_frames": sum(r["target_count"] > 1 for r in frame_rows),
        "frames_formal_box_overlaps_multiple_targets": sum(r["formal_box_overlap_target_count"] > 1 for r in frame_rows),
        "frames_with_multiple_good_candidates": sum(r["targets_with_candidate_010"] > 1 for r in frame_rows),
        "structural_single_box_target_excess": len(rows) - len(frame_rows),
        "annotated_overlap_pairs_ge_050": sum(r["annotated_overlap_pairs_ge_050"] for r in frame_rows),
        "frames_with_annotated_overlap_pairs_ge_050": sum(r["annotated_overlap_pairs_ge_050"] > 0 for r in frame_rows),
        "unselected_manual_correct": sum(not r["old_rule_selected"] and r["manual_correct"] for r in rows),
        "selected_manual_correct": sum(r["old_rule_selected"] and r["manual_correct"] for r in rows),
        "selected_auto_correct": sum(r["old_rule_selected"] and r["auto_correct"] for r in rows),
        "geometric_selected_manual_correct": sum(r["geometric_selected"] and r["manual_correct"] for r in rows),
        "geometric_selected_auto_correct": sum(r["geometric_selected"] and r["auto_correct"] for r in rows),
        "frame_any_old_selected_and_auto_correct": sum(r["any_old_rule_selected_and_auto_correct"] for r in frame_rows),
        "frame_any_geometric_selected_and_auto_correct": sum(r["any_geometric_selected_and_auto_correct"] for r in frame_rows),
    }
    (OUT / "day7_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = ["# 第 7 天交叉表", "", "以下是送验版按整图宽高换算的历史结果。正式验收采用[按原图像素重算的结果](geometry_corrected/summary.json)。", ""]
    for title, filename, rule in (
        ("表一　选中本车与否 × 自动视图十分类", "day7_table1_selection_auto.csv", "old_rule"),
        ("表二　选中本车与否 × 人工框十分类", "day7_table2_selection_manual.csv", "old_rule"),
        ("表三　人工框与自动视图十分类", "day7_table3_manual_vs_auto.csv", None),
    ):
        values = read_csv(OUT / filename)
        if rule:
            values = [r for r in values if r["matching_rule"] == rule]
        lines += [f"## {title}", "", "| 分组 | " + " | ".join(dict.fromkeys(r["category"] for r in values)) + " | 合计 |",
                  "|---|" + "---:|" * (len(dict.fromkeys(r["category"] for r in values)) + 1)]
        for group_type, group, subset in groups(rows):
            selected = [r for r in values if r["group_type"] == group_type and r["group"] == group]
            counts = [int(r["count"]) for r in selected]
            lines.append(f"| {group} | " + " | ".join(map(str, counts)) + f" | {sum(counts)} |")
        lines.append("")
    lines += ["## 匹配口径差异", "", f"旧规则与几何口径选中结果不同的目标：{len(differences)}。逐车说明见 day7_match_differences.csv。", "",
              "## 未选中原因与单框限制", "",
              f"- 无合适候选：{summary['attribution'].get('no_suitable_candidate', 0)}。",
              f"- 有候选但正式入口回整图：{summary['attribution'].get('candidate_exists_but_full_image', 0)}。",
              f"- 有候选但选了另一框：{summary['attribution'].get('candidate_exists_but_other_box_selected', 0)}。",
              f"- 仅改选框次序可能有 0.20 以上合适候选的目标：{summary['reorder_only_candidate_possible_targets']}，涉及 {summary['reorder_only_candidate_possible_frames']} 帧。",
              f"- 已选中一辆后，受每帧单框输出限制而未覆盖的合适候选目标：{summary['single_box_limited_targets']}，涉及 {summary['single_box_limited_frames']} 帧。",
              f"- 多目标帧：{summary['multi_target_frames']}；正式框同时与多个本批目标 IoU>=0.50 的帧：{summary['frames_formal_box_overlaps_multiple_targets']}。",
              f"- 333 个目标分布在 241 帧，单框入口结构上最多覆盖 241 个，额外目标为 {summary['structural_single_box_target_excess']} 个；这不等于可挽回数。",
              f"- 同帧人工框互相 IoU>=0.50 的标注对：{summary['annotated_overlap_pairs_ge_050']}，涉及 {summary['frames_with_annotated_overlap_pairs_ge_050']} 帧。", ""]
    (OUT / "day7_tables.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
