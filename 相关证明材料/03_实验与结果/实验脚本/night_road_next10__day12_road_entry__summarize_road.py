#!/usr/bin/env python3
"""Generate the day-12 road table from per-frame and per-target evaluation files."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
COMBOS = ("oldloc_oldcls", "newloc_oldcls", "oldloc_newcls", "newloc_newcls")
NAMES = {"oldloc_oldcls": "正式定位＋正式分类", "newloc_oldcls": "修正定位＋正式分类",
         "oldloc_newcls": "正式定位＋道路分类", "newloc_newcls": "修正定位＋道路分类"}


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "combinations_road_head")
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    datasets = {name: read_csv(args.results / name / "frames.csv")
                for name in ("dev", "bdd_final", "dronevehicle", "uavdt")}
    targets = {name: read_csv(args.results / name / "targets.csv")
               for name in ("dev", "uavdt")}
    rows, missed_rows, false_positive_rows = [], [], []
    for combo in COMBOS:
        dev = [row for row in datasets["dev"] if row["combo"] == combo]
        dev_targets = [row for row in targets["dev"] if row["combo"] == combo]
        bdd = [row for row in datasets["bdd_final"] if row["combo"] == combo]
        drone = [row for row in datasets["dronevehicle"] if row["combo"] == combo]
        uavdt = [row for row in datasets["uavdt"] if row["combo"] == combo]
        uavdt_targets = [row for row in targets["uavdt"] if row["combo"] == combo]
        annotated_ids = {row["frame_id"] for row in dev_targets}
        annotated = [row for row in dev if row["frame_id"] in annotated_ids]
        item = {
            "combo": combo, "name": NAMES[combo],
            "dev_night_correct": sum(int(row["selected_and_correct"]) for row in dev_targets if row["source"] == "traffic"),
            "dev_mio_correct": sum(int(row["selected_and_correct"]) for row in dev_targets if row["source"] == "mio"),
            "dev_annotated_frames": len(annotated),
            "dev_legacy_reported_frames": sum(int(row["legacy_reported_vehicle"]) for row in annotated),
            "dev_reported_frames": sum(int(row["reported_vehicle"]) for row in annotated),
            "dev_missed_frames": sum(not int(row["reported_vehicle"]) for row in annotated),
            "dev_additional_missed_frames": sum(int(row["legacy_reported_vehicle"]) and not int(row["reported_vehicle"]) for row in annotated),
            "dev_unlocated_frames": sum(not int(row["locator_found"]) for row in annotated),
            "bdd_legacy_false_positive": sum(int(row["legacy_reported_vehicle"]) for row in bdd),
            "bdd_false_positive": sum(int(row["reported_vehicle"]) for row in bdd),
            "bdd_unlocated": sum(not int(row["locator_found"]) for row in bdd),
            "drone_legacy_false_positive": sum(int(row["legacy_reported_vehicle"]) for row in drone),
            "drone_false_positive": sum(int(row["reported_vehicle"]) for row in drone),
            "drone_unlocated": sum(not int(row["locator_found"]) for row in drone),
            "uavdt_correct": sum(int(row["selected_and_correct"]) for row in uavdt_targets),
            "uavdt_reported_frames": sum(int(row["reported_vehicle"]) for row in uavdt),
        }
        item["final_legacy_false_positive"] = item["bdd_legacy_false_positive"] + item["drone_legacy_false_positive"]
        item["final_false_positive"] = item["bdd_false_positive"] + item["drone_false_positive"]
        rows.append(item)
        for frame in annotated:
            if int(frame["reported_vehicle"]):
                continue
            frame_targets = [row for row in dev_targets if row["frame_id"] == frame["frame_id"]]
            missed_rows.append({
                "combo": combo, "frame_id": frame["frame_id"], "source": frame["source"],
                "group": frame["group"], "photo": frame["photo"], "locator_found": frame["locator_found"],
                "road_status": frame["road_status"], "prediction": frame["prediction"],
                "targets": ";".join(row["target_id"] for row in frame_targets),
                "selected_targets": ";".join(row["target_id"] for row in frame_targets if int(row["selected"])),
                "correct_targets": ";".join(row["target_id"] for row in frame_targets if int(row["selected_and_correct"])),
            })
        for source, source_rows in (("bdd", bdd), ("dronevehicle", drone)):
            for frame in source_rows:
                if int(frame["reported_vehicle"]):
                    false_positive_rows.append({"combo": combo, "source": source, "frame_id": frame["frame_id"],
                                                "group": frame["group"], "photo": frame["photo"],
                                                "road_status": frame["road_status"], "prediction": frame["prediction"]})
    write_csv(args.out / "road_metrics.csv", rows)
    write_csv(args.out / "missed_annotated_frames.csv", missed_rows)
    write_csv(args.out / "no_vehicle_reports.csv", false_positive_rows)
    result = {"rows": rows, "missed_annotated_frames": len(missed_rows),
              "checks": {
                  "formal_legacy_final_false_positive_16": rows[0]["final_legacy_false_positive"] == 16,
                  "candidate_legacy_final_false_positive_23": rows[3]["final_legacy_false_positive"] == 23,
                  "formal_located_final_false_positive_1": rows[0]["final_false_positive"] == 1,
                  "candidate_located_final_false_positive_4": rows[3]["final_false_positive"] == 4,
                  "formal_dev_additional_missed_4": rows[0]["dev_additional_missed_frames"] == 4,
                  "candidate_dev_additional_missed_4": rows[3]["dev_additional_missed_frames"] == 4,
              }}
    (args.out / "road_metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = ["# 第 12 天道路输出测量", "",
             "| 组合 | 夜间分对/74 | MIO分对/108 | 开发有车图报车/152 | 新口径少报 | 开发未定位 | BDD误报/15 | Drone误报/18 | 原口径误报/33 | 新口径误报/33 | UAVDT分对/50 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        lines.append(f"| {row['name']} | {row['dev_night_correct']} | {row['dev_mio_correct']} | "
                     f"{row['dev_reported_frames']} | {row['dev_additional_missed_frames']} | {row['dev_unlocated_frames']} | "
                     f"{row['bdd_false_positive']} | {row['drone_false_positive']} | "
                     f"{row['final_legacy_false_positive']} | {row['final_false_positive']} | {row['uavdt_correct']} |")
    lines += ["", "新口径要求有效框且十分类为汽车或卡车。原口径保留整图回退的报车，用于核对旧结果。",
              "逐张漏报见 [missed_annotated_frames.csv](missed_annotated_frames.csv)，无车图误报见 [no_vehicle_reports.csv](no_vehicle_reports.csv)。", ""]
    (args.out / "road_table.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not all(result["checks"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
