from __future__ import annotations

import csv
from pathlib import Path

PROJECT = Path(r"D:\Desktop\全国RISC-V高水平创新及应用大赛-高校赛道\01_项目源库_整合版")
OUT = PROJECT / "03_实验与结果/results/bench/night_road_next10/day13_independent_sequences"


def read(name):
    with (OUT / name).open(encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write(name, rows, fields):
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    frozen = read("evaluation_manifest.csv")
    frozen_keys = {(row["source"], row["official_sequence_id"], row["frame_number"]) for row in frozen}
    sampled = []
    for filename, source in [("bdd_selected_frames.csv", "BDD100K MOT 2020"), ("visdrone_selected_frames.csv", "VisDrone2019 MOT")]:
        for row in read(filename):
            key = (source, row["official_sequence_id"], row["frame_number"])
            if source == "BDD100K MOT 2020":
                if row["official_completely_empty"] == "True" or row["official_no_vehicle"] == "True":
                    status = "no_vehicle"
                    confidence = "high"
                    reason = "夜间道路原图未见车辆"
                    if row["official_sequence_id"] == "b255cd6c-0bdf0ac7" and row["frame_number"] == "8":
                        confidence = "medium"
                        reason = "夜间雪路，远处灯点未见可辨识车辆；保留中等置信度"
                    if row["official_sequence_id"] == "02da8a10-630b1157" and row["frame_number"] == "155":
                        status = "pending"
                        confidence = "low"
                        reason = "官方无车辆标注，但原图远处有不能排除为车辆的小目标"
                else:
                    status = "vehicle"
                    confidence = "high"
                    reason = "夜间道路，官方车辆框与原图对应"
            else:
                status = "vehicle"
                confidence = "high"
                reason = "序列末段已入夜，道路和官方车辆框可见"
            sampled.append({
                "source": source, "official_sequence_id": row["official_sequence_id"], "frame_number": row["frame_number"],
                "visual_night": "yes", "visual_road": "yes", "visual_vehicle_status": status,
                "review_confidence": confidence, "review_reason": reason,
                "included_in_freeze": "yes" if key in frozen_keys else "no",
                "local_image_path": row["local_image_path"], "image_url": row["image_url"],
            })
    write("sampled_review.csv", sampled, list(sampled[0]))
    decisions = read("review_decisions.csv")
    for row in decisions:
        if row["source"] == "BDD100K MOT 2020" and row["official_sequence_id"] == "b255cd6c-0bdf0ac7" and row["frame_number"] == "8":
            row["review_confidence"] = "medium"
            row["review_reason"] = "夜间雪路，远处灯点未见可辨识车辆；保留中等置信度"
    write("review_decisions.csv", decisions, list(decisions[0]))
    print({"sampled": len(sampled), "frozen": len(frozen), "pending_samples": sum(row["visual_vehicle_status"] == "pending" for row in sampled)})


if __name__ == "__main__":
    main()
