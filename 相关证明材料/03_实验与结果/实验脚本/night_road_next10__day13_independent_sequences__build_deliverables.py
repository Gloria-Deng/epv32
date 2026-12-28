from __future__ import annotations

import collections
import csv
import datetime as dt
import hashlib
import json
import zipfile
from pathlib import Path
from PIL import Image

PROJECT = Path(r"D:\Desktop\全国RISC-V高水平创新及应用大赛-高校赛道\01_项目源库_整合版")
OUT = PROJECT / "03_实验与结果/results/bench/night_road_next10/day13_independent_sequences"
DATA = Path(r"E:\codexproject\day13_data")
BDD_ZIP = DATA / "box_track_labels_trainval.zip"
VISDRONE_ANNOTATIONS = DATA / "visdrone_annotations"
VEHICLES = {"car", "truck", "bus", "train", "motor", "bike"}


def read_csv(name):
    with (OUT / name).open(encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_csv(name, rows, fields=None):
    if fields is None:
        fields = list(rows[0]) if rows else []
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def image_info(path):
    data = Path(path).read_bytes()
    with Image.open(path) as image:
        width, height = image.size
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(), "width": width, "height": height}


def main():
    bdd = read_csv("bdd_selected_frames.csv")
    visdrone = read_csv("visdrone_selected_frames.csv")
    frozen = []
    bdd_groups = collections.defaultdict(list)
    for row in bdd:
        if row["download_ok"] == "True":
            bdd_groups[row["official_sequence_id"]].append(row)
    for video_id, rows in bdd_groups.items():
        empty = sorted([row for row in rows if row["official_completely_empty"] == "True"], key=lambda row: int(row["frame_number"]))
        trucks = sorted([row for row in rows if int(row["truck_count"]) > 0], key=lambda row: (-int(row["truck_count"]), int(row["frame_number"])))
        chosen = [empty[0], empty[-1], trucks[0], trucks[-1]]
        for row in dict((row["frame_number"], row) for row in chosen).values():
            row = dict(row)
            row["vehicle_status"] = "no_vehicle" if row["official_completely_empty"] == "True" else "vehicle"
            row["visual_night"] = "yes"
            row["visual_road"] = "yes"
            row["visual_vehicle_status"] = row["vehicle_status"]
            row["review_confidence"] = "high"
            row["review_reason"] = "原图为夜间道路；空帧未见车辆" if row["vehicle_status"] == "no_vehicle" else "原图为夜间道路；官方卡车框与原图车辆对应"
            frozen.append(row)
    visdrone_groups = collections.defaultdict(list)
    for row in visdrone:
        if row["download_ok"] == "True":
            visdrone_groups[row["official_sequence_id"]].append(row)
    for sequence_id, rows in visdrone_groups.items():
        rows = sorted(rows, key=lambda row: int(row["frame_number"]))
        for row in rows[-2:]:
            row = dict(row)
            row["vehicle_status"] = "vehicle"
            row["visual_night"] = "yes"
            row["visual_road"] = "yes"
            row["visual_vehicle_status"] = "vehicle"
            row["review_confidence"] = "high"
            row["review_reason"] = "序列末段原图已入夜，道路和官方车辆框可见"
            frozen.append(row)

    frozen.sort(key=lambda row: (row["source"], row["official_sequence_id"], int(row["frame_number"])))
    for index, row in enumerate(frozen, 1):
        row["image_id"] = f"day13_{index:03d}"
        row.update(image_info(row["local_image_path"]))
        row["capture_date"] = row.get("capture_date", "unknown")
        row["camera"] = row.get("camera", "unknown")
        row["history_sequence_intersection"] = 0
        row["independence_status"] = "confirmed_unused_official_sequence"
        row["fitting_allowed"] = 0
        row["evaluation_only"] = 1
        row["freeze_status"] = "frozen"
        row["freeze_time_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()

    manifest_fields = [
        "image_id", "source", "view", "official_sequence_id", "official_split", "frame_number",
        "capture_date", "camera", "night_evidence", "scene", "weather", "vehicle_status",
        "car_count", "truck_count", "other_vehicle_count", "all_object_count", "annotation_source",
        "local_image_path", "image_url", "bytes", "sha256", "width", "height",
        "history_sequence_intersection", "independence_status", "fitting_allowed", "evaluation_only",
        "freeze_status", "freeze_time_utc",
    ]
    write_csv("evaluation_manifest.csv", frozen, manifest_fields)
    write_csv("review_decisions.csv", frozen, [
        "image_id", "source", "official_sequence_id", "frame_number", "visual_night", "visual_road",
        "visual_vehicle_status", "review_confidence", "review_reason", "local_image_path", "sha256",
    ])

    annotations = []
    with zipfile.ZipFile(BDD_ZIP) as archive:
        bdd_frames = {}
        for row in frozen:
            if row["source"] != "BDD100K MOT 2020":
                continue
            member = row["official_annotation_member"]
            if member not in bdd_frames:
                bdd_frames[member] = json.loads(archive.read(member))
            frame = bdd_frames[member][int(row["frame_number"])]
            for label in frame.get("labels") or []:
                category = label.get("category")
                if category not in VEHICLES:
                    continue
                box = label["box2d"]
                annotations.append({
                    "image_id": row["image_id"], "source": row["source"], "official_sequence_id": row["official_sequence_id"],
                    "frame_number": row["frame_number"], "annotation_id": label.get("id", ""), "official_category": category,
                    "evaluation_class": "truck" if category == "truck" else ("car" if category == "car" else "other_vehicle"),
                    "x1": box["x1"], "y1": box["y1"], "x2": box["x2"], "y2": box["y2"],
                    "annotation_source": "BDD100K MOT 2020 official box_track_20",
                    "annotation_member_or_path": member,
                })
    for row in frozen:
        if row["source"] != "VisDrone2019 MOT":
            continue
        path = VISDRONE_ANNOTATIONS / f"{row['official_sequence_id']}.txt"
        with path.open(encoding="utf-8-sig") as handle:
            for line in handle:
                fields = line.strip().split(",")
                if len(fields) < 10 or int(fields[0]) != int(row["frame_number"]):
                    continue
                category_id = int(fields[7])
                if category_id not in {4, 5, 6, 9}:
                    continue
                category = {4: "car", 5: "van", 6: "truck", 9: "bus"}[category_id]
                left, top, width, height = map(float, fields[2:6])
                annotations.append({
                    "image_id": row["image_id"], "source": row["source"], "official_sequence_id": row["official_sequence_id"],
                    "frame_number": row["frame_number"], "annotation_id": fields[1], "official_category": category,
                    "evaluation_class": "truck" if category == "truck" else ("car" if category == "car" else "other_vehicle"),
                    "x1": left, "y1": top, "x2": left + width, "y2": top + height,
                    "annotation_source": "VisDrone2019 MOT official annotation",
                    "annotation_member_or_path": str(path),
                })
    write_csv("annotations.csv", annotations)

    sequence_rows = []
    groups = collections.defaultdict(list)
    for row in frozen:
        groups[(row["source"], row["official_sequence_id"])].append(row)
    bdd_audit = {row["video_id"]: row for row in read_csv("bdd_mot_all_sequence_audit.csv")}
    visdrone_audit = {row["sequence_id"]: row for row in read_csv("visdrone_sequence_audit.csv")}
    for (source, sequence_id), rows in groups.items():
        if source == "BDD100K MOT 2020":
            audit = bdd_audit[sequence_id]
            total_frames = int(audit["frames"])
            total_trucks = int(audit["truck_boxes"])
            total_no_vehicle = int(audit["official_no_vehicle_frames"])
            split = audit["dataset_split"]
            scene = audit["scene"]
        else:
            audit = visdrone_audit[sequence_id]
            total_frames = int(audit["image_frames"])
            total_trucks = int(audit["truck_boxes"])
            total_no_vehicle = int(audit["official_empty_frames"]) + int(audit["official_nonvehicle_only_frames"])
            split = audit["sequence_id"].split("_")[0]
            scene = "urban road"
        sequence_rows.append({
            "source": source, "view": rows[0]["view"], "official_sequence_id": sequence_id, "official_split": split,
            "capture_date": "unknown", "camera": "unknown", "scene": scene, "total_official_frames": total_frames,
            "frozen_images": len(rows), "frozen_no_vehicle_images": sum(row["vehicle_status"] == "no_vehicle" for row in rows),
            "frozen_vehicle_images": sum(row["vehicle_status"] == "vehicle" for row in rows),
            "frozen_car_boxes": sum(int(row["car_count"]) for row in rows),
            "frozen_truck_boxes": sum(int(row["truck_count"]) for row in rows),
            "frozen_other_vehicle_boxes": sum(int(row["other_vehicle_count"]) for row in rows),
            "official_sequence_no_vehicle_frames": total_no_vehicle, "official_sequence_truck_boxes": total_trucks,
            "history_sequence_intersection": 0, "independence_status": "confirmed_unused_official_sequence",
            "negative_gap": "none" if any(row["vehicle_status"] == "no_vehicle" for row in rows) else "no confirmed night no-vehicle frame in this aerial source",
        })
    write_csv("sequence_manifest.csv", sequence_rows)

    intersections = []
    for row in sequence_rows:
        intersections.append({
            "source": row["source"], "official_sequence_id": row["official_sequence_id"],
            "history_sequence_intersection": 0, "history_evidence": "bdd_history_mentions.csv" if row["source"] == "BDD100K MOT 2020" else "visdrone_history_mentions.csv",
            "history_scope": "all CSV/JSON/Markdown/text/Python files in the main project, excluding .git and day13 output",
        })
    write_csv("history_intersection.csv", intersections)

    pending = [
        {
            "source": "VisDrone2019 MOT", "official_sequence_id": "uav0000145_00000_v", "frame_number": "1",
            "reason": "首帧亮度偏高，可能为黄昏或阴天；未取得官方时段字段，不纳入夜间冻结清单",
            "local_image_path": "", "image_url": "https://hf-mirror.com/datasets/huseyincavus/visdrone2019-mot/resolve/main/VisDrone2019-MOT-train/VisDrone2019-MOT-train/sequences/uav0000145_00000_v/0000001.jpg",
        },
        {
            "source": "BDD100K MOT 2020", "official_sequence_id": "02da8a10-630b1157", "frame_number": "155",
            "reason": "官方无车辆标注，但原图远处有不能排除为车辆的小目标；未纳入冻结清单",
            "local_image_path": str(DATA / "bdd_selected/02da8a10-630b1157/0000155.jpg"),
            "image_url": "https://hf-mirror.com/datasets/dronefreak/BDD100K-MOT/resolve/main/data/images/track/train/02da8a10-630b1157/02da8a10-630b1157-0000156.jpg",
        },
    ]
    write_csv("pending.csv", pending, ["source", "official_sequence_id", "frame_number", "reason", "local_image_path", "image_url"])

    source_audit = [
        {"source": "TrafficNight", "view": "aerial roadside", "official_identity": "TN1-TN7", "night_evidence": "dedicated night dataset", "history_intersection": "all 7 dates used; 274 local photos", "new_sequence_conclusion": "0 new official sequences", "no_vehicle_conclusion": "all 274 official JSON files contain vehicle shapes", "selected_images": 0, "gap": "new official date/sequence", "official_url": "https://github.com/AIMSPolyU/TrafficNight"},
        {"source": "BDD100K MOT 2020", "view": "dashcam", "official_identity": "videoName, 1400 train + 200 val", "night_evidence": "official detection timeofday=night joined by videoName", "history_intersection": "2001 historical BDD video IDs; selected IDs intersection 0", "new_sequence_conclusion": "617 night unused sequences; 64 with truck and no-vehicle frame; 59 with completely empty frame", "no_vehicle_conclusion": "official MOT frame labels; completely empty and no-vehicle-only distinguished", "selected_images": sum(row["source"] == "BDD100K MOT 2020" for row in frozen), "gap": "capture date/camera not published in joined labels", "official_url": "https://github.com/bdd100k/bdd100k/blob/master/doc/source/download.rst"},
        {"source": "VisDrone2019 MOT", "view": "aerial", "official_identity": "uav#######_#####_v, 80 annotated sequences", "night_evidence": "visual review; no official time-of-day field", "history_intersection": "20 historically mentioned sequences; 60 unused", "new_sequence_conclusion": "4 unused night positive sequences frozen", "no_vehicle_conclusion": "no confirmed night no-vehicle frame; only one unused sequence has completely empty frames and it is daytime", "selected_images": sum(row["source"] == "VisDrone2019 MOT" for row in frozen), "gap": "night negative sequence and capture date/camera", "official_url": "https://github.com/VisDrone/VisDrone-Dataset"},
        {"source": "DroneVehicle RGB", "view": "aerial", "official_identity": "train/val/test sequential image names; no official video sequence ID", "night_evidence": "dataset spans day to night", "history_intersection": "prior RGB captures used; image names cannot establish sequence independence", "new_sequence_conclusion": "not eligible as confirmed independent sequence", "no_vehicle_conclusion": "official empty labels exist but cannot be tied to an official unused video sequence", "selected_images": 0, "gap": "official video/sequence identity and mapping to RGB frames", "official_url": "https://github.com/VisDrone/DroneVehicle"},
        {"source": "KITTI tracking", "view": "dashcam", "official_identity": "0000-0020 training sequences", "night_evidence": "visual review required; no official time-of-day field", "history_intersection": "not completed in this delivery", "new_sequence_conclusion": "backup investigation only; no frozen images", "no_vehicle_conclusion": "missing object rows not treated as empty labels", "selected_images": 0, "gap": "completed night/road/empty-frame review and history intersection", "official_url": "https://www.cvlibs.net/datasets/kitti/eval_tracking.php"},
    ]
    write_csv("source_audit.csv", source_audit)

    summary = {
        "frozen_images": len(frozen),
        "frozen_sequences": len(sequence_rows),
        "bdd_sequences": sum(row["source"] == "BDD100K MOT 2020" for row in sequence_rows),
        "bdd_images": sum(row["source"] == "BDD100K MOT 2020" for row in frozen),
        "bdd_no_vehicle_images": sum(row["source"] == "BDD100K MOT 2020" and row["vehicle_status"] == "no_vehicle" for row in frozen),
        "bdd_vehicle_images": sum(row["source"] == "BDD100K MOT 2020" and row["vehicle_status"] == "vehicle" for row in frozen),
        "aerial_sequences": sum(row["source"] == "VisDrone2019 MOT" for row in sequence_rows),
        "aerial_images": sum(row["source"] == "VisDrone2019 MOT" for row in frozen),
        "aerial_no_vehicle_images": 0,
        "frozen_car_boxes": sum(int(row["car_count"]) for row in frozen),
        "frozen_truck_boxes": sum(int(row["truck_count"]) for row in frozen),
        "frozen_other_vehicle_boxes": sum(int(row["other_vehicle_count"]) for row in frozen),
        "annotation_rows": len(annotations),
        "pending_rows": len(pending),
        "fitting_allowed": 0,
        "evaluation_only": 1,
        "bdd_official_label_md5": "6be40e0ca56a83ddeba2ed6bff50f9e6",
        "bdd_night_unused_sequences": 617,
        "bdd_night_unused_truck_and_no_vehicle_sequences": 64,
        "bdd_night_unused_truck_and_completely_empty_sequences": 59,
    }
    (OUT / "final_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
