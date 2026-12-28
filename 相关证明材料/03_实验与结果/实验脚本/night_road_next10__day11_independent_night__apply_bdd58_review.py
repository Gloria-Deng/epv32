#!/usr/bin/env python3
"""Apply the 58-image original and enhanced visual review to readable manifests."""
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent

REVIEWS = {
    "b3c21bae-260d0b00.jpg": ("confirmed_no_vehicle", "可见路面和路侧，未见车辆"),
    "b4715825-e1fbf174.jpg": ("confirmed_no_vehicle", "雨夜收费站前方，未见车辆"),
    "b4b99a3e-21dfc344.jpg": ("pending", "远处红色灯光不能确认是否为车辆"),
    "b4ef573f-a98f72d3.jpg": ("has_vehicle", "前方偏左可见一辆亮红色尾灯的汽车"),
    "b51daa04-f4e62d2f.jpg": ("pending", "高速远处有孤立灯光，不能确认是否为车辆"),
    "b5868878-8faf33a2.jpg": ("confirmed_no_vehicle", "夜间十字路口，未见车辆"),
    "b5a4b486-35c3edb4.jpg": ("excluded_not_night", "图像实际为白天或黄昏，与夜间元数据冲突"),
    "b5b8e198-b661f016.jpg": ("confirmed_no_vehicle", "夜间十字路口和路侧未见车辆"),
    "b5d8894a-d99dbb00.jpg": ("confirmed_no_vehicle", "增强视图可见雨夜道路，未见车辆"),
    "b5dd20c5-ed2da652.jpg": ("confirmed_no_vehicle", "夜间路口路面和路侧未见车辆"),
    "b61659ca-b9aded69.jpg": ("confirmed_no_vehicle", "夜间桥下道路未见车辆"),
    "b6658d33-adfea9cf.jpg": ("confirmed_no_vehicle", "增强视图可见夜间道路，未见车辆"),
    "b6aa41ba-768fdf21.jpg": ("confirmed_no_vehicle", "夜间桥下道路未见车辆"),
    "b7993af5-b544c0da.jpg": ("confirmed_no_vehicle", "夜间道路未见车辆"),
    "b8d26b85-e5941e4b.jpg": ("confirmed_no_vehicle", "夜间高速引道未见车辆"),
    "b9054a76-5266134b.jpg": ("confirmed_no_vehicle", "夜间道路和路侧未见车辆"),
    "b915526f-f22f5cc4.jpg": ("confirmed_no_vehicle", "夜间道路和路侧未见车辆"),
    "b9d42546-22bbbe03.jpg": ("pending", "远处灯光不能确认是否为对向车辆"),
    "b9fb5382-36e88642.jpg": ("confirmed_no_vehicle", "增强视图可见夜间道路，未见车辆"),
    "ba9f23d8-741fa7f7.jpg": ("confirmed_no_vehicle", "夜间住宅街道有行人，未见车辆"),
    "bab48a4e-2f184c90.jpg": ("confirmed_no_vehicle", "夜间住宅街道未见车辆"),
    "bb289fdb-4bc01501.jpg": ("confirmed_no_vehicle", "夜间城市道路未见车辆"),
    "bb52662e-0257c8b3.jpg": ("confirmed_no_vehicle", "夜间街口有行人，未见车辆"),
    "bb793416-9423221d.jpg": ("confirmed_no_vehicle", "增强视图可见夜间弯道，未见车辆"),
    "bb7be34b-0d28c0d9.jpg": ("confirmed_no_vehicle", "夜间城市道路未见车辆"),
    "bbbffbd6-e260a6c2.jpg": ("confirmed_no_vehicle", "雨夜商业街道未见车辆"),
    "bca3720a-d372b6ae.jpg": ("confirmed_no_vehicle", "夜间路口未见车辆"),
    "bcd9f474-c3a440b8.jpg": ("confirmed_no_vehicle", "夜间高速道路未见车辆"),
    "bd605431-86ad04a8.jpg": ("confirmed_no_vehicle", "增强视图可见夜间道路，未见车辆"),
    "bed07392-75beda90.jpg": ("confirmed_no_vehicle", "夜间路口未见车辆"),
    "bf482378-efc17f31.jpg": ("confirmed_no_vehicle", "夜间道路未见车辆"),
    "c0c33c60-bb2f7822.jpg": ("confirmed_no_vehicle", "夜间城市道路未见车辆"),
    "c0e701ee-42f7323e.jpg": ("confirmed_no_vehicle", "夜间道路未见车辆"),
    "c11fb0c4-16ba72ea.jpg": ("confirmed_no_vehicle", "夜间高速弯道未见车辆"),
    "c159a842-58ec61d9.jpg": ("confirmed_no_vehicle", "夜间高速道路未见车辆"),
    "c174b1bd-e90c56a2.jpg": ("confirmed_no_vehicle", "增强视图可见夜间弯道，未见车辆"),
    "c1924b4e-09f3abc2.jpg": ("confirmed_no_vehicle", "增强视图可辨认空旷道路，未见车辆"),
    "c1924b4e-cec324a7.jpg": ("confirmed_no_vehicle", "增强视图可辨认空旷道路，未见车辆"),
    "c1d49e85-c8f5e1a5.jpg": ("has_vehicle", "前方可见一辆亮红色尾灯的汽车"),
    "c213a6ff-1ee61516.jpg": ("confirmed_no_vehicle", "夜间城市路口未见车辆"),
    "c2ca6fc5-20262bf2.jpg": ("confirmed_no_vehicle", "夜间道路和路侧未见车辆"),
    "c31aa969-dd64b3b7.jpg": ("confirmed_no_vehicle", "夜间城市路口未见车辆"),
    "c38bdba6-9a4af57f.jpg": ("confirmed_no_vehicle", "夜间城市道路未见车辆"),
    "c3ac34e8-2701e034.jpg": ("has_vehicle", "路口中央偏左可见一辆开前灯的汽车"),
    "c4f723f1-5ba8f7ee.jpg": ("confirmed_no_vehicle", "夜间路口未见车辆"),
    "c55fef10-97ed70d9.jpg": ("pending", "画面很暗，不能排除照明外车辆"),
    "c560e52d-71c73e43.jpg": ("confirmed_no_vehicle", "增强视图可见夜间城市路口，未见车辆"),
    "c5895bc5-f14bcbec.jpg": ("confirmed_no_vehicle", "增强视图可见夜间道路，未见车辆"),
    "c5b7b466-eac86195.jpg": ("pending", "高速远处有孤立灯光，不能确认是否为车辆"),
    "c65d48bf-5b33d44d.jpg": ("confirmed_no_vehicle", "增强视图可见夜间路口，未见车辆"),
    "c6db6944-dd240a03.jpg": ("confirmed_no_vehicle", "增强视图可见夜间道路，未见车辆"),
    "c7569602-82b4e54f.jpg": ("confirmed_no_vehicle", "增强视图可见夜间弯道，未见车辆"),
    "c7640ee1-6c86d60f.jpg": ("confirmed_no_vehicle", "增强视图可见夜间路口，未见车辆"),
    "c7640ee1-8898b36d.jpg": ("confirmed_no_vehicle", "增强视图可见夜间道路，未见车辆"),
    "c776d10b-79dd4fee.jpg": ("confirmed_no_vehicle", "增强视图可见夜间道路，未见车辆"),
    "c8a5ddd2-3dae7adb.jpg": ("confirmed_no_vehicle", "增强视图可见夜间道路，未见车辆"),
    "c9fcc762-bf7c7c67.jpg": ("confirmed_no_vehicle", "增强视图可见夜间高速道路，未见车辆"),
    "ca6170df-a566823d.jpg": ("confirmed_no_vehicle", "增强视图可见夜间路口，未见车辆"),
}

BOXES = {
    "b4ef573f-a98f72d3.jpg": [("visual_car_001", "car", 588, 354, 100, 58)],
    "c1d49e85-c8f5e1a5.jpg": [("visual_car_001", "car", 595, 357, 60, 50)],
    "c3ac34e8-2701e034.jpg": [("visual_car_001", "car", 615, 385, 85, 50)],
}
ENHANCED = {
    "b51daa04-f4e62d2f.jpg", "b5d8894a-d99dbb00.jpg", "b6658d33-adfea9cf.jpg",
    "b9d42546-22bbbe03.jpg", "b9fb5382-36e88642.jpg", "bb793416-9423221d.jpg",
    "bd605431-86ad04a8.jpg", "c174b1bd-e90c56a2.jpg", "c1924b4e-09f3abc2.jpg",
    "c1924b4e-cec324a7.jpg", "c55fef10-97ed70d9.jpg", "c560e52d-71c73e43.jpg",
    "c5895bc5-f14bcbec.jpg", "c5b7b466-eac86195.jpg", "c65d48bf-5b33d44d.jpg",
    "c6db6944-dd240a03.jpg", "c7569602-82b4e54f.jpg", "c7640ee1-6c86d60f.jpg",
    "c7640ee1-8898b36d.jpg", "c776d10b-79dd4fee.jpg", "c8a5ddd2-3dae7adb.jpg",
    "c9fcc762-bf7c7c67.jpg", "ca6170df-a566823d.jpg",
}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows, fields=None):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    candidates = read_csv(HERE / "bdd_candidates_58.csv")
    confirmed_sequences = sorted({row["group"] for row in candidates
                                   if REVIEWS.get(row["photo"], ("pending",))[0] == "confirmed_no_vehicle"})
    roles = {sequence: ("train", "dev", "final_eval")[index % 3]
             for index, sequence in enumerate(confirmed_sequences)}
    images, annotations = [], []
    for row in candidates:
        photo = row["photo"]
        status, reason = REVIEWS.get(photo, ("pending", "尚未完成本轮逐图复核"))
        boxes = BOXES.get(photo, [])
        reviewed = status != "pending"
        if status == "pending":
            use = "excluded_pending"
        elif status == "has_vehicle":
            use = "excluded_has_vehicle"
        elif status == "excluded_not_night":
            use = "excluded_not_night"
        else:
            use = roles[row["group"]]
        images.append({
            "photo": photo, "sequence": row["group"], "source": "BDD100K val",
            "view": "dashcam", "date": "unknown", "camera": "front_dashcam_model_unknown",
            "scene": row["scene"], "timeofday": row["timeofday"],
            "width": row["width"], "height": row["height"], "bytes": row["bytes"], "sha256": row["sha256"],
            "image_path": row["image_path"], "source_object_count": row["source_object_count"],
            "source_vehicle_count": row["source_vehicle_count"],
            "cached_two_wheeler_or_other_labels": row["cached_two_wheeler_or_other_labels"],
            "explicit_car_count": sum(box[1] == "car" for box in boxes) if reviewed else "",
            "explicit_truck_count": sum(box[1] == "truck" for box in boxes) if reviewed else "",
            "vehicle_count": len(boxes) if reviewed else "", "review_status": status, "review_reason": reason,
            "label_source": ("original + enhanced gamma 0.32/autocontrast visual review 2026-12-07"
                             if photo in ENHANCED else "read_image per-image review 2026-12-07"),
            "split_use": use,
        })
        for annotation_id, category, left, top, width, height in boxes:
            annotations.append({
                "photo": photo, "annotation_id": annotation_id, "category": category,
                "left": left, "top": top, "width": width, "height": height,
                "source": "manual visual box from original JPEG", "final_class_id": 1 if category == "car" else 9 if category == "truck" else "",
            })
    write_csv(HERE / "images.csv", images)
    write_csv(HERE / "bdd_annotations.csv", annotations,
              ["photo", "annotation_id", "category", "left", "top", "width", "height", "source", "final_class_id"])
    write_csv(HERE / "bdd_visual_review.csv", images)
    print(f"images={len(images)} reviewed={len(REVIEWS)} has_vehicle={sum(r['review_status']=='has_vehicle' for r in images)} "
          f"confirmed_no_vehicle={sum(r['review_status']=='confirmed_no_vehicle' for r in images)} "
          f"pending={sum(r['review_status']=='pending' for r in images)} "
          f"excluded_not_night={sum(r['review_status']=='excluded_not_night' for r in images)} boxes={len(annotations)}")


if __name__ == "__main__":
    main()
