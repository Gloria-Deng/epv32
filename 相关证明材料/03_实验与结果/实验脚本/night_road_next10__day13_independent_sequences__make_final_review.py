from __future__ import annotations

import collections
import csv
from pathlib import Path
from PIL import Image, ImageDraw

PROJECT = Path(r"D:\Desktop\全国RISC-V高水平创新及应用大赛-高校赛道\01_项目源库_整合版")
OUT = PROJECT / "03_实验与结果/results/bench/night_road_next10/day13_independent_sequences"


def main():
    manifest = list(csv.DictReader((OUT / "evaluation_manifest.csv").open(encoding="utf-8-sig")))
    annotations = collections.defaultdict(list)
    for row in csv.DictReader((OUT / "annotations.csv").open(encoding="utf-8-sig")):
        annotations[row["image_id"]].append(row)
    for status, filename, columns in [("no_vehicle", "review_final_bdd_no_vehicle.jpg", 2), ("vehicle", "review_final_vehicle.jpg", 4)]:
        rows = [row for row in manifest if row["vehicle_status"] == status]
        thumb_w, thumb_h = 480, 270
        rows_count = (len(rows) + columns - 1) // columns
        sheet = Image.new("RGB", (thumb_w * columns, (thumb_h + 34) * rows_count), "white")
        draw = ImageDraw.Draw(sheet)
        for index, row in enumerate(rows):
            image = Image.open(row["local_image_path"]).convert("RGB")
            sx, sy = thumb_w / image.width, thumb_h / image.height
            image = image.resize((thumb_w, thumb_h))
            image_draw = ImageDraw.Draw(image)
            for box in annotations[row["image_id"]]:
                color = "red" if box["evaluation_class"] == "truck" else "blue"
                image_draw.rectangle((float(box["x1"]) * sx, float(box["y1"]) * sy, float(box["x2"]) * sx, float(box["y2"]) * sy), outline=color, width=2)
            x = (index % columns) * thumb_w
            y = (index // columns) * (thumb_h + 34)
            sheet.paste(image, (x, y))
            text = f"{row['image_id']} {row['official_sequence_id']} f={row['frame_number']} car={row['car_count']} truck={row['truck_count']}"
            draw.text((x + 4, y + thumb_h + 8), text, fill="black")
        sheet.save(OUT / filename, quality=92)
        print(filename)


if __name__ == "__main__":
    main()
