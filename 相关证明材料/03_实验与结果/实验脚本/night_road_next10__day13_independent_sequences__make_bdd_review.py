from __future__ import annotations

import csv
import json
import zipfile
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

PROJECT = Path(r"D:\Desktop\全国RISC-V高水平创新及应用大赛-高校赛道\01_项目源库_整合版")
OUT = PROJECT / "03_实验与结果/results/bench/night_road_next10/day13_independent_sequences"
DATA = Path(r"E:\codexproject\day13_data")
ZIP = DATA / "box_track_labels_trainval.zip"


def main():
    rows = list(csv.DictReader((OUT / "bdd_selected_frames.csv").open(encoding="utf-8-sig")))
    rows = [row for row in rows if row["download_ok"] == "True"]
    by_sequence = {}
    for row in rows:
        by_sequence.setdefault(row["official_sequence_id"], []).append(row)
    with zipfile.ZipFile(ZIP) as archive:
        for video_id, items in by_sequence.items():
            items.sort(key=lambda row: int(row["frame_number"]))
            member = items[0]["official_annotation_member"]
            frames = json.loads(archive.read(member))
            thumb_w, thumb_h = 400, 225
            sheet = Image.new("RGB", (thumb_w * 4, (thumb_h + 32) * 2), "white")
            draw = ImageDraw.Draw(sheet)
            for index, row in enumerate(items):
                image = Image.open(row["local_image_path"]).convert("RGB")
                scale_x, scale_y = thumb_w / image.width, thumb_h / image.height
                image = image.resize((thumb_w, thumb_h))
                frame_draw = ImageDraw.Draw(image)
                for label in frames[int(row["frame_number"])].get("labels", []):
                    if label.get("category") not in {"car", "truck", "bus", "train", "motor", "bike"}:
                        continue
                    box = label["box2d"]
                    color = "red" if label["category"] == "truck" else "blue"
                    frame_draw.rectangle(
                        (box["x1"] * scale_x, box["y1"] * scale_y, box["x2"] * scale_x, box["y2"] * scale_y),
                        outline=color,
                        width=2,
                    )
                x = (index % 4) * thumb_w
                y = (index // 4) * (thumb_h + 32)
                sheet.paste(image, (x, y))
                status = "EMPTY" if row["official_completely_empty"] == "True" else ("NO_VEHICLE" if row["official_no_vehicle"] == "True" else "VEHICLE")
                text = f"f={row['frame_number']} car={row['car_count']} truck={row['truck_count']} {status}"
                draw.text((x + 4, y + thumb_h + 8), text, fill="black")
            sheet.save(OUT / f"review_bdd_{video_id}.jpg", quality=92)
    print(len(by_sequence))


if __name__ == "__main__":
    main()
