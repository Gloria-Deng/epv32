from __future__ import annotations

import csv
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

PROJECT = Path(r"D:\Desktop\全国RISC-V高水平创新及应用大赛-高校赛道\01_项目源库_整合版")
OUT = PROJECT / "03_实验与结果/results/bench/night_road_next10/day13_independent_sequences"
DATA = Path(r"E:\codexproject\day13_data")


def main():
    rows = list(csv.DictReader((OUT / "visdrone_selected_frames.csv").open(encoding="utf-8-sig")))
    thumb_w, thumb_h = 480, 270
    sheet = Image.new("RGB", (thumb_w * 2, (thumb_h + 34) * ((len(rows) + 1) // 2)), "white")
    draw = ImageDraw.Draw(sheet)
    for index, row in enumerate(rows):
        image = Image.open(row["local_image_path"]).convert("RGB")
        image.thumbnail((thumb_w, thumb_h))
        x = (index % 2) * thumb_w
        y = (index // 2) * (thumb_h + 34)
        sheet.paste(image, (x, y))
        text = f"{row['official_sequence_id']} frame={row['frame_number']} car={row['car_count']} truck={row['truck_count']}"
        draw.text((x + 4, y + thumb_h + 8), text, fill="black")
    sheet.save(OUT / "review_visdrone_night_positive.jpg", quality=92)
    print(OUT / "review_visdrone_night_positive.jpg")


if __name__ == "__main__":
    main()
