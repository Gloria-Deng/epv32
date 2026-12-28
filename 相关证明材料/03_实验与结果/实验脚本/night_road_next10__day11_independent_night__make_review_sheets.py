#!/usr/bin/env python3
"""Make labelled contact sheets for manual review of BDD night candidates."""
import argparse
import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--columns", type=int, default=3)
    parser.add_argument("--rows", type=int, default=4)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with args.csv.open(encoding="utf-8-sig", newline="") as stream:
        records = list(csv.DictReader(stream))
    font_path = Path("C:/Windows/Fonts/arial.ttf")
    font = ImageFont.truetype(str(font_path), 18) if font_path.exists() else ImageFont.load_default()
    tile_width, tile_height, label_height = 384, 216, 34
    per_sheet = args.columns * args.rows
    for sheet_index, start in enumerate(range(0, len(records), per_sheet), 1):
        part = records[start:start + per_sheet]
        sheet = Image.new("RGB", (tile_width * args.columns, (tile_height + label_height) * args.rows), "white")
        draw = ImageDraw.Draw(sheet)
        for index, row in enumerate(part):
            path = Path(row["image_path"])
            if not path.is_file():
                continue
            with Image.open(path) as image:
                image = image.convert("RGB")
                image.thumbnail((tile_width, tile_height))
                x = (index % args.columns) * tile_width
                y = (index // args.columns) * (tile_height + label_height)
                sheet.paste(image, (x, y))
            draw.text((x + 6, y + tile_height + 5), f"{start + index + 1:02d} {row['photo']}", fill="black", font=font)
        target = args.out / f"sheet_{sheet_index:02d}.png"
        sheet.save(target)
        print(target)


if __name__ == "__main__":
    main()
