#!/usr/bin/env python3
"""Create labeled contact sheets for visual review of downloaded candidates."""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--columns", type=int, default=2)
    parser.add_argument("--rows", type=int, default=2)
    parser.add_argument("--panel-width", type=int, default=720)
    args = parser.parse_args()

    with args.manifest.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    per_sheet = args.columns * args.rows
    font = ImageFont.load_default(size=22)
    for sheet_index, start in enumerate(range(0, len(rows), per_sheet), 1):
        batch = rows[start : start + per_sheet]
        panel_height = args.panel_width * 712 // 840 + 42
        sheet = Image.new("RGB", (args.columns * args.panel_width, args.rows * panel_height), "white")
        draw = ImageDraw.Draw(sheet)
        for panel_index, row in enumerate(batch):
            image = Image.open(row["local_image"]).convert("RGB")
            image.thumbnail((args.panel_width, args.panel_width * 712 // 840))
            x = (panel_index % args.columns) * args.panel_width
            y = (panel_index // args.columns) * panel_height
            draw.text((x + 10, y + 8), f"{row['split']}/{row['file_id']}  official_boxes={row['annotation_count']}", fill="black", font=font)
            sheet.paste(image, (x, y + 36))
        path = args.out_dir / f"contact_{sheet_index:02d}.jpg"
        sheet.save(path, quality=92)
        print(path)


if __name__ == "__main__":
    main()
