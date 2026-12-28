#!/usr/bin/env python3
"""Build contact sheets from the saved crop review panels."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "03_实验与结果/results/bench/road333_tight_crop_20261206"))
from run_tight_crop import contact_sheet


def main():
    with (HERE / "review_selection.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    corrected = [row for row in rows if row["schema"] == "corrected"]
    contact_sheet([HERE / row["panel"] for row in corrected], HERE / "review" / "corrected_contact_sheet.jpg", columns=2)
    improved = [row for row in corrected if int(row["aspect_correct"]) and not int(row["exact_correct"])]
    regressed = [row for row in corrected if int(row["exact_correct"]) and not int(row["aspect_correct"])]
    if improved:
        contact_sheet([HERE / row["panel"] for row in improved], HERE / "review" / "aspect_improved.jpg", columns=2)
    if regressed:
        contact_sheet([HERE / row["panel"] for row in regressed], HERE / "review" / "aspect_regressed.jpg", columns=2)
    print(f"Wrote contact sheets for {len(corrected)} corrected panels")


if __name__ == "__main__":
    main()
