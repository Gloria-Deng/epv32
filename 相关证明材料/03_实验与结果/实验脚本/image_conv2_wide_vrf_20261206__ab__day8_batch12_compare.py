"""Compare the 12x12 board results using the same checks as the official 10x10 entry."""
from pathlib import Path

from day8_batch_compare import main

STUDY = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    raise SystemExit(main(STUDY.parent / "image_truck_diverse_20261205/board_baseline_all.csv",
                          STUDY / "board_batch_night12.csv", STUDY / "board_batch_night12_compare.txt"))
