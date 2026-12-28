#!/usr/bin/env python3
"""Verify the frozen day-13 sequence evaluation and board-validation artifacts."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
DAY = ROOT / "03_实验与结果/results/bench/night_road_next10"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, help="root containing bdd_selected and visdrone_selected")
    args = parser.parse_args()
    manifest = read_csv(DAY / "day13_independent_sequences/evaluation_manifest.csv")
    annotations = read_csv(DAY / "day13_independent_sequences/annotations.csv")
    per_image = read_csv(DAY / "day13_independent_sequences/evaluation/per_image.csv")
    per_target = read_csv(DAY / "day13_independent_sequences/evaluation/per_target.csv")
    board = json.loads((DAY / "day13_board_validation/summary.json").read_text(encoding="utf-8"))
    bitstream = DAY / "day13_board_validation/bitstream/epv32_pynq.bit"

    def image_path(row):
        if args.data_root is None:
            return Path(row["local_image_path"])
        folder = "bdd_selected" if row["source"] == "BDD100K MOT 2020" else "visdrone_selected"
        return args.data_root / folder / row["official_sequence_id"] / f"{int(row['frame_number']):07d}.jpg"

    checks = {
        "frozen_images_38": len(manifest) == 38,
        "unique_images": len({row["image_id"] for row in manifest}) == 38,
        "official_sequences_12": len({row["official_sequence_id"] for row in manifest}) == 12,
        "bdd_sequences_8": len({row["official_sequence_id"] for row in manifest if row["source"] == "BDD100K MOT 2020"}) == 8,
        "visdrone_sequences_4": len({row["official_sequence_id"] for row in manifest if row["source"] == "VisDrone2019 MOT"}) == 4,
        "annotations_156": len(annotations) == 156,
        "all_frozen": all(row["freeze_status"] == "frozen" for row in manifest),
        "fitting_disabled": all(int(row["fitting_allowed"]) == 0 for row in manifest),
        "history_intersection_zero": all(int(row["history_sequence_intersection"]) == 0 for row in manifest),
        "local_images_and_hashes_match": all(image_path(row).is_file()
                                              and sha(image_path(row)) == row["sha256"] for row in manifest),
        "per_image_152": len(per_image) == 152,
        "per_target_624": len(per_target) == 624,
        "board_checks_all_pass": all(board["checks"].values()),
        "board_no_errors": not board["errors"],
        "board_27_runs": sum(item["runs"] for item in board["phases"].values()) == 27,
        "candidate_bitstream_hash": sha(bitstream) == "3f58d57eb6e11dfed01fde46a89d85c6b5e08044aa27d20aa63727744f11dd11",
    }
    result = {"all_passed": all(checks.values()), "checks": checks,
              "images": len(manifest), "sequences": len({row["official_sequence_id"] for row in manifest}),
              "annotations": len(annotations), "board_runs": sum(item["runs"] for item in board["phases"].values())}
    (HERE / "verification.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
