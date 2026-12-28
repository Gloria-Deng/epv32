#!/usr/bin/env python3
"""Compare the three normal road CLI logs with the direct joint measurements."""
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
SAMPLES = ROOT / "03_实验与结果/results/bench/night_road_next10/day14_uav_samples"
EXPECTED_RESIDENT = {"old_night_independent": False, "new_night_independent": False, "new_night_resident": True}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def replies(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8", errors="replace").splitlines()
            if line.startswith("{")]


def main():
    frames = read_csv(SAMPLES / "frames.csv")
    name_to_id = {Path(row["local_image"]).name: row["image_id"] for row in frames}
    measured = {(row["config"], row["image_id"]): row for row in read_csv(HERE / "03_实验与结果/results/per_request.csv")
                if row["repeat"] == "0"}
    checks, configs = {}, {}
    for config, expected_resident in EXPECTED_RESIDENT.items():
        path = HERE / f"normal_entry_{config}.log"
        rows = replies(path)
        checks[f"{config}_12_replies"] = len(rows) == 12
        checks[f"{config}_loading"] = f"prefer_resident={expected_resident}" in path.read_text(
            encoding="utf-8", errors="replace")
        differences = []
        for row in rows:
            image_id = name_to_id[row["input"]]
            old = measured[(config, image_id)]
            scores = [int(old[f"score_{name}"]) for name in
                      ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")]
            box = row["road"]["selected_box_pixels"]
            same_box = (box is None and int(old["locator_found"]) == 0) or (
                box is not None and all(abs(float(box[index]) - float(old[key])) < 1e-6 for index, key in enumerate(
                    ("chosen_left", "chosen_top", "chosen_width", "chosen_height"))))
            if not (row["cycles"] == int(old["image_cycles"]) and row["scores"] == scores
                    and row["road_status"] == old["road_status"] and same_box):
                differences.append(image_id)
        checks[f"{config}_matches_joint"] = not differences
        configs[config] = {"replies": len(rows), "differences": differences,
                           "cycles": [row["cycles"] for row in rows]}
    result = {"all_passed": all(checks.values()), "checks": checks, "configs": configs}
    (HERE / "normal_entry_validation.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
