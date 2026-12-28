#!/usr/bin/env python3
"""Check the saved normal-entry board logs and labelled CSV outputs."""
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONFIGS = {
    "current12_resident": {"size": 12, "resident": True, "correct": 26, "ordinary_cycles": 34784},
    "current12_independent": {"size": 12, "resident": False, "correct": 26, "ordinary_cycles": 34774},
    "current10_resident": {"size": 10, "resident": True, "correct": 25, "ordinary_cycles": 21295},
}


def json_lines(path):
    result = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("{"):
            result.append(json.loads(line))
    return result


def main():
    checks, configs = {}, {}
    for name, expected in CONFIGS.items():
        csv_path = HERE / f"board_{name}.csv"
        log_path = HERE / f"board_{name}.log"
        with csv_path.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        text = log_path.read_text(encoding="utf-8", errors="replace")
        replies = json_lines(log_path)
        ordinary = next(row for row in replies if row.get("input") == "deer_test26.png")
        correct = sum(int(row["label"]) == int(row["final_prediction"]) for row in rows)
        checks[f"{name}_32_rows"] = len(rows) == 32
        checks[f"{name}_single_pass"] = all(int(row["inference_count"]) == 1 for row in rows)
        checks[f"{name}_correct"] = correct == expected["correct"]
        checks[f"{name}_ordinary"] = (ordinary["model"] == "image10" and ordinary["passes"] == 1
                                       and ordinary["cycles"] == expected["ordinary_cycles"])
        checks[f"{name}_selection_logged"] = (f"input_size={expected['size']}" in text
                                               and f"prefer_resident={expected['resident']}" in text)
        checks[f"{name}_reference_verified"] = ("Accuracy" in text
                                                and "Traceback" not in text
                                                and "RuntimeError" not in text
                                                and "firmware and integer reference differ" not in text)
        configs[name] = {"rows": len(rows), "correct": correct, "ordinary": ordinary,
                         "mean_cycles": sum(int(row["image_cycles"]) for row in rows) / len(rows)}
    road_replies = json_lines(HERE / "board_road_keyword.log")
    road = next(row for row in road_replies if row.get("road_status") == "car")
    keyword = next(row for row in road_replies if row.get("model") == "kws")
    checks["road_single_located"] = road["road_located"] and road["road_reported_vehicle"]
    checks["keyword_switch"] = keyword["model"] == "kws" and len(keyword["scores"]) == 12
    multi_replies = json_lines(HERE / "board_road_max3.log")
    objects = [row for row in multi_replies if "object_index" in row]
    aggregate = next(row for row in multi_replies if "classification_calls" in row)
    checks["road_max_three"] = len(objects) == 3 and aggregate["classification_calls"] == 3
    checks["road_max_three_single_pass"] = all(row["passes"] == 1 for row in objects)
    result = {"all_passed": all(checks.values()), "checks": checks, "configs": configs,
              "road_keyword": {"road": road, "keyword": keyword},
              "road_max_three": {"objects": objects, "aggregate": aggregate}}
    (HERE / "board_validation_summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
