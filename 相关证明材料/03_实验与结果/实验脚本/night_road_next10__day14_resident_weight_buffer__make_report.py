#!/usr/bin/env python3
"""Collect acceptance results without publishing formal directories."""
import argparse
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
EXPECTED12 = ["23", "53", "-26", "-53", "-52", "-71", "-72", "-56", "33", "37"]
EXPECTED10 = ["54", "48", "-33", "-38", "-46", "-57", "-63", "-54", "38", "5"]


def read_csv(name):
    path = HERE / name
    return list(csv.DictReader(path.open(encoding="utf-8"))) if path.is_file() else []


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-incomplete", action="store_true")
    args = parser.parse_args()
    layout = json.loads((HERE / "layout_verification.json").read_text(encoding="utf-8"))
    layout10 = json.loads((HERE / "layout_verification_current10.json").read_text(encoding="utf-8"))
    sim = json.loads((HERE / "simulation.json").read_text(encoding="utf-8"))
    sim10 = json.loads((HERE / "simulation_current10.json").read_text(encoding="utf-8"))
    build = json.loads((HERE / "build.json").read_text(encoding="utf-8"))
    encoding = json.loads((HERE / "encoding_summary.json").read_text(encoding="utf-8"))
    lint = json.loads((HERE / "lint_candidate.json").read_text(encoding="utf-8"))
    lint_production = json.loads((HERE / "lint_production.json").read_text(encoding="utf-8"))
    board_path = HERE / "board_run_summary.json"
    board_summary = json.loads(board_path.read_text(encoding="utf-8")) if board_path.is_file() else {"runs": 0, "errors": [{"error": "not run"}]}
    board = read_csv("board_runs.csv")
    old = next((row for row in board if row["arm"] == "old"), None)
    initial_formal = next((row for row in board if row["phase"] == "initial" and row["arm"] == "formal"), None)
    initial_resident = next((row for row in board if row["phase"] == "initial" and row["arm"] == "resident"), None)

    def scores(row):
        return [row.get(f"score{i}", "") for i in range(10)] if row else []

    def finals(row):
        return [row.get(f"final{i}", "") for i in range(10)] if row else []

    def find(arm, name):
        return next((row for row in board if row["arm"] == arm and row["name"] == name), None)

    paired = [(find("formal", f"image10_original_{i}"), find("resident", f"image10_original_{i}")) for i in range(3)]
    targets = build.get("targets", {})
    checks = {
        "layout_current12": layout["all_passed"],
        "layout_current10": layout10["all_passed"],
        "simulation_current12": sim["all_passed"],
        "simulation_current10": sim10["all_passed"],
        "encoding_20_of_20": encoding["combined"]["coverage"] == "20/20" and encoding["combined"]["all_agree"],
        "lint_no_errors": all(item["returncode"] == 0 for item in lint.values()) and
            all(item["returncode"] == 0 for item in lint_production.values()),
        "vivado_three_targets": set(targets) == {"resident", "independent", "current10_resident"} and
            all(item["status"] == "built" for item in targets.values()),
        "timing_33ns": bool(targets) and all(item["wns_ns"] >= 0 and item["whs_ns"] >= 0 and
            item["clock_period_ns"] == 33.0 for item in targets.values()),
        "bitstream_scope_separated":
            [item["base"] for item in targets.get("resident", {}).get("ranges", [])] == ["0x80002F3C", "0x8000384C"] and
            [item["base"] for item in targets.get("independent", {}).get("ranges", [])] == ["0x800075EC"] and
            [item["base"] for item in targets.get("current10_resident", {}).get("ranges", [])] == ["0x80002BAC", "0x800034BC"],
        "board_no_errors": board_summary.get("runs", 0) > 0 and not board_summary.get("errors"),
        "old_resident_sample_recorded": old is not None,
        "fixed_resident_matches_independent": initial_resident is not None and scores(initial_resident) == EXPECTED12,
        "formal_resident_scores_equal": all(a is not None and b is not None and scores(a) == scores(b) and
            finals(a) == finals(b) for a, b in paired),
        "conv2_gain_1728": initial_formal is not None and initial_resident is not None and
            int(initial_formal["layer1"]) - int(initial_resident["layer1"]) == 1728,
        "whole_image_gain_1728": initial_formal is not None and initial_resident is not None and
            int(initial_formal["image_cycles"]) - int(initial_resident["image_cycles"]) == 1728,
        "four_modes_present": all(find("resident", name) is not None for name in
            ("image8_fast", "image8_balanced", "image10_accurate", "image10_accurate_balanced")),
        "normal_resident_image_entry": find("formal", "image8_single") is not None,
        "ten_by_ten_image": find("resident", "image10_accurate") is not None,
        "writable_image": find("resident", "image10_zero") is not None and scores(find("resident", "image10_zero")) != EXPECTED12,
        "writable_keyword": find("resident", "keyword_changed") is not None and
            [find("resident", "keyword_changed")[f"score{i}"] for i in range(12)] !=
            [find("resident", "keyword_zero")[f"score{i}"] for i in range(12)],
        "mirror_triggered": find("resident", "mirror_trigger") is not None and find("resident", "mirror_trigger")["inference_count"] == "2",
        "mirror_not_triggered": find("resident", "mirror_disabled") is not None and find("resident", "mirror_disabled")["inference_count"] == "1",
        "firmware_reload": find("resident", "image10_reload_0") is not None and find("resident", "keyword_after_reload") is not None and
            scores(find("resident", "image10_reload_0")) == EXPECTED12 and
            finals(find("resident", "image10_reload_0")) == finals(initial_resident),
        "image_image10_switch": find("resident", "image10_after_switch") is not None and find("resident", "image_after_switch") is not None,
        "image_keyword_switch": find("resident", "keyword_after_image") is not None and
            find("resident", "image_after_keyword") is not None and
            scores(find("resident", "image_after_keyword")) == EXPECTED12 and
            finals(find("resident", "image_after_keyword")) == finals(initial_resident),
        "independent_board_scores": find("independent", "independent_image10_0") is not None and
            scores(find("independent", "independent_image10_0")) == EXPECTED12,
        "independent_board_conv2_17395": find("independent", "independent_image10_0") is not None and
            find("independent", "independent_image10_0")["layer1"] == "17395",
        "independent_board_formal_candidate_equal": find("current12_independent_formal", "independent_formal_image10_0") is not None and
            scores(find("current12_independent_formal", "independent_formal_image10_0")) == EXPECTED12 and
            finals(find("current12_independent_formal", "independent_formal_image10_0")) ==
            finals(find("independent", "independent_image10_0")),
        "independent_board_conv2_gain_1728": find("current12_independent_formal", "independent_formal_image10_0") is not None and
            find("independent", "independent_image10_0") is not None and
            int(find("current12_independent_formal", "independent_formal_image10_0")["layer1"]) -
            int(find("independent", "independent_image10_0")["layer1"]) == 1728,
        "current10_independent_board_scores": find("current10_independent_formal", "current10_independent_image10") is not None and
            scores(find("current10_independent_formal", "current10_independent_image10")) == EXPECTED10,
        "current10_resident_board_scores": find("current10_resident", "current10_resident_image10_0") is not None and
            scores(find("current10_resident", "current10_resident_image10_0")) == EXPECTED10 and
            finals(find("current10_resident", "current10_resident_image10_0")) ==
            finals(find("current10_independent_formal", "current10_independent_image10")),
        "current10_resident_conv2_gain_576": find("current10_resident_formal", "current10_resident_formal_image10_0") is not None and
            find("current10_resident", "current10_resident_image10_0") is not None and
            int(find("current10_resident_formal", "current10_resident_formal_image10_0")["layer1"]) -
            int(find("current10_resident", "current10_resident_image10_0")["layer1"]) == 576 and
            finals(find("current10_resident_formal", "current10_resident_formal_image10_0")) ==
            finals(find("current10_resident", "current10_resident_image10_0")),
    }
    status = "CANDIDATE_READY_FOR_ROOT_PUBLICATION" if all(checks.values()) else "KEEP_CANDIDATE_NOT_PUBLISHED"
    summary = {
        "status": status, "all_passed": all(checks.values()), "checks": checks,
        "layout": {
            "independent_current12_address": f"0x{layout['independent']['address']:08X}",
            "independent_current12_qualifying_reads": layout["independent_qualifying_reads"],
            "resident_current12_image10_address": f"0x{layout['resident_image10']['address']:08X}",
            "resident_current12_image8_address": f"0x{layout['resident_image8']['address']:08X}",
            "resident_current12_qualifying_reads_each": 576,
            "independent_current10_address": f"0x{layout10['independent']['address']:08X}",
            "independent_current10_qualifying_reads": layout10["independent_qualifying_reads"],
            "resident_current10_image10_address": f"0x{layout10['resident_image10']['address']:08X}",
            "resident_current10_image8_address": f"0x{layout10['resident_image8']['address']:08X}",
            "resident_current10_qualifying_reads_each": 576,
            "resident_current12_sha256": layout["resident_sha256"],
            "resident_current10_sha256": layout10["resident_sha256"],
            "old_resident_sha256": layout["old_resident_sha256"],
        },
        "cycles": {
            "independent_current12": {"conv2_formal": 19123, "conv2_candidate": 17395, "whole_formal": 36504, "whole_candidate": 34776,
                                      "hits": 432, "misses": 144},
            "resident_current12": {"conv2_formal": 19135, "conv2_candidate": 17407, "whole_formal": 36514, "whole_candidate": 34786,
                                   "hits": 432, "misses": 144},
            "resident_current10": {"conv2_formal": 10577, "conv2_candidate": 10001, "whole_formal": 21879, "whole_candidate": 21303,
                                   "hits": 144, "misses": 144},
        },
        "board_runs": board_summary.get("runs", 0), "board_errors": board_summary.get("errors", []),
        "old_resident_observation": {"scores": scores(old), "conv2": old.get("layer1") if old else None,
                                     "whole": old.get("image_cycles") if old else None,
                                     "matches_independent": scores(old) == EXPECTED12 if old else False},
        "board_cycles": {
            "resident_formal": {"conv2": initial_formal.get("layer1") if initial_formal else None,
                                "whole": initial_formal.get("image_cycles") if initial_formal else None},
            "resident_candidate": {"conv2": initial_resident.get("layer1") if initial_resident else None,
                                   "whole": initial_resident.get("image_cycles") if initial_resident else None},
            "independent_formal": {"conv2": find("current12_independent_formal", "independent_formal_image10_0").get("layer1")
                                   if find("current12_independent_formal", "independent_formal_image10_0") else None},
            "independent_candidate": {"conv2": find("independent", "independent_image10_0").get("layer1")
                                      if find("independent", "independent_image10_0") else None},
            "current10_independent_formal": {"conv2": find("current10_independent_formal", "current10_independent_image10").get("layer1")
                                             if find("current10_independent_formal", "current10_independent_image10") else None},
            "current10_resident_formal": {"conv2": find("current10_resident_formal", "current10_resident_formal_image10_0").get("layer1")
                                          if find("current10_resident_formal", "current10_resident_formal_image10_0") else None},
            "current10_resident_candidate": {"conv2": find("current10_resident", "current10_resident_image10_0").get("layer1")
                                             if find("current10_resident", "current10_resident_image10_0") else None},
        },
        "encoding": encoding["combined"], "lint": lint, "lint_production": lint_production,
        "vivado": build,
        "decision": "Candidate passed; root may publish the three separate overlays listed below." if all(checks.values())
                    else "Do not publish. Keep candidate and resolve failed checks.",
        "suggested_formal_directories": [
            "03_实验与结果/results/pynq_z2/image_night12_wbuf36_resident_30mhz",
            "03_实验与结果/results/pynq_z2/image_night12_wbuf36_independent_30mhz",
            "03_实验与结果/results/pynq_z2/image10_wbuf36_resident_30mhz",
        ],
    }
    (HERE / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if not summary["all_passed"] and not args.allow_incomplete:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
