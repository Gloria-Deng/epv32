#!/usr/bin/env python3
"""Compare day-13 board receipts using the formal values measured in this run."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
SCORE_KEYS = [f"score_{index}" for index in range(10)]
FIRST_SCORE_KEYS = [f"first_score_{index}" for index in range(10)]
METRICS = ("conv1_cycles", "conv2_cycles", "pool_fc_cycles", "cycles")


def read_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def values(rows: list[dict], key: str) -> list:
    return [row[key] for row in rows]


def numeric(rows: list[dict], key: str) -> list[int]:
    return [int(row[key]) for row in rows]


def unique(rows: list[dict], key: str) -> list:
    return list(dict.fromkeys(row[key] for row in rows))


def main() -> None:
    path = HERE / "board_runs.csv"
    rows = read_rows(path) if path.is_file() else []
    errors = json.loads((HERE / "board_errors.json").read_text(encoding="utf-8")) if (HERE / "board_errors.json").is_file() else []
    phases = list(dict.fromkeys(row["phase"] for row in rows))
    phase_summary = {}
    comparison_rows = []
    for phase in phases:
        part = [row for row in rows if row["phase"] == phase]
        item = {
            "runs": len(part), "arm": part[0]["arm"],
            "clock_mhz": unique(part, "clock_mhz"),
            "predictions": unique(part, "prediction"),
            "score_vectors": [[int(row[key]) for key in SCORE_KEYS] for row in part],
            "scores": list(map(int, (part[0][key] for key in SCORE_KEYS))),
            "first_scores": list(map(int, (part[0][key] for key in FIRST_SCORE_KEYS))),
            "inference_counts": unique(part, "inference_count"),
            "mirror_cycles": unique(part, "mirror_cycles"),
        }
        for key in METRICS:
            observed = numeric(part, key)
            item[key] = {"values": observed, "min": min(observed), "max": max(observed), "median": median(observed)}
        phase_summary[phase] = item
        comparison_rows.append({
            "phase": phase, "arm": item["arm"], "runs": len(part),
            "clock_mhz": ",".join(item["clock_mhz"]),
            "prediction": ",".join(item["predictions"]),
            "conv1_cycles": item["conv1_cycles"]["median"],
            "conv2_cycles": item["conv2_cycles"]["median"],
            "pool_fc_cycles": item["pool_fc_cycles"]["median"],
            "layer_sum_cycles": median(numeric(part, "layer_sum_cycles")),
            "cycles": item["cycles"]["median"],
            "conv2_min": item["conv2_cycles"]["min"], "conv2_max": item["conv2_cycles"]["max"],
            "cycles_min": item["cycles"]["min"], "cycles_max": item["cycles"]["max"],
            **{key: item["scores"][index] for index, key in enumerate(SCORE_KEYS)},
        })
    formal = [row for row in rows if row["phase"] == "formal_initial"]
    candidate = [row for row in rows if row["phase"] == "candidate_initial"]
    checks = {
        "no_board_errors": not errors,
        "formal_runs_present": len(formal) >= 1,
        "candidate_at_least_10_runs": len(candidate) >= 10,
        "candidate_reset_reload_runs_present": any(row["phase"] == "candidate_after_bit_reload" for row in rows),
        "candidate_firmware_switch_runs_present": any(row["phase"] == "candidate_after_firmware_switch" for row in rows),
        "candidate_second_reload_runs_present": any(row["phase"] == "candidate_after_second_bit_reload" for row in rows),
        "formal_return_runs_present": any(row["phase"] == "formal_return" for row in rows),
    }
    comparison = None
    if formal and candidate:
        formal_scores = [list(map(int, (row[key] for key in SCORE_KEYS))) for row in formal]
        candidate_scores = [list(map(int, (row[key] for key in SCORE_KEYS))) for row in candidate]
        all_scores = formal_scores + candidate_scores + [[int(row[key]) for key in SCORE_KEYS] for row in rows]
        all_first_scores = [[int(row[key]) for key in FIRST_SCORE_KEYS] for row in rows]
        formal_cycles = {key: median(numeric(formal, key)) for key in METRICS}
        candidate_cycles = {key: median(numeric(candidate, key)) for key in METRICS}
        formal_matches_archive = formal_cycles["conv2_cycles"] == 19123 and formal_cycles["cycles"] == 36504
        delta = {key: candidate_cycles[key] - formal_cycles[key] for key in METRICS}
        absolute_expected = {
            "conv2_cycles": candidate_cycles["conv2_cycles"] == 17395,
            "cycles": candidate_cycles["cycles"] == 34776,
        }
        checks.update({
            "all_score_vectors_equal": all(vector == all_scores[0] for vector in all_scores),
            "all_first_score_vectors_equal": all(vector == all_first_scores[0] for vector in all_first_scores),
            "all_inference_counts_one": all(row["inference_count"] == "1" for row in rows),
            "all_mirror_cycles_zero": all(row["mirror_cycles"] == "0" for row in rows),
            "all_predictions_equal": len(unique(rows, "prediction")) == 1,
            "all_clocks_equal": len(unique(rows, "clock_mhz")) == 1,
            "formal_runs_stable": all(len(unique(formal, key)) == 1 for key in METRICS),
            "candidate_runs_stable": all(len(unique(candidate, key)) == 1 for key in METRICS),
            "conv1_unchanged": delta["conv1_cycles"] == 0,
            "pool_fc_unchanged": delta["pool_fc_cycles"] == 0,
            "cycle_delta_matches_day12": delta["conv2_cycles"] == -1728 and delta["cycles"] == -1728,
            "candidate_absolute_expected_or_formal_offset": all(absolute_expected.values()) if formal_matches_archive
                else delta["conv2_cycles"] == -1728 and delta["cycles"] == -1728,
        })
        comparison = {
            "formal_matches_archived_cycles": formal_matches_archive,
            "comparison_basis": "this_run_formal_measurement",
            "archived_formal": {"conv2_cycles": 19123, "cycles": 36504},
            "day12_candidate_simulation": {"conv2_cycles": 17395, "cycles": 34776},
            "formal_measured": formal_cycles, "candidate_measured": candidate_cycles,
            "candidate_minus_formal": delta,
            "candidate_absolute_matches_17395_34776": absolute_expected,
            "formal_scores": formal_scores[0], "candidate_scores": candidate_scores[0],
            "formal_first_scores": [int(formal[0][key]) for key in FIRST_SCORE_KEYS],
            "candidate_first_scores": [int(candidate[0][key]) for key in FIRST_SCORE_KEYS],
            "score_differences": sum(a != b for a, b in zip(formal_scores[0], candidate_scores[0], strict=True)),
            "clock_mhz": unique(rows, "clock_mhz"),
        }
    with (HERE / "phase_summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(comparison_rows[0]) if comparison_rows else ["phase"])
        writer.writeheader()
        writer.writerows(comparison_rows)
    result = {
        "status": "pass" if all(checks.values()) else "fail",
        "checks": checks, "errors": errors, "comparison": comparison,
        "phases": phase_summary,
        "candidate_recommendation": (
            "建议采纳进入正式集成；正式替换前保留原37,100B固件并复测复位与重复加载。"
            if all(checks.values()) else
            "暂不建议正式替换；先解决本轮板端失败项或补齐复位、切换和重载检查。"
        ),
    }
    (HERE / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "checks": checks, "comparison": comparison,
                      "candidate_recommendation": result["candidate_recommendation"]}, ensure_ascii=False, indent=2))
    if result["status"] != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
