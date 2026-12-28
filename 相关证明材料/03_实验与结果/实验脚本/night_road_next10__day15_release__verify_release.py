#!/usr/bin/env python3
"""Cross-check the day-15 entry, scoring, board, build, data and report results."""
import argparse
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def bitstream_checks(build_path, board_path=None, strict_board=False):
    checks = {}
    details = {}
    if build_path.is_file():
        build = load(build_path)
        checks["bitstream_build_all_passed"] = build.get("all_checks_passed") is True
        checks["bitstream_three_built"] = all(build.get("targets", {}).get(target, {}).get("status") == "built"
                                               for target in ("resident", "independent", "current10_resident"))
        checks["bitstream_simulations_passed"] = all(
            build.get("simulations", {}).get(tier, {}).get("all_passed") is True
            for tier in ("current12", "current10"))
        details["build"] = str(build_path)
    else:
        checks.update(bitstream_build_all_passed=False, bitstream_three_built=False,
                      bitstream_simulations_passed=False)
    if board_path is not None:
        if board_path.is_file():
            board = load(board_path)
            targets = board.get("targets", {})
            checks["bitstream_board_all_passed"] = board.get("all_passed") is True
            if strict_board:
                checks["bitstream_board_96_compared"] = board.get("total_comparisons", len(targets) * 32) == 96 and all(
                    target.get("images") == 32 and not target.get("differences") and target.get("all_passed") is True
                    for target in targets.values()) and len(targets) == 3
                checks["bitstream_loaded_sha_matches_build"] = bool(targets) and all(
                    target.get("built_bit_sha256") and target.get("built_bit_sha256") == target.get("loaded_bit_sha256")
                    and build_path.is_file()
                    and target.get("built_bit_sha256") == load(build_path).get("targets", {}).get(name, {}).get("bit_sha256")
                    for name, target in targets.items())
            details["board"] = str(board_path)
        else:
            checks["bitstream_board_all_passed"] = False
            if strict_board:
                checks.update(bitstream_board_96_compared=False, bitstream_loaded_sha_matches_build=False)
    else:
        checks["bitstream_board_all_passed"] = False
    return checks, details


def legacy_result():
    checks = {}
    entry = load(HERE / "entry_validation/summary.json")
    entry_board = load(HERE / "entry_validation/board_validation_summary.json")
    scoring = load(HERE / "scoring/validation_summary.json")
    tracks = load(HERE / "scoring/track_summary.json")
    joint = load(HERE / "joint_measurement/results/summary.json")
    normal_entry = load(HERE / "joint_measurement/normal_entry_validation.json")
    timing = load(HERE / "timing/results/summary.json")
    multi = load(HERE / "multi_object/summary.json")
    frozen_night = load(HERE / "night_frozen_evaluation/summary.json")
    request = load(HERE / "request_optimization/results/summary.json")
    request_output = load(HERE / "request_optimization/results/output_validation.json")
    request_board = load(HERE / "request_optimization/results/board_output_validation.json")
    report = load(HERE / "report/report_fix_checks.json")
    checks["autotile_40_passed"] = "40 passed" in (HERE / "autotile_40.txt").read_text(encoding="utf-8")
    checks["entry_config_all_passed"] = entry.get("all_passed") is True
    checks["entry_board_all_passed"] = entry_board.get("all_passed") is True
    checks["scoring_all_passed"] = scoring.get("all_passed") is True
    checks["scoring_track_results_present"] = tracks.get("all_passed") is True and tracks.get("tracks", 0) >= 48
    checks["joint_all_passed"] = (joint.get("all_passed") is True
                                  and joint.get("comparison_all_passed") is True
                                  and joint.get("firmware_selection_all_passed") is True)
    checks["joint_normal_entry_all_passed"] = normal_entry.get("all_passed") is True
    checks["eight_sources_all_passed"] = timing.get("all_passed") is True
    checks["eight_sources_23645"] = timing.get("full_rows") == 23645
    checks["eight_sources_correct_12863"] = timing.get("full_new_resident", {}).get("correct") == 12863
    checks["eight_sources_zero_score_mismatches"] = timing.get("full_new_resident", {}).get("score_mismatches") == 0
    checks["eight_sources_cycle_gain_1728"] = abs(
        timing.get("archived_old", {}).get("image_cycles", {}).get("mean", 0)
        - timing.get("full_new_resident", {}).get("image_cycles", {}).get("mean", 0) - 1728) < 1e-6
    checks["eight_sources_resident_selected"] = timing.get("full_new_resident", {}).get("resident_firmware_values") == [1]
    checks["multi_default_compatible"] = multi.get("compatibility_all_passed") is True
    checks["multi_optional_results"] = all(
        config.get("top3_correct_targets") == 6 and config.get("raw_candidate_covered_targets") == 15
        and config.get("qualified_raw_covered_targets") == 14
        for config in multi.get("configs", {}).values())
    checks["frozen_night_all_passed"] = frozen_night.get("all_passed") is True
    checks["request_measurements_all_passed"] = request.get("all_passed") is True
    checks["request_scores_equal"] = request.get("all_scores_equal") is True
    checks["request_all_outputs_equal"] = request.get("all_outputs_equal", request.get("all_scores_equal")) is True
    checks["request_output_validation_passed"] = request_output.get("all_passed") is True
    checks["request_board_output_validation_passed"] = request_board.get("all_passed") is True
    checks["report_checks_passed"] = report.get("ok") is True and report.get("checks_passed") == report.get("checks_total")
    frozen = load(HERE / "night_frozen_evaluation/summary.json")
    request = load(HERE / "request_optimization/results/summary.json")
    output = load(HERE / "request_optimization/results/output_validation.json")
    board_output = load(HERE / "request_optimization/results/board_output_validation.json")
    checks["frozen_night_all_passed"] = frozen.get("all_passed") is True
    checks["request_measurements_all_passed"] = request.get("all_passed") is True
    checks["request_scores_equal"] = request.get("all_scores_equal") is True
    checks["request_all_outputs_equal"] = request.get("all_outputs_equal", request.get("all_scores_equal")) is True
    checks["request_output_validation_passed"] = output.get("all_passed") is True
    checks["request_board_output_validation_passed"] = board_output.get("all_passed") is True
    bitstream, _ = bitstream_checks(HERE / "bitstream_rebuild/verification.json",
                                    HERE / "bitstream_rebuild/board_validation/summary.json")
    checks.update(bitstream)
    review_path = HERE / "night_sequences/review_summary.json"
    if review_path.is_file():
        review = load(review_path)
        checks["night_sequences_second_review"] = review.get("all_passed") is True
        checks["night_sequences_independent_frozen"] = review.get("independent_frozen") is True
    else:
        checks["night_sequences_second_review"] = False
        checks["night_sequences_independent_frozen"] = False
    extra_path = HERE / "night_sequences_extra/summary.json"
    checks["night_extra_scan_complete"] = extra_path.is_file() and load(extra_path).get("scan_complete") is True
    return {"all_passed": all(checks.values()), "checks": checks,
            "failed": [name for name, passed in checks.items() if not passed]}


def rebuild_result(rebuild):
    checks = {}
    executed = []
    historical = {}
    sources = {}

    def current(label, path, predicate):
        sources[label] = str(path)
        if path.is_file():
            executed.append(label)
            checks[label] = predicate(load(path))
        else:
            checks[label] = False
        return path.is_file() and checks[label]

    def reference(label, path, predicate):
        if path.is_file():
            historical[label] = {"path": str(path), "all_passed": predicate(load(path)),
                                 "scope": "historical_reference_not_executed_in_this_rebuild"}
        else:
            historical[label] = {"path": str(path), "present": False,
                                 "scope": "historical_reference_not_executed_in_this_rebuild"}

    autotile_path = rebuild / "autotile.txt"
    sources["autotile_40_passed"] = str(autotile_path)
    checks["autotile_40_passed"] = autotile_path.is_file() and "40 passed" in autotile_path.read_text(encoding="utf-8")
    executed.append("autotile_40_passed")
    current("entry_config_all_passed", rebuild / "entry_validation/summary.json", lambda value: value.get("all_passed") is True)
    current("scoring_all_passed", rebuild / "day15_scoring/validation_summary.json", lambda value: value.get("all_passed") is True)
    track_path = rebuild / "day15_scoring/track_summary.json"
    if track_path.is_file():
        current("scoring_track_results_present", track_path,
                lambda value: value.get("all_passed") is True and value.get("tracks", 0) >= 48)
    else:
        reference("scoring_track_results_present", HERE / "scoring/track_summary.json",
                  lambda value: value.get("all_passed") is True and value.get("tracks", 0) >= 48)
    current("road_scoring_all_passed", rebuild / "road_scoring/summary.json", lambda value: value.get("all_passed") is True)

    run_record_path = rebuild / "rebuild_run.json"
    run_record = load(run_record_path) if run_record_path.is_file() else {}
    board_entry_path = rebuild / "entry_validation/board_validation_summary.json"
    if board_entry_path.is_file():
        current("entry_board_all_passed", board_entry_path, lambda value: value.get("all_passed") is True)
    elif run_record.get("run_board"):
        checks["entry_board_all_passed"] = False
        executed.append("entry_board_all_passed")
    else:
        reference("entry_board_all_passed", HERE / "entry_validation/board_validation_summary.json",
                  lambda value: value.get("all_passed") is True)

    joint_path = rebuild / "joint_measurement/summary.json"
    if joint_path.is_file():
        current("joint_all_passed", joint_path, lambda value: value.get("all_passed") is True
                and value.get("comparison_all_passed") is True and value.get("firmware_selection_all_passed") is True)
    else:
        if run_record.get("run_board"):
            checks["joint_all_passed"] = False
            executed.append("joint_all_passed")
        else:
            reference("joint_all_passed", HERE / "joint_measurement/results/summary.json",
                      lambda value: value.get("all_passed") is True and value.get("comparison_all_passed") is True
                      and value.get("firmware_selection_all_passed") is True)
    normal_path = rebuild / "joint_measurement/normal_entry_validation.json"
    if normal_path.is_file():
        current("joint_normal_entry_all_passed", normal_path, lambda value: value.get("all_passed") is True)
    else:
        reference("joint_normal_entry_all_passed", HERE / "joint_measurement/normal_entry_validation.json",
                  lambda value: value.get("all_passed") is True)

    multi_path = rebuild / "multi_object/summary.json"
    if multi_path.is_file():
        current("multi_default_compatible", multi_path, lambda value: value.get("compatibility_all_passed") is True)
        current("multi_optional_results", multi_path, lambda value: all(
            config.get("top3_correct_targets") == 6 and config.get("raw_candidate_covered_targets") == 15
            and config.get("qualified_raw_covered_targets") == 14 for config in value.get("configs", {}).values()))
    else:
        reference("multi_default_compatible", HERE / "multi_object/summary.json",
                  lambda value: value.get("compatibility_all_passed") is True)
        reference("multi_optional_results", HERE / "multi_object/summary.json", lambda value: all(
            config.get("top3_correct_targets") == 6 and config.get("raw_candidate_covered_targets") == 15
            and config.get("qualified_raw_covered_targets") == 14 for config in value.get("configs", {}).values()))

    frozen_path = rebuild / "night_frozen_evaluation/summary.json"
    if frozen_path.is_file():
        current("frozen_night_all_passed", frozen_path, lambda value: value.get("all_passed") is True)
    else:
        reference("frozen_night_all_passed", HERE / "night_frozen_evaluation/summary.json",
                  lambda value: value.get("all_passed") is True)

    request_path = rebuild / "request_optimization/results/summary.json"
    if request_path.is_file():
        current("request_measurements_all_passed", request_path, lambda value: value.get("all_passed") is True)
        current("request_scores_equal", request_path, lambda value: value.get("all_scores_equal") is True)
        current("request_all_outputs_equal", request_path,
                lambda value: value.get("all_outputs_equal", value.get("all_scores_equal")) is True)
    else:
        reference("request_measurements_all_passed", HERE / "request_optimization/results/summary.json",
                  lambda value: value.get("all_passed") is True)
        reference("request_scores_equal", HERE / "request_optimization/results/summary.json",
                  lambda value: value.get("all_scores_equal") is True)
        reference("request_all_outputs_equal", HERE / "request_optimization/results/summary.json",
                  lambda value: value.get("all_outputs_equal", value.get("all_scores_equal")) is True)
    output_path = rebuild / "request_optimization/results/output_validation.json"
    if output_path.is_file():
        current("request_output_validation_passed", output_path, lambda value: value.get("all_passed") is True)
    else:
        reference("request_output_validation_passed", HERE / "request_optimization/results/output_validation.json",
                  lambda value: value.get("all_passed") is True)
    request_board_path = rebuild / "request_optimization/results/board_output_validation.json"
    if request_board_path.is_file():
        current("request_board_output_validation_passed", request_board_path, lambda value: value.get("all_passed") is True)
    else:
        reference("request_board_output_validation_passed", HERE / "request_optimization/results/board_output_validation.json",
                  lambda value: value.get("all_passed") is True)
    paired_path = rebuild / "request_optimization/results/paired_analysis.json"
    if paired_path.is_file():
        sources["paired_analysis"] = str(paired_path)
        executed.append("paired_analysis")

    build_path = rebuild / "bitstream_rebuild/verification.json"
    board_bit_path = rebuild / "bitstream_board_validation/summary.json"
    if build_path.is_file():
        bitstream, details = bitstream_checks(build_path, board_bit_path if board_bit_path.is_file() else None,
                                              strict_board=board_bit_path.is_file())
        if not board_bit_path.is_file():
            bitstream.pop("bitstream_board_all_passed", None)
        checks.update(bitstream)
        executed.extend(bitstream)
        sources["bitstream_build"] = str(build_path)
        if board_bit_path.is_file():
            executed.extend(("bitstream_board_all_passed", "bitstream_board_96_compared", "bitstream_loaded_sha_matches_build"))
            sources["bitstream_board"] = str(board_bit_path)
            per_image = board_bit_path.parent / "per_image.csv"
            if per_image.is_file():
                with per_image.open(encoding="utf-8", newline="") as stream:
                    rows = list(csv.DictReader(stream))
            else:
                rows = []
            checks["bitstream_board_96_rows_identical"] = len(rows) == 96 and all(row["identical"] == "1" for row in rows)
            executed.append("bitstream_board_96_rows_identical")
        elif run_record.get("run_board") and run_record.get("run_bitstreams"):
            checks.update(bitstream_board_all_passed=False, bitstream_board_96_compared=False,
                          bitstream_loaded_sha_matches_build=False, bitstream_board_96_rows_identical=False)
            executed.extend(("bitstream_board_all_passed", "bitstream_board_96_compared",
                             "bitstream_loaded_sha_matches_build", "bitstream_board_96_rows_identical"))
        else:
            reference("bitstream_board_all_passed", HERE / "bitstream_rebuild/board_validation/summary.json",
                      lambda value: value.get("all_passed") is True)
    else:
        if run_record.get("run_bitstreams"):
            checks.update(bitstream_build_all_passed=False, bitstream_three_built=False,
                          bitstream_simulations_passed=False)
            executed.extend(("bitstream_build_all_passed", "bitstream_three_built", "bitstream_simulations_passed"))
        else:
            reference("bitstream_build_all_passed", HERE / "bitstream_rebuild/verification.json",
                      lambda value: value.get("all_checks_passed") is True)
        if run_record.get("run_board") and run_record.get("run_bitstreams"):
            checks.update(bitstream_board_all_passed=False, bitstream_board_96_compared=False,
                          bitstream_loaded_sha_matches_build=False, bitstream_board_96_rows_identical=False)
            executed.extend(("bitstream_board_all_passed", "bitstream_board_96_compared",
                             "bitstream_loaded_sha_matches_build", "bitstream_board_96_rows_identical"))
        else:
            reference("bitstream_board_all_passed", HERE / "bitstream_rebuild/board_validation/summary.json",
                      lambda value: value.get("all_passed") is True)

    timing = load(HERE / "timing/results/summary.json")
    for label, predicate in {
        "eight_sources_all_passed": lambda value: value.get("all_passed") is True,
        "eight_sources_23645": lambda value: value.get("full_rows") == 23645,
        "eight_sources_correct_12863": lambda value: value.get("full_new_resident", {}).get("correct") == 12863,
        "eight_sources_zero_score_mismatches": lambda value: value.get("full_new_resident", {}).get("score_mismatches") == 0,
        "eight_sources_cycle_gain_1728": lambda value: abs(value.get("archived_old", {}).get("image_cycles", {}).get("mean", 0)
                                                           - value.get("full_new_resident", {}).get("image_cycles", {}).get("mean", 0) - 1728) < 1e-6,
        "eight_sources_resident_selected": lambda value: value.get("full_new_resident", {}).get("resident_firmware_values") == [1],
    }.items():
        reference(label, HERE / "timing/results/summary.json", predicate)
    historical["timing_result"] = {"scope": "historical_reference_not_executed_in_this_rebuild",
                                   "all_passed": timing.get("all_passed") is True}
    report_path = rebuild / "report/report_fix_checks.json"
    if report_path.is_file():
        current("report_checks_passed", report_path,
                lambda value: value.get("ok") is True and value.get("checks_passed") == value.get("checks_total"))
    else:
        reference("report_checks_passed", HERE / "report/report_fix_checks.json",
                  lambda value: value.get("ok") is True and value.get("checks_passed") == value.get("checks_total"))
    for label, relative, predicate in (
        ("night_sequences_second_review", "night_sequences/review_summary.json", lambda value: value.get("all_passed") is True),
        ("night_sequences_independent_frozen", "night_sequences/review_summary.json", lambda value: value.get("independent_frozen") is True),
        ("night_extra_scan_complete", "night_sequences_extra/summary.json", lambda value: value.get("scan_complete") is True),
    ):
        reference(label, HERE / relative, predicate)
    return {"all_passed": all(checks.values()), "checks": checks,
            "failed": [name for name, passed in checks.items() if not passed],
            "mode": "external_rebuild", "rebuild": str(rebuild), "current_sources": sources,
            "executed_this_run": list(dict.fromkeys(executed)), "historical_references": historical,
            "note": "historical_references are not counted as checks executed in this rebuild"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild", type=Path, help="external rebuild directory; prioritize its current outputs")
    parser.add_argument("--out", type=Path, default=HERE / "verification.json")
    args = parser.parse_args()
    result = rebuild_result(args.rebuild.resolve()) if args.rebuild else legacy_result()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
