#!/usr/bin/env python3
"""Verify the formal state and assemble the day-9 final evaluation without new data."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
BENCH = ROOT / "03_实验与结果/results/bench"
NEXT10 = BENCH / "night_road_next10"
TRAFFIC = Path("E:/codexproject/epv32_night_vehicle_20261205/traffic/photos")
MIO_TAR = Path("G:/我的云端硬盘/CIE高校/01_复现数据/公开图像原始包/epv32_vehicle_resolution_router_20261205/mio-official.tar")


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    day1_frames = read_csv(NEXT10 / "day1_data_split/frames.csv")
    day7 = json.loads((NEXT10 / "day7_combinations/summary.json").read_text(encoding="utf-8"))
    day6_rows = read_csv(NEXT10 / "day6_int8_candidate/integer_summary.csv")
    day8 = json.loads((NEXT10 / "day8_conv2_input_reuse/comparison.json").read_text(encoding="utf-8"))
    compare23645 = json.loads((BENCH / "conv2_4x4_bias_reuse_20261206/compare_23645.json").read_text(encoding="utf-8"))
    compare333 = json.loads((BENCH / "conv2_4x4_bias_reuse_20261206/compare_333.json").read_text(encoding="utf-8"))
    formal = day7["combos"]["oldloc_oldcls"]

    expected_traffic = {row["image_sha256"] for row in day1_frames if row["source"] == "traffic"}
    current_traffic = {sha(path) for path in TRAFFIC.glob("*.jpg")}
    current_json = list(TRAFFIC.glob("*.json"))
    road_rows = []
    for dimension in ("source", "date", "class"):
        for group, values in formal[f"by_{dimension}"].items():
            road_rows.append(dict(dimension=dimension, group=group, **values))
    road_rows.append(dict(dimension="overall", group="all", **formal["overall"]))
    write_csv(HERE / "formal_road_metrics.csv", road_rows)
    write_csv(HERE / "formal_road_timing.csv", [
        dict(scope="cold_includes_image_read", **formal["timing_ms"]["cold_total_ms"]),
        dict(scope="repeated_excludes_image_read", **formal["timing_ms"]["repeated_total_ms"]),
        dict(scope="yolox_forward", **formal["timing_ms"]["yolox_forward_ms"]),
        dict(scope="classifier_and_crop", **formal["timing_ms"]["classifier_and_crop_ms"])])
    retained = [row for row in day6_rows if row["model"] == "base" and row["dataset"] in {
        "cifar10", "cifar101", "cifar102", "stl10", "coco", "open_images_test", "open_images_validation", "cinic10_imagenet"}]
    write_csv(HERE / "formal_retained_metrics.csv", retained)
    write_csv(HERE / "formal_chip_metrics.csv", [
        dict(input="eight_sources", rows=compare23645["rows"], correct=compare23645["accuracy_new"],
             compared_columns=compare23645["score_and_decision_columns"], mismatches=compare23645["mismatches"],
             mean_conv2_cycles=compare23645["mean_conv2_new"], mean_image_cycles=compare23645["mean_image_cycles_new"],
             p95_image_cycles=compare23645["p95_image_cycles_new"]),
        dict(input="fixed_333", rows=compare333["rows"], correct=compare333["accuracy_new"],
             compared_columns=compare333["score_and_decision_columns"], mismatches=compare333["mismatches"],
             mean_conv2_cycles=compare333["mean_conv2_new"], mean_image_cycles=compare333["mean_image_cycles_new"],
             p95_image_cycles=compare333["p95_image_cycles_new"])])

    checks = dict(
        formal_locator_unchanged=sha(BENCH / "image_vehicle_locator_20261205/yolox_nano.onnx") == "c789161ed43c8269fcd4e67c67eeeb4e80c622da2eb296a20bc6007bd18a0b7d",
        formal_classifier_unchanged=sha(BENCH / "image_cifar102_adaptation_20261205/vehicle_selected/cifar_int8.h") == "442c23ab4becdb48a8fe67fa1dd6f38236621e5b6a9566e91544c2428916ef7c",
        formal_head_unchanged=sha(BENCH / "image_cifar102_adaptation_20261205/vehicle_selected/cifar_quadrants.npz") == "34a1d15126f28038933597bda0d6f56a2700427c6bb1f87e8270552f34d1c38a",
        formal_firmware_unchanged=sha(ROOT / "03_实验与结果/results/pynq_z2/image_night12_conv2_bias_reuse_30mhz/image10.bin") == "153bf12aaab6a1409dc1f6ca0de80019ff5e49153257e0b70de5681998344a8b",
        formal_generated_c_unchanged=hashlib.sha256(Path("E:/codexproject/epv32_enhanced_rebuild_20261207/current12/image10/src/autotile_cifar10_int8.c").read_text(encoding="utf-8").encode("utf-8")).hexdigest() == "01cb4fd8b741583eca92b1a6809adc25018e79343cc79e8d7f61c4b10b07d507",
        mio_tar_unchanged=sha(MIO_TAR) == "0801d0ee34e7fb211945cd5ef836551efadac3a1ec876b126608ec5fbe7fab64",
        traffic_photos_unchanged=current_traffic == expected_traffic and len(current_traffic) == 274,
        traffic_json_count_unchanged=len(current_json) == 274,
        no_new_no_vehicle_labels=all(row["no_vehicle_confirmed"] == "0" for row in day1_frames),
        formal_road_counts=formal["overall"]["selected"] == 37 and formal["overall"]["selected_and_correct"] == 10,
        formal_night_counts=formal["by_source"]["traffic"]["selected"] == 5 and formal["by_source"]["traffic"]["selected_and_correct"] == 0,
        retained_base_counts=all(int(row["correct"]) == value for row, value in zip(
            [next(item for item in retained if item["dataset"] == name) for name in
             ("cifar10", "cifar101", "cifar102", "stl10", "coco", "open_images_test", "open_images_validation", "cinic10_imagenet")],
            (5975, 948, 985, 3846, 104, 218, 197, 590), strict=True)),
        chip_23645_unchanged=compare23645["mismatches"] == 0 and compare23645["accuracy_new"] == 12863,
        chip_333_unchanged=compare333["mismatches"] == 0 and compare333["accuracy_new"] == 13,
        no_combo_adopted=not any(item["adopted"] for item in day7["adoption"].values()),
        kernel_candidate_rejected=day8["decision"].startswith("Reject"))
    result = dict(
        status="pass" if all(checks.values()) else "fail", checks=checks,
        failed_checks=[name for name, passed in checks.items() if not passed],
        new_independent_night_groups=0, new_confirmed_no_vehicle_images=0,
        new_kernel_adopted=False, new_road_model_adopted=False,
        full_board_regression_required=False,
        reason="No formal model, locator, firmware, kernel, or raw road data changed after the accepted baseline.",
        formal_road=formal, formal_chip=dict(eight_sources=compare23645, fixed_333=compare333))
    (HERE / "verification.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not all(checks.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
