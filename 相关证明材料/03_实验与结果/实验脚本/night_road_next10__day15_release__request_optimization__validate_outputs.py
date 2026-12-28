#!/usr/bin/env python3
"""Validate normal road outputs and per-object timings with an in-process fake board."""
import argparse
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import sys
from time import perf_counter, sleep

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "demo/pynq_z2")]
from eval_cifar_flip import image_reference
from road_decision import ROAD_STATUS_TEXT, decide_road
from road_preparation import RoadPreparation
import run_shared_inference as entry

LOCATOR = ROOT / "03_实验与结果/results/bench/image_vehicle_locator_20261205/yolox_nano.onnx"
REFERENCE = ROOT / "03_实验与结果/results/bench/image_cifar102_adaptation_20261205/vehicle_selected"
WAV = ROOT / "03_实验与结果/results/bench/kws/samples/demo_replay.wav"
DEFAULT_DATA_ROOT = HERE.parent
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}
ROUNDING_TOLERANCE_MS = .01


class FakeBoard:
    instances = []

    def __init__(self, *args, **kwargs):
        self.host = args[0] if args else "fake-board"
        self.closed = False
        self.image_requests = 0
        self.keyword_requests = 0
        self.batches = 0
        self.__class__.instances.append(self)

    def run(self, image=None, **kwargs):
        if image is None:
            return {"shared_firmware": True, "clock_mhz": 30.303, "image_sizes": {"image10": 12}}
        return self.infer(image)

    def run_images(self, images, adaptive=None, model=None):
        self.batches += 1
        started = perf_counter()
        replies = []
        for image in images:
            result = self.infer(image)
            replies.append((result, (perf_counter() - started) * 1000))
        return replies

    def infer(self, image):
        self.image_requests += 1
        pixels = np.frombuffer(image, dtype=np.int8).reshape(1, 12, 12, 3)
        scores = self.reference(pixels)[0].astype(np.int16)
        sleep(.001)
        return {"final_scores": scores.tolist(), "prediction": int(scores.argmax()), "image_cycles": 34786,
                "inference_count": 1, "switch": {"firmware_written": False, "load_ms": 0.0},
                "axi_upload_ms": 0.1, "arm_wait_ms": 1.0, "axi_read_ms": 0.1}

    def run_keyword(self, features, model=None):
        self.keyword_requests += 1
        return {"scores": [0] * 12, "prediction": 0, "cycles": 39196,
                "switch": {"firmware_written": True, "load_ms": 0.1}}

    def close(self):
        self.closed = True


def invoke(arguments):
    old_argv, old_board, old_password = sys.argv, entry.Board, os.environ.get("EPV32_DEMO_PASSWORD")
    output = io.StringIO()
    try:
        entry.Board = FakeBoard
        FakeBoard.reference = image_reference(REFERENCE, True)[1]
        os.environ["EPV32_DEMO_PASSWORD"] = "not-a-real-credential"
        sys.argv = ["run_shared_inference.py", *arguments]
        with redirect_stdout(output):
            entry.main()
    finally:
        sys.argv, entry.Board = old_argv, old_board
        if old_password is None:
            os.environ.pop("EPV32_DEMO_PASSWORD", None)
        else:
            os.environ["EPV32_DEMO_PASSWORD"] = old_password
    text = output.getvalue()
    if "\ufffd" in text:
        raise AssertionError("Replacement character in CLI output")
    replies = [json.loads(line) for line in text.splitlines() if line.startswith("{")]
    return text, replies, FakeBoard.instances[-1]


def discover_images(data_root):
    data_root = data_root.resolve()
    if not data_root.is_dir():
        raise ValueError(f"--data-root is not a directory: {data_root}")
    images = sorted((path for path in data_root.rglob("*")
                     if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES),
                    key=lambda path: path.relative_to(data_root).as_posix().casefold())
    if not images:
        raise ValueError(f"No original images found under --data-root: {data_root}")
    return images


def choose_photos(data_root, multi_photo=None, empty_photo=None):
    images = discover_images(data_root)

    def resolve(explicit, default_fragments):
        if explicit:
            path = explicit if explicit.is_absolute() else data_root / explicit
            if not path.is_file():
                raise ValueError(f"Validation photo does not exist: {path}")
            return path.resolve()
        return next((path for path in images
                     if any(fragment in path.name for fragment in default_fragments)), None)

    multi = resolve(multi_photo, ("00967_NAT2021_test_N01008_0_t0000",
                                  "00967_NAT2021_test_N01008_0_t00.0"))
    empty = resolve(empty_photo, ("day15_N04014_0000",))
    multi = multi or images[0]
    size = image_reference(REFERENCE, True)[0]
    preparation = RoadPreparation("aerial", locator_model=LOCATOR, max_objects=3, threads=6)
    with multi.open("rb") as stream:
        multi_items = preparation.prepare_objects(stream, size)
    located = any(item["selection"].get("found") for item in multi_items)
    if not located:
        for path in images:
            if path in (multi, empty):
                continue
            with path.open("rb") as stream:
                items = preparation.prepare_objects(stream, size)
            if any(item["selection"].get("found") for item in items):
                multi = path
                located = True
                break
    if not located:
        raise ValueError("No photo with a valid vehicle box found; pass --multi-photo")
    if empty is None:
        for path in images:
            if path == multi:
                continue
            with path.open("rb") as stream:
                items = preparation.prepare_objects(stream, size)
            if len(items) == 1 and items[0]["selection"].get("is_fallback"):
                empty = path
                break
    if empty is None:
        raise ValueError("No photo with a full-frame fallback found; pass --empty-photo")
    return multi, empty


def validate_request_timings(objects, summary):
    """Check each object's elapsed time against the selected submit protocol."""
    checks, details = {}, {}
    submit = summary.get("road_submit")
    count = int(summary["object_count"])
    prepare_ms = float(objects[0]["prepare_ms"])
    whole_ms = float(summary["whole_request_ms"])
    board_submit_ms = float(summary["board_submit_ms"])
    checks["object_count"] = len(objects) == count == int(summary["classification_calls"])
    checks["object_order"] = [row["object_index"] for row in objects] == list(range(count))
    checks["same_prepare_time"] = all(abs(float(row["prepare_ms"]) - prepare_ms) <= ROUNDING_TOLERANCE_MS
                                      for row in objects)
    checks["road_prepare_time"] = all(float(row["road_prepare_ms"]) <= float(row["prepare_ms"])
                                      + ROUNDING_TOLERANCE_MS for row in objects)
    cumulative_ms = 0.
    object_checks = []
    for row in objects:
        wait_ms = float(row["board_request_ms"])
        if submit == "sequential":
            cumulative_ms += wait_ms
        elif submit == "batch":
            cumulative_ms = wait_ms
        else:
            raise AssertionError(f"Unknown road_submit: {submit}")
        expected_ms = prepare_ms + cumulative_ms
        elapsed_ms = float(row["elapsed_ms"])
        matches = abs(elapsed_ms - expected_ms) <= ROUNDING_TOLERANCE_MS
        object_checks.append({"object_index": row["object_index"], "board_request_ms": wait_ms,
                              "expected_elapsed_ms": expected_ms, "elapsed_ms": elapsed_ms,
                              "matches": matches})
        checks[f"object_{row['object_index']}_elapsed"] = matches
    last_elapsed_ms = float(objects[-1]["elapsed_ms"])
    checks["last_elapsed_not_after_whole"] = last_elapsed_ms <= whole_ms + .001
    checks["whole_covers_prepare_and_submit"] = whole_ms + ROUNDING_TOLERANCE_MS >= prepare_ms + board_submit_ms
    details = {"submit": submit, "prepare_ms": prepare_ms, "board_submit_ms": board_submit_ms,
               "whole_request_ms": whole_ms, "last_elapsed_ms": last_elapsed_ms,
               "objects": object_checks}
    return checks, details


def validate_case(text, replies, board, expected_object_count, expected_summaries,
                  expected_keywords, expected_batches):
    objects = [row for row in replies if "object_index" in row]
    summaries = [row for row in replies if "whole_request_ms" in row]
    keywords = [row for row in replies if row.get("model") == "kws"]
    checks = {
        "reply_counts": len(objects) == expected_object_count and len(summaries) == expected_summaries
                        and len(keywords) == expected_keywords,
        "board_call_counts": board.image_requests == expected_object_count
                             and board.keyword_requests == expected_keywords
                             and board.batches == expected_batches and board.closed,
        "single_pass": all(row["passes"] == 1 for row in objects),
        "chinese_status": any(status in text for status in ROAD_STATUS_TEXT.values()),
    }
    offset, timing_details = 0, []
    for request_index, summary in enumerate(summaries):
        count = int(summary["object_count"])
        group = objects[offset:offset + count]
        offset += count
        request_checks, detail = validate_request_timings(group, summary)
        checks.update({f"request_{request_index}_{key}": value for key, value in request_checks.items()})
        timing_details.append(detail)
    checks["all_objects_grouped"] = offset == len(objects)
    return checks, {"objects": len(objects), "summaries": len(summaries),
                    "keywords": len(keywords), "timings": timing_details}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT,
                        help="external original-photo directory; defaults to the packaged day15_release tree")
    parser.add_argument("--out", type=Path, required=True, help="directory for this validation report")
    parser.add_argument("--multi-photo", type=Path, help="optional located photo, relative to --data-root")
    parser.add_argument("--empty-photo", type=Path, help="optional unlocated photo, relative to --data-root")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    multi_path, empty_path = choose_photos(args.data_root, args.multi_photo, args.empty_photo)
    size, reference = image_reference(REFERENCE, True)
    single = RoadPreparation("aerial", locator_model=LOCATOR, max_objects=1, threads=6)
    multi = RoadPreparation("aerial", locator_model=LOCATOR, max_objects=3, threads=6)
    with multi_path.open("rb") as stream:
        single_pixels, _ = single.prepare(stream, size)
    single_scores = reference(single_pixels[None])[0].astype(np.int16)
    single_road = decide_road(single.last_selection, int(single_scores.argmax()))
    with multi_path.open("rb") as stream:
        first = multi.prepare_objects(stream, size)
    forwards = multi.forward_calls
    with multi_path.open("rb") as stream:
        second = multi.prepare_objects(stream, size)
    if multi.forward_calls != forwards or multi.candidate_cache_hits != 1:
        raise AssertionError("Repeated photo did not reuse locator candidates")
    if [item["pixels"].tobytes() for item in first] != [item["pixels"].tobytes() for item in second]:
        raise AssertionError("Repeated photo changed crop pixels")
    multi_roads = []
    for item in first:
        scores = reference(item["pixels"][None])[0].astype(np.int16)
        road = decide_road(item["selection"], int(scores.argmax()))
        if len(road["selected_box"]) != 5 or len(road["selected_box_pixels"]) != 4:
            raise AssertionError("Road box convention differs")
        if road["selected_box"][4] != item["selection"]["chosen"][4]:
            raise AssertionError("Location confidence was not preserved")
        multi_roads.append(road)
    empty = RoadPreparation("aerial", locator_model=LOCATOR, max_objects=3, threads=6)
    with empty_path.open("rb") as stream:
        fallback = empty.prepare_objects(stream, size)
    if len(fallback) != 1 or fallback[0]["selection"]["found"] or not fallback[0]["selection"]["is_fallback"]:
        raise AssertionError("Unlocated photo did not use one full-frame fallback")
    fallback_scores = reference(fallback[0]["pixels"][None])[0].astype(np.int16)
    fallback_road = decide_road(fallback[0]["selection"], int(fallback_scores.argmax()))
    if fallback_road["selected_box"] is not None or fallback_road["located"] or fallback_road["status"] != "not_located":
        raise AssertionError("Fallback was reported as located")

    common = ["--road-framing", "aerial", "--road-output", "located", "--road-max-objects", "3",
              "--timings"]
    checks, case_reports = {}, {}
    for submit in ("sequential", "batch"):
        text, replies, board = invoke([*common, "--road-submit", submit, str(multi_path)])
        name = f"multi_{submit}"
        case_checks, case_reports[name] = validate_case(text, replies, board, len(first), 1, 0,
                                                        int(submit == "batch"))
        checks.update({f"{name}/{key}": value for key, value in case_checks.items()})
        text, replies, board = invoke([*common, "--road-submit", submit, str(multi_path), str(WAV), str(multi_path)])
        name = f"image_keyword_image_{submit}"
        case_checks, case_reports[name] = validate_case(text, replies, board, 2 * len(first), 2, 1,
                                                        2 * int(submit == "batch"))
        checks.update({f"{name}/{key}": value for key, value in case_checks.items()})
    empty_text, empty_replies, empty_board = invoke([*common, "--road-submit", "batch", str(empty_path)])
    empty_objects = [row for row in empty_replies if "object_index" in row]
    checks["unlocated_one_fallback"] = (len(empty_objects) == 1 and empty_board.image_requests == 1
                                        and empty_objects[0]["road_status"] == "not_located"
                                        and not empty_objects[0]["road_reported_vehicle"]
                                        and empty_objects[0]["road"]["selected_box"] is None)
    checks["chinese_unlocated"] = "未定位" in empty_text
    sequential = [row for row in case_reports["multi_sequential"]["timings"][0]["objects"]]
    batch = [row for row in case_reports["multi_batch"]["timings"][0]["objects"]]
    checks["sequential_elapsed_cumulative"] = all(row["matches"] for row in sequential)
    checks["batch_elapsed_from_batch_start"] = all(row["matches"] for row in batch)
    checks["batch_last_not_after_whole"] = case_reports["multi_batch"]["timings"][0]["objects"][-1]["elapsed_ms"] <= case_reports["multi_batch"]["timings"][0]["whole_request_ms"] + .001
    report = {
        "fake_board_only": True, "real_photos": [str(multi_path), str(empty_path)],
        "single_selected_box_items": len(single_road["selected_box"]),
        "multi_selected_box_items": [len(road["selected_box"]) for road in multi_roads],
        "multi_confidences": [road["selected_box"][4] for road in multi_roads],
        "single_and_multi_boxes_may_differ": True,
        "repeated_photo_locator_forwards": forwards,
        "repeated_photo_candidate_cache_hits": multi.candidate_cache_hits,
        "repeated_photo_pixels_equal": True,
        "unlocated_fallback_calls": len(fallback),
        "unlocated_reported_vehicle": fallback_road["report_vehicle"],
        "image_keyword_image_object_replies": {submit: case_reports[f"image_keyword_image_{submit}"]["objects"]
                                               for submit in ("sequential", "batch")},
        "image_keyword_image_classification_calls": {submit: 2 * len(first) for submit in ("sequential", "batch")},
        "image_keyword_image_batches": {"sequential": 0, "batch": 2},
        "chinese_status_preserved": all(value for name, value in checks.items() if "chinese" in name),
        "timing_checks": checks, "cases": case_reports,
        "all_passed": all(checks.values()),
    }
    (args.out / "output_validation.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not report["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
