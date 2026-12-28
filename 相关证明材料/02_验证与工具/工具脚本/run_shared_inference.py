"""Classify pictures and WAV files by switching firmware on one EPV32 overlay."""

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from eval_cifar_board import Board, ROOT, image_features
from eval_cifar_flip import (CLASSES as IMAGE_CLASSES, SHARED_OVERLAY, evaluate_firmware, image_reference,
                             image_replay_reference, image_sources, results_writer, select_shared_image)
from kws_data import CLASSES as KEYWORD_CLASSES, collect_split, features_from_wav
from kws_model import forward_int8
from kws_replay_board import replay_speech
from train_kws import load_quant_bundle
from road_decision import decide_road
from road_preparation import DecodedImageCache, RoadPreparation, parallel_auto_inputs
from release_config import load_release_config


SPEECH_BUNDLE = ROOT / "03_实验与结果/results/bench/kws/wuzhen_50487971_pool2"
EVENT_BUNDLE = ROOT / "03_实验与结果/results/bench/kws/continuous_noise_20261204"
EVENT_OVERLAYS = ROOT / "03_实验与结果/results/pynq_z2"
BENCH = ROOT / "03_实验与结果/results/bench"
IMAGE_REPLAY_OVERLAY = EVENT_OVERLAYS / "image_replay_30mhz"
CLASSIFIER_REUSE_OVERLAY = EVENT_OVERLAYS / "image_classifier_reuse_30mhz"
FUSED_IMAGE_OVERLAY = EVENT_OVERLAYS / "image10_fused_30mhz"
PAIRED_CHUNKS_OVERLAY = EVENT_OVERLAYS / "image10_paired_chunks_30mhz"
WIDE_IMAGE_OVERLAY = EVENT_OVERLAYS / "image10_conv1_4x4_30mhz"
AERIAL_OVERLAY = EVENT_OVERLAYS / "image_aerial_vehicle_30mhz"
HIGH_IMAGE_WEIGHT_DIRS = {
    CLASSIFIER_REUSE_OVERLAY: BENCH / "cifar10x10_20261204",
    FUSED_IMAGE_OVERLAY: BENCH / "cifar10x10_20261204",
    PAIRED_CHUNKS_OVERLAY: BENCH / "cifar10x10_20261204",
    WIDE_IMAGE_OVERLAY: BENCH / "cifar10x10_20261204",
    EVENT_OVERLAYS / "image10_conv1_4x4_30mhz": BENCH / "cifar10x10_20261204",
    EVENT_OVERLAYS / "image10_vrf20_6x3_30mhz": BENCH / "cifar10x10_20261204",
    EVENT_OVERLAYS / "image10_vrf18_30mhz": BENCH / "cifar10x10_20261204",
    EVENT_OVERLAYS / "image10_wide_vrf_30mhz": BENCH / "cifar10x10_20261204",
    EVENT_OVERLAYS / "image_night12_wide_vrf_30mhz": BENCH / "image_cifar102_adaptation_20261205/vehicle_selected",
    EVENT_OVERLAYS / "image_night12_bias_reuse_30mhz": BENCH / "image_cifar102_adaptation_20261205/vehicle_selected",
    EVENT_OVERLAYS / "image_night12_vrf18_4x4_30mhz": BENCH / "image_cifar102_adaptation_20261205/vehicle_selected",
    EVENT_OVERLAYS / "image_night12_vrf20_compat_30mhz": BENCH / "image_cifar102_adaptation_20261205/vehicle_selected",
    EVENT_OVERLAYS / "image_night12_conv1_5x2_30mhz": BENCH / "image_cifar102_adaptation_20261205/vehicle_selected",
    EVENT_OVERLAYS / "image_night12_conv1_rival_30mhz": BENCH / "image_cifar102_adaptation_20261205/vehicle_selected",
    EVENT_OVERLAYS / "image_night12_conv1_5x3_30mhz": BENCH / "image_cifar102_adaptation_20261205/vehicle_selected",
    EVENT_OVERLAYS / "image_night12_conv2_bias_reuse_30mhz": BENCH / "image_cifar102_adaptation_20261205/vehicle_selected",
    EVENT_OVERLAYS / "image_classifier_reuse12_30mhz": BENCH / "image_cat_row_20261205/vehicle_learned",
    EVENT_OVERLAYS / "image_resolution12_30mhz": BENCH / "image_resolution_20261205/mixed12",
    EVENT_OVERLAYS / "image_context_30mhz": BENCH / "image_context_20261205/outdoor_weights",
    EVENT_OVERLAYS / "image_dashcam_30mhz": BENCH / "image_domain_train_20261205/weights/small_ordinary",
    EVENT_OVERLAYS / "image_vehicle_view_30mhz": BENCH / "image_vehicle_view_20261205/weights/small_ordinary_ordinary",
    AERIAL_OVERLAY: BENCH / "image_aerial_vehicle_20261205/weights/small_ordinary_plain",
    EVENT_OVERLAYS / "image_aerial_truck_30mhz": BENCH / "image_oblique_vehicle_20261205/weights/small_ordinary_plain_extra_side",
    EVENT_OVERLAYS / "image_night_vehicle_30mhz": BENCH / "image_night_vehicle_20261205/weights/night_truck",
    EVENT_OVERLAYS / "image_night_vehicle_fused_30mhz": BENCH / "image_night_vehicle_20261205/weights/night_truck",
    EVENT_OVERLAYS / "image_night_paired_chunks_30mhz": BENCH / "image_night_vehicle_20261205/weights/night_truck",
    EVENT_OVERLAYS / "image_cifar102_30mhz": BENCH / "image_cifar102_adaptation_20261205/vehicle_selected",
    EVENT_OVERLAYS / "image_cat_row_30mhz": BENCH / "image_cat_row_20261205/vehicle_learned",
    EVENT_OVERLAYS / "image_pet_rows_30mhz": BENCH / "image_pet_rows_20261205/selected",
    EVENT_OVERLAYS / "image_pet_background_30mhz": BENCH / "image_object_background_20261205/weights/vehicle_selected_replacement",
    EVENT_OVERLAYS / "image_pet_amendment_30mhz": BENCH / "image_pet_amendment_20261205/selected",
    EVENT_OVERLAYS / "image_animal_pairs_30mhz": BENCH / "image_animal_pairs_20261205/selected",
}
REPLAY_WEIGHT_DIRS = {
    EVENT_OVERLAYS / "image_transfer_30mhz": BENCH / "image_conv2_20261205/replay_model",
    EVENT_OVERLAYS / "image_robustness_30mhz": BENCH / "image_robustness_20261205/selected",
}
SPEECH_PROFILES = {
    "official": (SHARED_OVERLAY, EVENT_BUNDLE),
    "meeting-suffix": (EVENT_OVERLAYS / "speech_suffix_30mhz",
                       BENCH / "vehicle_speech_20261204/suffix_20261251"),
    "crossroom-command": (EVENT_OVERLAYS / "speech_crossroom_30mhz",
                          BENCH / "crossroom_speech_20261204/command_profile"),
    "acoustic-retrained": (EVENT_OVERLAYS / "speech_acoustic_30mhz",
                           BENCH / "acoustic_speech_20261204/acoustic_model"),
    "frication-15ms": (EVENT_OVERLAYS / "speech_frication_30mhz",
                       BENCH / "short_yes_20261204/frozen_models/frication_fast"),
    "frication-15ms-retrained": (EVENT_OVERLAYS / "speech_frication_retrained_30mhz",
                                 BENCH / "short_landmark_20261205/frozen_models/same_split_frication"),
}


def speech_options(args):
    overlay = args.overlay_dir or SHARED_OVERLAY
    overlay_path = overlay.resolve()
    bundle_path = args.speech_bundle.resolve() if args.speech_bundle else None
    overlay_profile = next((name for name, (path, _) in SPEECH_PROFILES.items()
                            if name != "official" and overlay_path == path), None)
    bundle_profile = next((name for name, (_, path) in SPEECH_PROFILES.items()
                           if bundle_path == path), None)
    profile = args.speech_profile
    if profile is None and args.speech_replay:
        profile = overlay_profile or bundle_profile
    if not (args.speech_events or profile):
        bundle = args.speech_bundle or SPEECH_BUNDLE
        return None, bundle, bundle, args.trigger_config, None, None

    standard_overlay = overlay_path in (SHARED_OVERLAY, IMAGE_REPLAY_OVERLAY, *HIGH_IMAGE_WEIGHT_DIRS, *REPLAY_WEIGHT_DIRS,
                                        EVENT_OVERLAYS / "resident_30mhz")
    if profile is None and standard_overlay and bundle_path is None:
        profile = "official"
    event_overlay, default_bundle = SPEECH_PROFILES[profile or "official"]
    if args.overlay_dir and not args.speech_profile and not (standard_overlay and bundle_profile):
        event_overlay = overlay
    replay_bundle = args.speech_bundle or default_bundle
    trigger = args.trigger_config or replay_bundle / "trigger_profile.json"
    fpga_dir = None
    suffix_overlays = {SPEECH_PROFILES[name][0] for name in
                       ("meeting-suffix", "crossroom-command", "frication-15ms", "frication-15ms-retrained")}
    if event_overlay.resolve() in suffix_overlays and (standard_overlay or overlay_profile == "acoustic-retrained"):
        fpga_dir = event_overlay
    return event_overlay / "kws_events.bin", SPEECH_BUNDLE, replay_bundle, trigger, fpga_dir, profile


def require_result(result):
    if result.get("error"):
        raise RuntimeError(result["error"])
    return result


def evaluate_speech(board, root, bundle, request_batch):
    rows = collect_split(root, "test", root)
    weights, _, _ = load_quant_bundle(bundle)
    correct = 0
    cycles = []
    request_times = []
    last_id = None
    started = perf_counter()
    for start in range(0, len(rows), 128):
        batch = rows[start:start + 128]
        features = np.stack([features_from_wav(path) for path, _ in batch])
        expected, _ = forward_int8(features, weights)
        for offset in range(0, len(batch), request_batch):
            part = slice(offset, offset + request_batch)
            replies = board.run_keywords([frame.tobytes() for frame in features[part]])
            for (path, label), scores, (response, request_ms) in zip(batch[part], expected[part], replies, strict=True):
                reply = require_result(response)
                if reply["scores"] != scores.tolist() or reply["prediction"] != int(scores.argmax()):
                    raise RuntimeError(f"Keyword result differs for {path}")
                request_id = reply.get("keyword_id")
                if last_id is not None and request_id != last_id % 0xFFFFFFFF + 1:
                    raise RuntimeError(f"Keyword request {request_id} followed {last_id} for {path}")
                last_id = request_id
                cycles.append(reply["cycles"])
                request_times.append(request_ms)
                correct += reply["prediction"] == label
    elapsed = perf_counter() - started
    print(f"Speech Commands: {correct}/{len(rows)} correct, {len(rows) * len(KEYWORD_CLASSES)} scores verified, "
          f"{median(cycles):g} median cycles, {np.percentile(cycles, 95):g} p95 cycles, "
          f"{elapsed:.3f} s ({len(rows) / elapsed:.2f} clips/s)", flush=True)
    print(f"Up to {request_batch} per send, from submission to reply: median {median(request_times):.3f} ms, "
          f"p95 {np.percentile(request_times, 95):.3f} ms", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timings", action="store_true", help="include input preparation and board timings for individual files")
    parser.add_argument("inputs", type=Path, nargs="*", help="pictures and WAV files, in execution order")
    parser.add_argument("--overlay-dir", type=Path)
    parser.add_argument("--prefer-resident", choices=("true", "false"),
                        help="override firmware loading for a legacy overlay without release metadata")
    picture_policy = parser.add_mutually_exclusive_group()
    picture_policy.add_argument("--single", action="store_true", help="use one inference for each picture")
    picture_policy.add_argument("--balanced", action="store_true", help="use the wider mirror rule bundled with the firmware")
    parser.add_argument("--image-10", action="store_true", help="select the high-resolution picture firmware")
    parser.add_argument("--road-framing", choices=("context", "tight", "detail", "aerial"),
                        help="find the main vehicle in photos before a single pass on the 12-by-12 road model")
    parser.add_argument("--road-box", nargs=4, type=float, metavar=("X", "Y", "WIDTH", "HEIGHT"),
                        help="classify this rectangle in original photo pixels with aerial framing")
    parser.add_argument("--road-box-mode", choices=("replay", "legacy"), default="replay",
                        help="replay matches the Aerial automatic crop; legacy matches the old manual-box crop; "
                             "the day-5 pixel_training_1p24 study uses its own program")
    parser.add_argument("--aerial-visdrone-model", type=Path,
                        help="use an AeroVision YOLO11n VisDrone ONNX export for aerial vehicle localization")
    parser.add_argument("--road-locator-model", type=Path,
                        help="use another YOLOX-Nano ONNX export for aerial vehicle localization")
    parser.add_argument("--road-output", choices=("legacy", "located"), default="legacy",
                        help="located adds an explicit road result and never reports a vehicle without a valid box")
    parser.add_argument("--road-max-objects", type=int, choices=(1, 2, 3), default=1,
                        help="optionally classify up to three aerial vehicle crops; default keeps the single-box protocol")
    parser.add_argument("--road-submit", choices=("sequential", "batch"), default="batch",
                        help="queue multiple crops in order on the existing connection; sequential waits after each crop")
    parser.add_argument("--aerial-target", choices=("car", "truck"),
                        help="prefer a matching subject when choosing an AeroVision vehicle box")
    parser.add_argument("--road-locator-device", type=int,
                        help="run the road locator using the specified DirectML adapter")
    parser.add_argument("--road-no-image-cache", action="store_true",
                        help="decode every road input again instead of reusing one identical photo")
    parser.add_argument("--image-test", type=Path, help="run a labelled CIFAR dataset on the same connection")
    parser.add_argument("--image-results", type=Path, help="save each dataset prediction and the chip measurements")
    parser.add_argument("--image-model-dir", type=Path, help="reference weights for the selected image firmware")
    parser.add_argument("--show-config", action="store_true",
                        help="read the selected release and reference model, print the selection, and exit without a board")
    parser.add_argument("--image-replay-model-dir", type=Path, help="reference weights for the firmware mirror model")
    parser.add_argument("--speech-test", type=Path, help="run and verify the complete official speech test directory")
    parser.add_argument("--speech-replay", type=Path, action="append", default=[],
                        help="replay a continuous WAV; repeat to process more than one")
    parser.add_argument("--on-device", action="store_true", help="send the WAV once and process it on PYNQ")
    parser.add_argument("--verify-device", action="store_true", help="compare on-device results with the local integer model")
    parser.add_argument("--speech-events", action="store_true", help="use the continuous-audio keyword model for replay")
    parser.add_argument("--speech-profile", choices=SPEECH_PROFILES,
                        help="select matched firmware, model weights and trigger settings for --speech-replay")
    parser.add_argument("--trigger-config", type=Path, help="keyword trigger profile for continuous replay")
    parser.add_argument("--capture", type=Path, help="write continuous keyword results for scoring")
    parser.add_argument("--speech-batch", type=int, default=16, help="speech requests to queue per send")
    parser.add_argument("--speech-bundle", type=Path, help="integer reference for the selected speech firmware")
    args = parser.parse_args()
    if bool(args.image_test) != bool(args.image_results):
        parser.error("provide both --image-test and --image-results")
    if args.road_locator_device is not None and not args.road_framing:
        parser.error("--road-locator-device requires --road-framing")
    if args.road_no_image_cache and not args.road_framing:
        parser.error("--road-no-image-cache requires --road-framing")
    if args.road_box and args.road_framing != "aerial":
        parser.error("--road-box requires --road-framing aerial")
    if args.road_output != "legacy" and not args.road_framing:
        parser.error("--road-output located requires --road-framing")
    if args.road_max_objects != 1 and not args.road_framing:
        parser.error("--road-max-objects requires --road-framing")
    if args.road_max_objects != 1 and (args.road_framing != "aerial" or args.road_box or args.aerial_visdrone_model):
        parser.error("--road-max-objects currently requires automatic --road-framing aerial")
    if args.aerial_visdrone_model and args.road_framing != "aerial":
        parser.error("--aerial-visdrone-model requires --road-framing aerial")
    if args.road_locator_model and args.road_framing != "aerial":
        parser.error("--road-locator-model requires --road-framing aerial")
    if args.road_locator_model and (args.road_box or args.aerial_visdrone_model):
        parser.error("--road-locator-model cannot be combined with --road-box or --aerial-visdrone-model")
    if args.aerial_target and not args.aerial_visdrone_model:
        parser.error("--aerial-target requires --aerial-visdrone-model")
    if args.road_framing:
        if args.balanced or args.image_test:
            parser.error("--road-framing takes photo paths and uses one pass")
        args.single = args.image_10 = True
        mode = args.road_framing
        default_overlay = AERIAL_OVERLAY if mode == "aerial" else EVENT_OVERLAYS / "image_dashcam_30mhz"
        args.overlay_dir = args.overlay_dir or default_overlay
    image_overlay = args.overlay_dir or (WIDE_IMAGE_OVERLAY if args.image_10 else SHARED_OVERLAY)
    legacy_reference = (HIGH_IMAGE_WEIGHT_DIRS.get(image_overlay.resolve())
                        if args.overlay_dir and args.image_10 else None)
    default_reference = legacy_reference or BENCH / ("cifar10x10_20261204" if args.image_10 else "cifar_mean_20261204")
    release = load_release_config(image_overlay, 10 if args.image_10 else 8, default_reference)
    if args.prefer_resident is not None:
        release["prefer_resident"] = args.prefer_resident == "true"
    args.image_10 = release["image_model"] == "image10"
    image_model = release["image_model"]
    reference_model = args.image_model_dir.resolve() if args.image_model_dir else release["reference_model"]
    if args.show_config or not release["configured"]:
        reference_size, _ = image_reference(reference_model, args.show_config)
        if not release["configured"]:
            release["input_size"] = reference_size
            args.image_10 = release["image_model"] == "image10"
            image_model = release["image_model"]
    if args.show_config:
        if reference_size != release["input_size"]:
            raise ValueError(f"Reference weights use {reference_size}×{reference_size} but release "
                             f"{release['name']} uses {release['input_size']}×{release['input_size']}")
        layout = image_overlay / ("cifar_input10.txt" if image_model == "image10" else "cifar_input.txt")
        layout_size = int(layout.read_text(encoding="ascii").split()[0])
        if layout_size != release["input_size"]:
            raise ValueError(f"Overlay input layout uses {layout_size}×{layout_size} but release "
                             f"{release['name']} uses {release['input_size']}×{release['input_size']}")
        selection = {**release, "overlay_dir": str(release["overlay_dir"]),
                     "reference_model": str(reference_model), "reference_size": reference_size,
                     "bitstream": str(image_overlay / "epv32_pynq.bit"), "input_layout": str(layout)}
        print("Release selection: " + json.dumps(selection, ensure_ascii=False), flush=True)
        return
    road_preparation = None
    road_pixels = None
    if args.road_framing:
        road_preparation = RoadPreparation(
            mode=mode, locator_model=args.road_locator_model, road_box=args.road_box,
            aerial_visdrone_model=args.aerial_visdrone_model, aerial_target=args.aerial_target,
            locator_device=args.road_locator_device, use_image_cache=not args.road_no_image_cache,
            max_objects=args.road_max_objects, road_box_mode=args.road_box_mode)
        road_pixels = road_preparation.prepare
    if not args.inputs and not (args.speech_test or args.speech_replay or args.image_test):
        parser.error("provide at least one image or WAV, --speech-test, --speech-replay, or --image-test")
    if not args.speech_replay and (args.speech_events or args.speech_profile or args.trigger_config
                                   or args.capture or args.on_device):
        parser.error("options for continuous speech such as --speech-profile require --speech-replay")
    if args.verify_device and not args.on_device:
        parser.error("--verify-device requires --on-device")
    event_firmware, speech_bundle, replay_bundle, trigger_config, fpga_dir, profile = speech_options(args)
    if event_firmware is not None and not event_firmware.is_file():
        parser.error(f"Could not find {event_firmware}. Build it with tools/build_shared_inference.ps1.")
    if trigger_config and not trigger_config.is_file():
        parser.error(f"Could not find {trigger_config}.")
    require_device_trigger = profile is not None and args.trigger_config is None
    captures = [args.capture] * len(args.speech_replay)
    if args.capture and len(captures) > 1:
        captures = [args.capture.with_name(f"{args.capture.stem}_{index}{args.capture.suffix}")
                    for index in range(1, len(captures) + 1)]
    sources = [*args.inputs, *args.speech_replay]
    if trigger_config:
        sources.append(trigger_config)
    if args.image_test:
        sources.extend(image_sources(args.image_test))
    inputs = {path.resolve() for path in sources}
    outputs = [path.resolve() for path in (*captures, args.image_results) if path is not None]
    if len(outputs) != len(set(outputs)) or inputs.intersection(outputs):
        parser.error("choose separate files for input, captured windows and image results")
    if args.speech_batch < 1:
        parser.error("--speech-batch must be positive")
    password = os.environ.pop("EPV32_DEMO_PASSWORD", None)
    if password is None:
        parser.error("set EPV32_DEMO_PASSWORD to connect to PYNQ-Z2")
    print(f"Release {release['name']}: model={image_model}, input_size={release['input_size']}, "
          f"prefer_resident={release['prefer_resident']}, reference_model={reference_model}", flush=True)
    board = Board(os.environ.get("EPV32_DEMO_HOST") or "192.168.2.99",
                  os.environ.get("EPV32_DEMO_USER") or "xilinx", password, live_image_clock=30,
                  live_image_folder="epv32-shared", overlay_dir=image_overlay,
                  shared=True, prefer_resident=release["prefer_resident"],
                  event_firmware=event_firmware, edge_wav=args.on_device, fpga_dir=fpga_dir,
                  combine_requests=True)
    try:
        ready = board.run()
        if not ready["shared_firmware"]:
            raise RuntimeError("Expected a shared EPV32 overlay")
        print(f"EPV32 FCLK0={ready['clock_mhz']:.3f} MHz", flush=True)
        if ready["image_sizes"].get(image_model) != release["input_size"]:
            raise ValueError(f"Overlay model {image_model} uses {ready['image_sizes'].get(image_model)} "
                             f"but release {release['name']} uses {release['input_size']}")
        previous = None
        policy = "balanced" if args.balanced else not args.single
        for path in args.inputs:
            input_started = perf_counter()
            model = "kws" if path.suffix.lower() == ".wav" else image_model
            target_supported = None
            if model != "kws" and road_preparation is not None and args.road_max_objects > 1:
                size = ready["image_sizes"].get(model)
                if size is None:
                    raise RuntimeError(f"Model {model} is unavailable on this overlay")
                with path.open("rb") as stream:
                    prepared_objects = road_preparation.prepare_objects(stream, size)
                prepare_done = perf_counter()
                prepare_ms = (prepare_done - input_started) * 1000
                results, reply_times = [], []
                board_started = perf_counter()
                if args.road_submit == "batch":
                    replies = board.run_images([item["pixels"].tobytes() for item in prepared_objects],
                                               adaptive=False, model=model)
                    results = [require_result(response) for response, _ in replies]
                    reply_times = [reply_ms for _, reply_ms in replies]
                else:
                    for item in prepared_objects:
                        started = perf_counter()
                        result = require_result(board.run(image=item["pixels"].tobytes(),
                                                          adaptive=False, model=model))
                        results.append(result)
                        reply_times.append((perf_counter() - started) * 1000)
                board_submit_ms = (perf_counter() - board_started) * 1000
                cumulative_board_ms = 0.
                for object_index, (item, result, board_ms) in enumerate(
                        zip(prepared_objects, results, reply_times, strict=True)):
                    if args.road_submit == "batch":

                        cumulative_board_ms = board_ms
                    else:

                        cumulative_board_ms += board_ms
                    selection = item["selection"]
                    prediction = result["prediction"]
                    road = decide_road(selection, prediction, manual=bool(selection.get("manual")))
                    response = {
                        "input": path.name, "model": model, "object_index": object_index,
                        "object_count": len(prepared_objects), "label": IMAGE_CLASSES[prediction],
                        "passes": result["inference_count"], "cycles": result["image_cycles"],
                        "scores": result["final_scores"], "prepare_ms": round(prepare_ms, 3),
                        "road_submit": args.road_submit,
                        "board_request_ms": round(board_ms, 3),
                        "elapsed_ms": round(prepare_ms + cumulative_board_ms, 3),
                        "road": road, "road_status": road["status"],
                        "road_vehicle_type": road["vehicle_type"],
                        "road_reported_vehicle": road["report_vehicle"],
                        "road_located": road["located"],
                    }
                    if args.timings:
                        response.update({f"road_{key}": round(value, 3)
                                         for key, value in road_preparation.last_timings.items()})
                        for key in ("axi_upload_ms", "arm_wait_ms", "axi_read_ms"):
                            if key in result:
                                response[key] = result[key]
                    if object_index == 0 and (model != previous or result["switch"]["firmware_written"]):
                        print(f"Firmware {model}: ARM {result['switch']['load_ms']:.3f} ms", flush=True)
                    print(json.dumps(response, ensure_ascii=False), flush=True)
                previous = model
                print(json.dumps({"input": path.name, "model": model,
                                  "object_count": len(prepared_objects),
                                  "classification_calls": len(prepared_objects),
                                  "road_submit": args.road_submit,
                                  "board_submit_ms": round(board_submit_ms, 3),
                                  "whole_request_ms": round((perf_counter() - input_started) * 1000, 3)},
                                 ensure_ascii=False), flush=True)
                continue
            if model == "kws":
                features = features_from_wav(path).tobytes()
                started = perf_counter()
                result = require_result(board.run_keyword(features, model=model))
                scores, cycles = result["scores"], result["cycles"]
                label, passes = KEYWORD_CLASSES[result["prediction"]], 1
            else:
                size = ready["image_sizes"].get(model)
                if size is None:
                    raise RuntimeError(f"Model {model} is unavailable on this overlay")
                with path.open("rb") as stream:
                    if road_pixels:
                        pixels, target_supported = road_pixels(stream, size)
                    else:
                        pixels = image_features(stream, size)
                started = perf_counter()
                result = require_result(board.run(image=pixels.tobytes(), adaptive=policy, model=model))
                scores, cycles = result["final_scores"], result["image_cycles"]
                label, passes = IMAGE_CLASSES[result["prediction"]], result["inference_count"]
            done = perf_counter()
            switch = result["switch"]
            if model != previous or switch["firmware_written"]:
                print(f"Firmware {model}: ARM {switch['load_ms']:.3f} ms, "
                      f"computer {(done - started) * 1000:.3f} ms (switch and result)", flush=True)
                previous = model
            response = {"input": path.name, "model": model, "label": label,
                        "passes": passes, "cycles": cycles, "scores": scores,
                        "elapsed_ms": round((done - input_started) * 1000, 3)}
            if args.timings:
                response["prepare_ms"] = round((started - input_started) * 1000, 3)
                response["board_request_ms"] = round((done - started) * 1000, 3)
                if model != "kws" and road_preparation is not None:
                    response.update({f"road_{key}": round(value, 3)
                                     for key, value in road_preparation.last_timings.items()})
                for key in ("axi_upload_ms", "arm_wait_ms", "axi_read_ms"):
                    if key in result:
                        response[key] = result[key]
            if target_supported is not None:
                wanted_label = "automobile" if args.aerial_target == "car" else "truck"
                response["target"] = args.aerial_target
                response["target_confirmed"] = target_supported and label == wanted_label
            if model != "kws" and road_preparation is not None and args.road_output == "located":
                selection = road_preparation.last_selection
                road = decide_road(selection, result["prediction"], manual=bool(selection.get("manual")))
                response["road"] = road
                response["road_status"] = road["status"]
                response["road_vehicle_type"] = road["vehicle_type"]
                response["road_reported_vehicle"] = road["report_vehicle"]
                response["road_located"] = road["located"]
            print(json.dumps(response, ensure_ascii=False), flush=True)
        if args.speech_test is not None:
            require_result(board.select_model("kws"))
            evaluate_speech(board, args.speech_test, speech_bundle, args.speech_batch)
        if profile:
            print(f"Speech profile: {profile}", flush=True)
        for recording, capture in zip(args.speech_replay, captures, strict=True):
            model = "kws_events" if event_firmware else "kws"
            if args.on_device:
                from kws_edge_wav import replay_edge_wav
                replay_edge_wav(board, recording, trigger_config, capture, program=model,
                                bundle=replay_bundle if args.verify_device else None,
                                require_device_trigger=require_device_trigger)
            else:
                selected = require_result(board.select_model(model))
                if not selected["continuous_keyword"]:
                    raise RuntimeError("Selected keyword firmware does not support continuous requests")
                if require_device_trigger and selected.get("event_profile") != json.loads(
                        trigger_config.read_text(encoding="utf-8")):
                    raise RuntimeError("Trigger settings differ from the selected keyword firmware")
                replay_speech(board, recording, replay_bundle, args.speech_batch, trigger_config,
                              capture, selected["program"], event_profile=selected.get("event_profile"))
        if args.image_test:
            mode = "balanced" if args.balanced else "single" if args.single else "adaptive"
            bundle = reference_model
            size, reference = image_reference(bundle, True)
            if ready["image_sizes"].get(image_model) != size:
                raise ValueError(f"Reference weights use {size}×{size} but selected {image_model} "
                                 f"uses {ready['image_sizes'].get(image_model)}")
            threshold, selected = select_shared_image(board, size, mode)
            replay_bundle_dir = args.image_replay_model_dir
            if replay_bundle_dir is None and args.overlay_dir and mode == "balanced" and size == 10:
                replay_bundle_dir = REPLAY_WEIGHT_DIRS.get(args.overlay_dir.resolve())
            replay_reference = image_replay_reference(selected, mode, replay_bundle_dir)
            with results_writer(args.image_results, True) as writer:
                evaluate_firmware(args.image_test, None, writer, board, 32, reference, ready["clock_mhz"],
                                  mode, size, threshold, selected["model_sequence"], replay_reference)
    finally:
        board.close()


if __name__ == "__main__":
    main()
