"""Measure switching and the first inference after each switch on the shared FPGA."""

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
import csv
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from eval_cifar_board import Board, ROOT, image_features, int8_parameters, load_head, load_model, reference_scores
from eval_cifar_flip import SHARED_OVERLAY, image_reference
from release_config import load_release_config
from kws_data import features_from_wav
from kws_model import forward_int8
from run_shared_inference import SPEECH_BUNDLE, require_result
from train_kws import load_quant_bundle


class SwitchMeasurementBoard(Board):

    def exchange(self, command):
        parts = command.split(" ", 3)
        self.actions.append(" ".join(parts[:3]) if parts[0] == "infer" else parts[0])
        return super().exchange(command)


def example_inputs(image_sizes, overlay):
    bench = ROOT / "03_实验与结果/results/bench"
    photo = ROOT / "demo/pynq_z2/deer_test26.png"
    inputs = {}
    for name, folder, margin in (("image", "cifar_mean_20261204", 2), ("image10", "cifar10x10_20261204", 3)):
        if name not in image_sizes:
            continue
        path = load_release_config(overlay)["reference_model"] if name == "image10" else bench/folder
        _, reference = image_reference(path, True)
        pixels = input_features(photo, image_sizes[name])
        scores = reference(np.stack([pixels, pixels[:, ::-1]])).astype(np.int16)
        best = np.sort(scores[0])[-2:]
        final = scores.sum(axis=0) if best[1] - best[0] <= margin else scores[0]
        inputs[name] = [(photo, final.tolist())]
    clips = sorted((bench / "kws/samples/wavs").glob("*/*.wav"))
    features = np.stack([features_from_wav(clip) for clip in clips])
    weights, _, _ = load_quant_bundle(SPEECH_BUNDLE)
    scores, _ = forward_int8(features, weights)
    inputs["kws"] = [(clip, result.tolist()) for clip, result in zip(clips, scores, strict=True)]
    return inputs


def input_features(path, size=None):
    if size is None:
        return features_from_wav(path)
    with path.open("rb") as stream:
        return image_features(stream, size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cycles", type=int, default=12, help="six directed model changes per cycle")
    parser.add_argument("--two-clips", action="store_true", help="repeat the same two WAV files in each cycle")
    parser.add_argument("--overlay-dir", type=Path, default=SHARED_OVERLAY)
    parser.add_argument("--resident-file", type=Path, help="use a resident program linked for the selected overlay")
    parser.add_argument("--separate-firmware", action="store_true", help="load each independent program for comparison")
    parser.add_argument("--one-request", action="store_true", help="select and classify in the same request")
    args = parser.parse_args()
    if args.cycles < 1:
        parser.error("--cycles must be positive")
    board = SwitchMeasurementBoard(os.environ.get("EPV32_DEMO_HOST") or "192.168.2.99",
                  os.environ.get("EPV32_DEMO_USER") or "xilinx", os.environ.pop("EPV32_DEMO_PASSWORD"),
                  live_image_clock=30, folder="epv32-shared", overlay_dir=args.overlay_dir, shared=True,
                  prefer_resident=not args.separate_firmware, combine_requests=args.one_request)
    board.actions = []
    if args.resident_file:
        if args.separate_firmware:
            parser.error("--resident-file cannot be used with --separate-firmware")
        board.resident_binary = args.resident_file
    sequence = ("image", "image10", "kws", "image10", "image", "kws")
    try:
        startup = perf_counter()
        status = board.run()
        print(f"Initial connection and preparation: {perf_counter()-startup:.3f} s", flush=True)
        print(f"FPGA clock {status['clock_mhz']:.5f} MHz, native word writer {status.get('native_word_writer', False)}",
              flush=True)
        resident = status.get("resident_firmware", False)
        print(f"Resident firmware {resident}", flush=True)
        image_sizes = status["image_sizes"]
        inputs = example_inputs(image_sizes,args.overlay_dir)
        if args.two_clips:
            inputs["kws"] = inputs["kws"][:2]
        if "image10" not in image_sizes:
            sequence = ("image", "kws") * 3
        writes = 0
        for model in inputs:
            writes += require_result(board.select_model(model))["firmware_written"]
        print(f"Program writes during initial selection: {writes}", flush=True)
        previous = "kws"
        counts = dict.fromkeys(inputs, 0)
        preprocess_times, request_times, file_times = [], [], []
        with args.output.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(("previous", "model", "input", "arm_switch_ms", "computer_switch_ms",
                             "first_request_ms", "switch_and_result_ms", "core_cycles", "prediction",
                             "firmware_written", "core_request_id", "preprocess_ms", "file_to_result_ms",
                             "source", "commands", "exchanges", "first_scores", "result_scores"))
            last_id = 0
            for model in sequence * args.cycles:
                path, expected = inputs[model][counts[model] % len(inputs[model])]
                counts[model] += 1
                board.actions.clear()
                start = perf_counter()
                switched = None
                if not args.one_request:
                    switched = require_result(board.select_model(model))
                preprocess_start = perf_counter()
                frame = input_features(path, image_sizes.get(model)).tobytes()
                sent = perf_counter()
                speech = model == "kws"
                target = model if args.one_request else None
                reply = require_result(board.run_keyword(frame, model=target) if speech else
                                       board.run(image=frame, adaptive=True, model=target))
                done = perf_counter()
                if args.one_request:
                    switched = reply["switch"]
                scores = reply["scores"] if speech else reply["final_scores"]
                if scores != expected or reply["prediction"] != expected.index(max(expected)):
                    raise RuntimeError(f"{previous} -> {model}, {path.name}: scores or class differ")
                current_id = reply["core_request_id"]
                if resident and (switched["firmware_written"] or current_id != last_id + 1):
                    raise RuntimeError(f"Resident program restarted at {previous} -> {model}, request {current_id}")
                last_id = current_id
                preprocess_ms = (sent - preprocess_start) * 1000
                file_ms = (done - start) * 1000
                request_ms = file_ms - preprocess_ms
                preprocess_times.append(preprocess_ms)
                request_times.append(request_ms)
                file_times.append(file_ms)
                switch_ms = "" if args.one_request else f"{(preprocess_start - start) * 1000:.3f}"
                first_ms = "" if args.one_request else f"{(done - sent) * 1000:.3f}"
                writer.writerow((previous, model, path.name, f"{switched['load_ms']:.3f}", switch_ms, first_ms,
                                 f"{request_ms:.3f}", reply["cycles" if speech else "image_cycles"],
                                 reply["prediction"], int(switched["firmware_written"]), current_id,
                                 f"{preprocess_ms:.3f}", f"{file_ms:.3f}", path.relative_to(ROOT).as_posix(),
                                 " / ".join(board.actions), len(board.actions), reply["scores"], scores))
                previous = model
        print(f"{sum(counts.values())} switches and predictions verified", flush=True)
        for label, measurements in (("Input preprocessing", preprocess_times),
                                    ("Switch and result, excluding preprocessing", request_times),
                                    ("File to result, including preprocessing", file_times)):
            print(f"{label}: median {np.median(measurements):.3f} ms, "
                  f"p95 {np.percentile(measurements, 95):.3f} ms", flush=True)
    finally:
        board.close()


if __name__ == "__main__":
    main()
