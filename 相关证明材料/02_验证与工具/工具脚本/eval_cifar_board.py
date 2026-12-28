"""Compare uploaded CIFAR-10 images with independent Python INT8 inference."""

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
import csv
from io import BytesIO
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import numpy as np

from autotile.parser import load_model
from train_cifar_int8 import forward_int8


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "demo/pynq_z2"))
from tools.cifar_quadrants import int8_parameters, load_head, load_pair_refiners, load_pet_amendment, scores_from_features
from server import Board, image_features

CONVOLUTION_COUNTS = tuple(f"conv{layer}_{metric}" for layer in (1, 2)
                           for metric in ("vector_words", "vector_macs", "vector_stalls"))


def request_images(board, inputs, batch_size, adaptive=None):
    if batch_size == 1:
        for pixels in inputs:
            started = perf_counter()
            response = board.run(image=pixels, adaptive=adaptive)
            yield response, (perf_counter() - started) * 1000
    else:
        for offset in range(0, len(inputs), batch_size):
            yield from board.run_images(inputs[offset:offset + batch_size], adaptive=adaptive)


def reference_scores(pixels, parameters, head=None, pet_amendment=None, pair_refiners=None):
    network_input = pixels.transpose(0, 3, 1, 2) / 127
    if head is None:
        return forward_int8(network_input, parameters)
    _, layers = forward_int8(network_input, parameters, want_layers=True)
    return scores_from_features(layers["l2"], head, pet_amendment, pair_refiners)


def main():
    import pyarrow.parquet as pq

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="CIFAR-10 parquet from uoft-cs/cifar10")
    parser.add_argument("--clock-mhz", type=float, required=True)
    parser.add_argument("--expected-clock-mhz", type=float, help="required measured clock, rounded to 0.001 MHz")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights", type=Path, help="the INT8 weight header used by the board")
    parser.add_argument("--quadrant-head", type=Path,
                        help="compare with this INT8 four-quadrant classifier")
    parser.add_argument("--indices", type=Path,
                        help="read only the image indices in the first column of this CSV")
    parser.add_argument("--limit", type=int, help="evaluate the first N inputs")
    parser.add_argument("--request-batch", type=int, default=1,
                        help="queue this many images on the same SSH channel before waiting for results")
    parser.add_argument("--live-image-folder", help="select a named image firmware on PYNQ-Z2")
    parser.add_argument("--overlay-dir", type=Path, help="upload and load the overlay before evaluating")
    args = parser.parse_args()
    if args.limit is not None and (args.limit < 1 or args.indices is not None):
        parser.error("--limit must be positive and cannot be combined with --indices")
    if args.request_batch < 1:
        parser.error("--request-batch must be positive")

    model = load_model(str(args.weights or ROOT / "03_实验与结果/结构化记录/cifar10_int8.json"), str(ROOT))
    parameters = int8_parameters(model.graph)
    size = model.graph.input_shape[0]
    head = load_head(args.quadrant_head) if args.quadrant_head else None
    pet_amendment = load_pet_amendment(args.quadrant_head) if args.quadrant_head else None
    pair_refiners = load_pair_refiners(args.quadrant_head) if args.quadrant_head else None
    if head is not None and model.graph.input_shape not in ((8, 8, 16), (10, 10, 16), (12, 12, 16)):
        parser.error("--quadrant-head requires 8 × 8, 10 × 10 or 12 × 12 CIFAR convolution weights")
    builtin = np.asarray(model.test_inputs, dtype=np.int8).reshape(-1, size, size, 16)
    expected = forward_int8(builtin[:, :, :, :3].transpose(0, 3, 1, 2) / 127, parameters)
    np.testing.assert_array_equal(expected, model.expected_logits)

    indices = None
    if args.indices:
        with args.indices.open(encoding="utf-8") as csv_file:
            indices = {int(row["index"]) for row in csv.DictReader(csv_file)}
        if not indices:
            parser.error("--indices contains no images")
    elif args.limit:
        indices = range(args.limit)
    board = Board(os.environ.get("EPV32_DEMO_HOST") or "192.168.2.99",
                  os.environ.get("EPV32_DEMO_USER") or "xilinx",
                  os.environ.pop("EPV32_DEMO_PASSWORD"), live_image_clock=args.clock_mhz,
                  live_image_folder=args.live_image_folder, overlay_dir=args.overlay_dir)
    total = correct = score_differences = 0
    board_cycles = []
    request_times = []
    try:
        status = board.run()
        clock = status["clock_mhz"]
        if args.expected_clock_mhz is not None and round(clock, 3) != round(args.expected_clock_mhz, 3):
            raise RuntimeError(f"Board reported {clock:.5f} MHz, expected {args.expected_clock_mhz:.5f} MHz")
        if status["image_size"] != size:
            raise RuntimeError(f"Board expects {status['image_size']} × {status['image_size']}, "
                               f"weights expect {size} × {size}")
        continuous = status.get("continuous_image", False)
        started_batch = perf_counter()
        offset = 0
        with args.output.open("w", encoding="utf-8", newline="") as result_file:
            writer = csv.writer(result_file)
            writer.writerow(["index", "label", "prediction", "conv1_cycles", "conv2_cycles",
                             "pool_fc_cycles", "cycles", "request_ms", "score_differences",
                             "image_id", "axi_upload_ms", "arm_wait_ms", "axi_read_ms", *CONVOLUTION_COUNTS,
                             *(f"score_{index}" for index in range(10))])
            for batch in pq.ParquetFile(args.dataset).iter_batches(batch_size=256, columns=["img", "label"]):
                rows = [(index, row) for index, row in enumerate(batch.to_pylist(), offset)
                        if indices is None or index in indices]
                offset += batch.num_rows
                if not rows:
                    continue
                inputs = [image_features(BytesIO(row["img"]["bytes"]), size).tobytes() for _, row in rows]
                pixels = np.frombuffer(b"".join(inputs), dtype=np.int8).reshape(-1, size, size, 3)
                reference = reference_scores(pixels, parameters, head, pet_amendment, pair_refiners)
                responses = request_images(board, inputs, args.request_batch)
                for (index, row), scores, (response, request_ms) in zip(rows, reference, responses, strict=True):
                    if response.get("error"):
                        raise RuntimeError(response["error"])
                    image_id = response.get("image_id")
                    if continuous and image_id != total + 1:
                        raise RuntimeError(f"Image {index} returned request number {image_id}, expected {total + 1}")
                    actual = np.asarray(response["scores"])
                    differences = int(np.count_nonzero(actual != scores))
                    label, prediction = row["label"], response["prediction"]
                    cycles = response["autotile_cycles"]
                    writer.writerow([index, label, prediction, *response["autotile_layers"], cycles,
                                     f"{request_ms:.3f}", differences, image_id,
                                     *(response.get(name) for name in ("axi_upload_ms", "arm_wait_ms", "axi_read_ms")),
                                     *(response.get(name) for name in CONVOLUTION_COUNTS),
                                     *actual])
                    if differences and not score_differences:
                        print(f"First differing image {index}: board {actual}, Python {scores}", flush=True)
                    total += 1
                    correct += label == prediction
                    score_differences += differences
                    board_cycles.append(cycles)
                    request_times.append(request_ms)
                result_file.flush()
                print(f"{total} images, {correct} correct, {score_differences} differing scores", flush=True)
                if indices is not None and total == len(indices):
                    break
        batch_seconds = perf_counter() - started_batch
    finally:
        board.close()

    if indices is not None and total != len(indices):
        raise ValueError(f"Found {total} of {len(indices)} requested images")
    latency = "host request" if args.request_batch == 1 else "from batch submission to reply"
    print(f"{clock:.5f} MHz, {correct}/{total} correct ({100 * correct / total:.2f}%), "
          f"{score_differences}/{total * 10} differing scores, "
          f"median {median(board_cycles):.0f} cycles, {median(board_cycles) / clock / 1000:.3f} ms on board, "
          f"{latency} median {median(request_times):.3f} ms, "
          f"p95 {np.percentile(request_times, 95):.3f} ms", flush=True)
    print(f"Batch elapsed {batch_seconds:.3f} s ({total / batch_seconds:.2f} images/s, "
          "including preparation and integer comparison)", flush=True)
    return int(score_differences != 0)


if __name__ == "__main__":
    sys.exit(main())
