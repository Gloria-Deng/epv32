"""Run a CIFAR-10 model with an optional second inference on a horizontal flip."""

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
from contextlib import contextmanager
import csv
from functools import partial
from io import BytesIO
import os
from pathlib import Path
from statistics import median, quantiles
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np

from cifar_pixels import area_pixels, quantized_pixels
from eval_cifar_board import (Board, ROOT, image_features, int8_parameters, load_head, load_pair_refiners, load_pet_amendment,
                              load_model, reference_scores, request_images)


MODEL = ROOT / "03_实验与结果/results/bench/cifar_mean_20261204"
OVERLAY = ROOT / "03_实验与结果/results/pynq_z2/cifar_pool4_30mhz"
SHARED_OVERLAY = ROOT / "03_实验与结果/results/pynq_z2/release_30mhz"


MARGIN = 2
CLASSES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")


def is_dataset(path):
    return path.suffix.lower() in (".parquet", ".npz") or path.name.endswith("_data.npy")


def labels_for_array(path):
    return path.with_name(path.name.removesuffix("_data.npy") + "_labels.npy")


def image_sources(path):
    return (path, labels_for_array(path)) if path.name.endswith("_data.npy") else (path,)


def array_batches(images, labels, limit, size):
    if labels.ndim != 1 or images.shape != (len(labels), 32, 32, 3) or images.dtype != np.uint8:
        raise ValueError("Expected matching CIFAR labels and 32 by 32 byte RGB images")
    images = images[:limit]
    for start in range(0, len(images), 256):
        rgb = images[start:start + 256].transpose(0, 3, 1, 2)
        pixels = quantized_pixels(area_pixels(rgb, size)).transpose(0, 2, 3, 1)
        yield pixels, labels[start:start + len(rgb)].tolist()


def image_batches(path, limit, size):
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as dataset:
            yield from array_batches(dataset["images"], dataset["labels"], limit, size)
        return
    if path.name.endswith("_data.npy"):
        data = np.load(path, mmap_mode="r", allow_pickle=False)
        labels = np.load(labels_for_array(path), allow_pickle=False)
        yield from array_batches(data, labels, limit, size)
        return
    if path.suffix.lower() != ".parquet":
        with path.open("rb") as stream:
            yield image_features(stream, size)[None], [None]
        return
    import pyarrow.parquet as pq

    remaining = limit
    for batch in pq.ParquetFile(path).iter_batches(batch_size=256, columns=["img", "label"]):
        if remaining is not None:
            batch = batch.slice(0, remaining)
            remaining -= batch.num_rows
        images = batch.column("img").to_pylist()
        pixels = np.stack([image_features(BytesIO(row["bytes"]), size) for row in images])
        yield pixels, batch.column("label").to_pylist()
        if remaining == 0:
            return


def board_scores(board, pixels, indices, first_id, batch_size, phase):
    started = perf_counter()
    inputs = [image.tobytes() for image in pixels]
    responses = request_images(board, inputs, batch_size)
    cycles = 0
    scores = []
    for request_id, (index, (reply, _)) in enumerate(zip(indices, responses, strict=True), first_id):
        if reply.get("error"):
            raise RuntimeError(f"Image {index}, {phase}: {reply['error']}")
        if reply.get("image_id") != request_id:
            raise RuntimeError(f"Image {index}, {phase}: board returned request {reply.get('image_id')}, "
                               f"expected {request_id}")
        scores.append(reply["scores"])
        cycles += reply["autotile_cycles"]
    return np.asarray(scores, dtype=np.int16), cycles, perf_counter() - started


def margins(scores):
    highest = np.partition(scores, -2, axis=1)[:, -2:]
    return highest[:, 1] - highest[:, 0]


def classify(pixels, indices, infer, threshold):
    original = infer(pixels, indices, "original").astype(np.int16, copy=False)
    gap = margins(original)
    selected = np.flatnonzero(gap <= threshold)
    fused = original.copy()
    flipped = None
    if selected.size:
        flipped = infer(pixels[selected, :, ::-1, :], indices[selected], "flip")
        fused[selected] += flipped
    return original, gap, selected, flipped, fused


def print_class_results(outcomes):
    print("Class       images  first  final  corrected  regressed  most common final error")
    for label, transitions in enumerate(outcomes):
        samples = int(transitions.sum())
        if not samples:
            continue
        before = int(transitions[label].sum())
        after_by_class = transitions.sum(axis=0)
        after = int(after_by_class[label])
        unchanged_correct = int(transitions[label, label])
        after_by_class[label] = 0
        wrong = int(after_by_class.argmax())
        confusion = f"{CLASSES[wrong]} ({after_by_class[wrong]})" if after_by_class[wrong] else "-"
        print(f"{CLASSES[label]:<10} {samples:>6} {before:>6} {after:>6} "
              f"{after - unchanged_correct:>10} {before - unchanged_correct:>10}  {confusion}")


def evaluate(path, limit, writer, board, batch_size, reference, clock, size, threshold):
    total = flipped_count = original_correct = fused_correct = fixed = broken = cycles = 0
    outcomes = np.zeros((len(CLASSES),) * 3, dtype=np.int64)
    requests = 0
    board_seconds = 0.0

    def infer(pixels, indices, phase):
        nonlocal cycles, requests, board_seconds
        if board is None:
            return reference(pixels)
        scores, counts, seconds = board_scores(board, pixels, indices, requests + 1, batch_size, phase)
        cycles += counts
        requests += len(indices)
        board_seconds += seconds
        if reference is not None:
            expected = reference(pixels)
            different = np.flatnonzero(np.any(scores != expected, axis=1))
            if different.size:
                row = different[0]
                raise RuntimeError(f"Image {indices[row]}, {phase}: board {scores[row].tolist()}, "
                                   f"Python {expected[row].tolist()}")
        return scores

    started = perf_counter()
    for pixels, labels in image_batches(path, limit, size):
        indices = np.arange(total, total + len(labels))
        original, gaps, selected, flipped, fused = classify(pixels, indices, infer, threshold)
        mirrored = dict(zip(selected, flipped)) if flipped is not None else {}
        for position, (index, label) in enumerate(zip(indices, labels, strict=True)):
            first_prediction = int(original[position].argmax())
            prediction = int(fused[position].argmax())
            flip_scores = mirrored.get(position)
            if label is not None:
                outcomes[label, first_prediction, prediction] += 1
                first_right, right = first_prediction == label, prediction == label
                original_correct += first_right
                fused_correct += right
                fixed += right and not first_right
                broken += first_right and not right
            if writer is not None:
                writer.writerow([index, label, gaps[position], int(flip_scores is not None), first_prediction,
                                 prediction, *original[position], *([""] * 10 if flip_scores is None else flip_scores),
                                 *fused[position]])
            if label is None:
                print(f"Original scores {original[position].tolist()} ({CLASSES[first_prediction]})")
                if flip_scores is not None:
                    print(f"Flipped scores {flip_scores.tolist()}")
                print(f"Final scores    {fused[position].tolist()} ({CLASSES[prediction]})")
                print(f"First-pass margin {gaps[position]}")
        flipped_count += len(selected)
        total += len(labels)
    if not total:
        raise ValueError("No images found in the input")
    seconds = perf_counter() - started
    if is_dataset(path):
        print(f"Accuracy {original_correct}/{total} ({original_correct / total:.2%}) -> "
              f"{fused_correct}/{total} ({fused_correct / total:.2%}), {fixed} corrected, {broken} regressed")
        print_class_results(outcomes)
    print(f"Second inference {flipped_count}/{total} ({flipped_count / total:.2%}), margin <= {threshold}")
    mode = "Python"
    if board is not None:
        mode = "board and Python verification" if reference is not None else "board"
    print(f"Elapsed {seconds:.3f} s ({total / seconds:.2f} images/s), including input and output in {mode} mode")
    if board is not None:
        print(f"{requests} board calls at {clock:.3f} MHz, FPGA compute {cycles:,} cycles ({cycles / clock / 1e6:.6f} s), "
              f"requests and replies {board_seconds:.3f} s (overlay setup excluded)")
        if reference is not None:
            print(f"Verified {requests * 10} board scores against Python")


def evaluate_firmware(path, limit, writer, board, batch_size, reference, clock, mode, size, threshold,
                      previous_id=0, replay_reference=None):
    timings = {1: [], 2: []}
    cycles = {1: [], 2: []}
    outcomes = np.zeros((len(CLASSES),) * 3, dtype=np.int64)
    adaptive = mode != "single"
    request_mode = "balanced" if mode == "balanced" else adaptive
    total = correct = 0
    elapsed = perf_counter()
    def reference_pass(images, indices, phase):
        if phase == "flip" and replay_reference is not None:
            return replay_reference(images)
        return reference(images)

    for pixels, labels in image_batches(path, limit, size):
        if reference is not None:
            indices = np.arange(len(labels))
            first, gaps, _, _, final = classify(pixels, indices, reference_pass, threshold if adaptive else -1)
        responses = request_images(board, [image.tobytes() for image in pixels], batch_size, request_mode)
        for position, (label, (reply, request_ms)) in enumerate(zip(labels, responses, strict=True)):
            if reply.get("error"):
                raise RuntimeError(f"Image {total}: {reply['error']}")
            previous_id = previous_id % 0x7FFFFFFF + 1
            if reply["image_id"] != previous_id:
                raise RuntimeError(f"Image {total}: wrong request number {reply['image_id']}")
            original, fused = reply["scores"], reply["final_scores"]
            count, gap = reply["inference_count"], reply["margin"]
            if reference is not None and (
                original != first[position].tolist() or fused != final[position].tolist()
                or gap != gaps[position] or count != 1 + (adaptive and gap <= threshold)
                or reply["prediction"] != int(final[position].argmax())
                or (replay_reference is not None and reply.get("firmware_prediction") != reply["prediction"])
            ):
                raise RuntimeError(f"Image {total}: firmware and integer reference differ")
            timings[count].append(request_ms)
            cycles[count].append(reply["image_cycles"])
            first_prediction = int(np.argmax(original))
            prediction = reply["prediction"]
            if label is not None:
                correct += prediction == label
                outcomes[label, first_prediction, prediction] += 1
            mirrored = [b - a for a, b in zip(original, fused, strict=True)] if count == 2 else [""] * 10
            if writer is not None:
                writer.writerow([total, label, gap, int(count == 2), first_prediction, prediction,
                                 *original, *mirrored, *fused, reply["image_id"], count,
                                 reply["autotile_cycles"], reply["mirror_cycles"], reply["image_cycles"],
                                 f"{request_ms:.3f}", reply["axi_upload_ms"], reply["arm_wait_ms"], reply["axi_read_ms"],
                                 *reply["autotile_layers"]])
            if label is None:
                print(f"Image {reply['image_id']}, passes {count}, first-pass margin {gap}")
                print(f"Original scores {original} ({CLASSES[first_prediction]})")
                print(f"Final scores    {fused} ({CLASSES[prediction]})")
            total += 1
    elapsed = perf_counter() - elapsed
    if not total:
        raise ValueError("No images found in the input")
    if is_dataset(path):
        print(f"Accuracy {correct}/{total} ({correct / total:.2%})")
        print_class_results(outcomes)
    all_cycles = cycles[1] + cycles[2]
    print(f"Firmware mean {np.mean(all_cycles):.2f} cycles ({np.mean(all_cycles) / clock / 1000:.4f} ms), "
          f"p95 {np.percentile(all_cycles, 95):g} cycles")
    for count in (1, 2):
        if timings[count]:
            measurements = timings[count]
            p95 = quantiles(measurements, n=100, method="inclusive")[94] if len(measurements) > 1 else measurements[0]
            print(f"{count} pass(es): {len(measurements)} images, {median(cycles[count]):g} median firmware cycles, "
                  f"{median(measurements):.3f} ms median reply, {p95:.3f} ms p95")
    print(f"{total} requests at {clock:.3f} MHz, elapsed {elapsed:.3f} s ({total / elapsed:.2f} images/s), "
          f"queue size {batch_size}")


def calibrate(path, reference, size):
    import pyarrow.parquet as pq
    from train_cifar_quadrants import split_indices

    images = pq.read_table(path, columns=["img"])
    if len(images) != 50_000:
        raise ValueError("Calibration requires the 50,000-image CIFAR-10 training split")
    validation, train = split_indices(len(images))

    def pixels_at(indices):
        rows = images.take(indices.tolist()).column("img").to_pylist()
        return np.stack([image_features(BytesIO(row["bytes"]), size) for row in rows])

    calibration = train[:2048]
    budget = len(calibration) // 4
    gaps = margins(reference(pixels_at(calibration)).astype(np.int16))
    counts = np.bincount(gaps).cumsum()
    eligible = np.flatnonzero(counts <= budget)
    threshold = int(eligible[-1]) if eligible.size else -1
    triggered = int(np.count_nonzero(gaps <= threshold))
    next_triggered = int(np.count_nonzero(gaps <= threshold + 1))
    print(f"Calibration budget 25%, margin <= {threshold}: {triggered}/{len(calibration)} "
          f"({triggered / len(calibration):.2%}); at {threshold + 1}: {next_triggered}/{len(calibration)}")

    def infer(pixels, _indices, _phase):
        return np.concatenate([reference(pixels[start:start + 256]) for start in range(0, len(pixels), 256)])

    labels = np.array(pq.read_table(path, columns=["label"]).take(validation.tolist()).column("label"))
    original, _, selected, _, fused = classify(pixels_at(validation), validation.numpy(), infer, threshold)
    first_right = original.argmax(1) == labels
    right = fused.argmax(1) == labels
    print(f"Validation {first_right.sum()}/{len(labels)} -> {right.sum()}/{len(labels)}, "
          f"{np.count_nonzero(right & ~first_right)} corrected, {np.count_nonzero(first_right & ~right)} regressed")
    print(f"Second inference {len(selected)}/{len(labels)} ({len(selected) / len(labels):.3%})")


def image_reference(model_dir, verify):
    model = load_model(str(model_dir / "cifar_int8.h"), str(ROOT))
    reference = None
    if verify:
        head_path = model_dir / "cifar_quadrants.npz"
        reference = partial(reference_scores, parameters=int8_parameters(model.graph),
                            head=load_head(head_path), pet_amendment=load_pet_amendment(head_path),
                            pair_refiners=load_pair_refiners(head_path))
    return model.graph.input_shape[0], reference


def select_shared_image(board, size, mode, margin=None):
    selected = board.select_model("image10" if size > 8 else "image")
    if selected.get("error"):
        raise RuntimeError(selected["error"])
    if selected["image_size"] != size or not board.ready.get("continuous_image"):
        raise RuntimeError(f"Expected a continuous {size}×{size} image overlay")
    if not board.ready.get("adaptive_image"):
        raise RuntimeError("Expected the overlay built with --adaptive-image")
    if mode == "balanced":
        if margin is not None and margin != selected["balanced_margin"]:
            raise ValueError(f"Expected mirror margin {margin}, firmware uses {selected['balanced_margin']}")
        margin = selected["balanced_margin"]
    if margin is None:
        margin = 3 if size > 8 else MARGIN
    return margin, selected


def image_replay_reference(selected, mode, model_dir):
    scale = selected.get("secondary_scale_q16", 0)
    if mode != "balanced":
        return None
    if not scale:
        if model_dir is not None:
            raise ValueError("The selected image firmware uses its first model for both passes")
        return None
    size, reference = image_reference(model_dir or ROOT / "03_实验与结果/results/bench/image_learning_20261204/candidate", True)
    if size != selected["image_size"]:
        raise ValueError("Both image models must use the same input size")

    def second_pass(pixels):
        return ((reference(pixels).astype(np.int32) * scale + 32768) >> 16).astype(np.int16)

    return second_pass


@contextmanager
def results_writer(path, firmware):
    if path is None:
        yield None
        return
    temporary = NamedTemporaryFile(mode="w", newline="", encoding="utf-8", dir=path.parent,
                                  prefix=f".{path.name}.", delete=False)
    pending = Path(temporary.name)
    try:
        with temporary as stream:
            writer = csv.writer(stream)
            columns = ["index", "label", "margin", "flipped", "original_prediction", "final_prediction",
                       *(f"{group}_{name}" for group in ("original", "flip", "final") for name in CLASSES)]
            if firmware:
                columns += ["image_id", "inference_count", "first_cycles", "mirror_cycles", "image_cycles",
                            "request_ms", "axi_upload_ms", "arm_wait_ms", "axi_read_ms",
                            "conv1_cycles", "conv2_cycles", "pool_fc_cycles"]
            writer.writerow(columns)
            yield writer
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path,
                        help="one picture, CIFAR-10 parquet, CIFAR-10.1 paired NPY, or original CIFAR-10.2 NPZ")
    parser.add_argument("--output", type=Path, help="CSV with original, flipped and final scores")
    parser.add_argument("--limit", type=int, help="evaluate the first N images from the dataset")
    parser.add_argument("--board", action="store_true", help="infer on PYNQ-Z2 and use the returned scores")
    parser.add_argument("--firmware", choices=("adaptive", "single", "balanced"),
                        help="send one request per image and select inference mode on the RISC-V core")
    parser.add_argument("--shared", action="store_true", help="load the selected image firmware into the shared overlay")
    parser.add_argument("--verify", action="store_true", help="verify each board result against independent Python scores")
    parser.add_argument("--calibrate", action="store_true", help="repeat the fixed calibration and validation on training parquet")
    parser.add_argument("--overlay-dir", type=Path, help="alternate PYNQ-Z2 overlay directory")
    parser.add_argument("--model-dir", type=Path, default=MODEL, help="directory containing CIFAR weights and region classifier")
    parser.add_argument("--replay-model-dir", type=Path, help="reference weights for a separate firmware mirror model")
    parser.add_argument("--margin", type=int, help="mirror threshold used by the selected model")
    parser.add_argument("--request-batch", type=int, default=32, help="number of images to queue before reading replies")
    args = parser.parse_args()
    if args.output and any(args.output.resolve() == source.resolve() for source in image_sources(args.input)):
        parser.error("--output needs a different file from the input images and labels")
    if args.overlay_dir is None:
        args.overlay_dir = SHARED_OVERLAY if args.shared else OVERLAY
    if args.verify and not args.board:
        parser.error("--verify requires --board")
    if args.firmware and (not args.board or args.overlay_dir == OVERLAY):
        parser.error("--firmware requires --board and an adaptive --overlay-dir")
    if args.shared and not args.firmware:
        parser.error("--shared requires --firmware")
    if args.replay_model_dir and not (args.shared and args.verify):
        parser.error("--replay-model-dir requires verified shared firmware")
    if args.calibrate and (args.input.suffix.lower() != ".parquet" or args.board or args.output or args.limit is not None):
        parser.error("--calibrate takes the full CIFAR-10 training parquet as input")
    if not args.calibrate and is_dataset(args.input) and args.output is None:
        parser.error("--output is required for a dataset")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.request_batch < 1:
        parser.error("--request-batch must be positive")
    size, reference = image_reference(args.model_dir, not args.board or args.verify)
    if args.firmware == "balanced" and (not args.shared or size not in (8, 10, 12)):
        parser.error("--firmware balanced requires a shared 8 × 8, 10 × 10, or 12 × 12 model")
    explicit_margin = args.margin
    if args.margin is None:
        args.margin = 3 if size > 8 else MARGIN
    if args.calibrate:
        calibrate(args.input, reference, size)
        return
    board = None
    clock = None
    previous_id = 0
    replay_reference = None
    try:
        if args.board:
            password = os.environ.pop("EPV32_DEMO_PASSWORD", None)
            if password is None:
                parser.error("set EPV32_DEMO_PASSWORD to connect to PYNQ-Z2")
            board = Board(os.environ.get("EPV32_DEMO_HOST") or "192.168.2.99",
                          os.environ.get("EPV32_DEMO_USER") or "xilinx", password, live_image_clock=30,
                          live_image_folder="epv32-shared" if args.shared else "epv32-cifar-continuous-flip",
                          overlay_dir=args.overlay_dir, shared=args.shared)
            status = board.run()
            if args.shared:
                args.margin, selected = select_shared_image(board, size, args.firmware, explicit_margin)
                previous_id = selected["model_sequence"]
                if args.verify:
                    replay_reference = image_replay_reference(selected, args.firmware, args.replay_model_dir)
            else:
                if status["image_size"] != size or not status.get("continuous_image"):
                    raise RuntimeError(f"Expected a continuous {size}×{size} image overlay")
                if args.firmware and not status["adaptive_image"]:
                    raise RuntimeError("Expected the overlay built with --adaptive-image")
            clock = status["clock_mhz"]
        with results_writer(args.output, args.firmware) as writer:
            if args.firmware:
                evaluate_firmware(args.input, args.limit, writer, board, args.request_batch,
                                  reference, clock, args.firmware, size, args.margin, previous_id, replay_reference)
            else:
                evaluate(args.input, args.limit, writer, board, args.request_batch, reference, clock, size, args.margin)
    finally:
        if board is not None:
            board.close()


if __name__ == "__main__":
    main()
