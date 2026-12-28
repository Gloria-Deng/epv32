"""Compare a complete PYNQ keyword replay with the software reference."""

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
import json
from pathlib import Path
import re
from statistics import median

import numpy as np

from kws_data import CLASSES, collect_split, features_from_wav, utc_now
from kws_model import forward_int8
from train_kws import load_quant_bundle


def verify(bundle, capture, test_root):
    transcript = capture.read_text(encoding="utf-8-sig")
    evaluation = json.loads((bundle / "eval.json").read_text(encoding="utf-8"))
    samples = collect_split(test_root, "test", test_root)
    labels = [label for _, label in samples]
    if labels != evaluation["labels"]:
        raise ValueError("Board replay and offline evaluation used different sample order")

    runs = re.findall(r"^MODE EPV cycles=(\d+) top1=(\d+)$", transcript, re.M)
    scores = np.asarray([[int(value) for value in row.split()]
                         for row in re.findall(r"^KWS_LOGITS=([\d -]+)$", transcript, re.M)])
    differences = [int(value) for value in re.findall(r"^KWS_DIFF=(\d+)$", transcript, re.M)]
    if ("EPV32_PYNQ_OK" not in transcript or len(runs) != len(samples)
            or len(differences) != len(samples) or scores.shape != (len(samples), len(CLASSES))):
        raise ValueError("The board output does not contain a complete test-set replay")
    if any(differences):
        first = next(index for index, count in enumerate(differences) if count)
        raise ValueError(f"The EPV and scalar outputs differ for sample {first}")

    predictions = [int(prediction) for _, prediction in runs]
    if predictions != evaluation["int8"]["predictions"]:
        raise ValueError("Board predictions differ from the offline evaluation")
    quantized, _, _ = load_quant_bundle(bundle)
    for start in range(0, len(samples), 128):
        batch = samples[start:start + 128]
        features = np.stack([features_from_wav(wav) for wav, _ in batch])
        expected, _ = forward_int8(features, quantized)
        if not np.array_equal(expected, scores[start:start + len(batch)]):
            raise ValueError(f"Python and board scores differ in the batch starting at sample {start}")

    clock = float(re.search(r"^EPV32 FCLK0=([0-9.]+) MHz$", transcript, re.M)[1])
    cycles = median(int(count) for count, _ in runs)
    hits = sum(label == prediction for label, prediction in zip(labels, predictions))
    return {
        "tested_utc": utc_now(), "samples": len(samples), "top1_hits": hits, "top1": hits / len(samples),
        "clock_mhz": clock, "median_cycles": cycles, "median_ms": cycles / (clock * 1000),
        "scalar_layer_mismatches": sum(differences), "python_scores_compared": scores.size,
        "offline_pred_mismatches": 0, "classes": CLASSES,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--test-root", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = json.dumps(verify(args.bundle, args.capture, args.test_root), indent=2)
    if args.out:
        args.out.write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
