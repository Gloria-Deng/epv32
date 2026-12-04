"""Summarize paired image and speech measurements for the EPV32 release."""

import argparse
import json
from pathlib import Path
import re
from statistics import median

import numpy as np

from summarize_cifar_research import SCORES, compare_models, load_rows, summarize_board


CLOCK_MHZ = 30.30303
TRANSFER_PHASES = ("axi_upload_ms", "arm_wait_ms", "axi_read_ms")
PROFILE_METRICS = ("vector_words", "vector_macs", "vector_stalls")


def image_measurement(directory, name, count, expected=None):
    rows = load_rows(directory / f"{name}.csv")
    if len(rows) != count or any(int(row["score_differences"]) for row in rows):
        raise ValueError(f"{name} must contain {count} matching image results")
    if expected is not None:
        columns = ("index", "label", *SCORES)
        if any(tuple(actual[column] for column in columns) != tuple(prior[column] for column in columns)
               for actual, prior in zip(rows, expected, strict=True)):
            raise ValueError(f"{name} changed the image order or scores")
    text = (directory / f"{name}.txt").read_text(encoding="utf-8-sig")
    seconds, throughput = re.search(r"Batch elapsed ([\d.]+) s \(([\d.]+) images/s", text).groups()
    result = summarize_board(rows, CLOCK_MHZ)
    result.update(images=count, scores_compared=count * len(SCORES), batch_seconds=float(seconds),
                  images_per_second=float(throughput))
    for phase in TRANSFER_PHASES:
        values = [float(row[phase]) for row in rows]
        result[phase] = {"median": median(values), "p95": float(np.percentile(values, 95))}
    if rows[0]["image_id"]:
        if [int(row["image_id"]) for row in rows] != list(range(1, count + 1)):
            raise ValueError(f"{name} returned a different sequence of image numbers")
        result["image_ids_compared"] = count
    if rows[0]["conv1_vector_words"]:
        result["profile"] = [{name: median(int(row[f"conv{layer}_{name}"]) for row in rows)
                              for name in PROFILE_METRICS} for layer in (1, 2)]
    return result, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--previous", type=Path, required=True, help="full sliding-window image results")
    parser.add_argument("--previous-kws", type=Path, required=True, help="handwritten speech result summary")
    args = parser.parse_args()
    directory = args.directory

    previous = load_rows(args.previous)
    image, selected = image_measurement(directory, "mean_full", 10000)
    columns = ("index", "label")
    if any(tuple(a[column] for column in columns) != tuple(b[column] for column in columns)
           for a, b in zip(previous, selected, strict=True)):
        raise ValueError("The two image models used different test inputs")
    image.update(compare_models(previous, selected))
    speech = json.loads((directory / "kws_generated_verified.json").read_text(encoding="utf-8"))
    former_speech = json.loads(args.previous_kws.read_text(encoding="utf-8"))
    speech["previous_cycles"] = former_speech["median_cycles"]
    speech["previous_ms"] = former_speech["median_ms"]
    speech["cycles_saved_pct"] = 100 * (1 - speech["median_cycles"] / speech["previous_cycles"])
    capture = (directory / "kws_generated_full.txt").read_text(encoding="utf-8-sig")
    speech["depthwise_cycles"] = np.median([[int(left), int(right)] for left, right in
                                             re.findall(r"^KWS_DEPTHWISE_CYCLES=(\d+) (\d+)$", capture, re.M)],
                                            axis=0).tolist()
    comparisons = {name: image_measurement(directory, name, count, ref)[0] for name, count, ref in (
        ("continuous100", 100, previous[:100]), ("auto12", 100, None),
        ("profile_paired8", 8, previous[:8]), ("profile_sliding8", 8, previous[:8]),
        *((name + suffix, 1000, previous[:1000]) for name in ("reset_gpio1000", "reset_axi1000", "continuous1000")
          for suffix in ("", "_repeat")),
    )}
    result = dict(clock_mhz=CLOCK_MHZ, image=image, speech=speech, comparisons=comparisons,
                  total_scores_compared=image["scores_compared"] + speech["python_scores_compared"])
    (directory / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
