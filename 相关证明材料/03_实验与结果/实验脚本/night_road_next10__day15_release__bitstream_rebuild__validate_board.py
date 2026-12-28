#!/usr/bin/env python3
"""Compare each newly built bitstream with its accepted published overlay on PYNQ-Z2."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / "tools"), str(ROOT / "demo/pynq_z2")]
from cifar_pixels import area_pixels, quantized_pixels
from eval_cifar_board import request_images
from server import Board

TARGETS = {
    "resident": ("image_night12_wbuf36_resident_30mhz", True, "board_current12_resident.csv"),
    "independent": ("image_night12_wbuf36_independent_30mhz", False, "board_current12_independent.csv"),
    "current10_resident": ("image10_wbuf36_resident_30mhz", True, "board_current10_resident.csv"),
}
CLASSES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def remote_sha(board, name):
    digest = hashlib.sha256()
    with board.connection.open_sftp() as transfer:
        with transfer.open(f"/home/{board.user}/{board.folder}/{name}", "rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT.parent / "03_开发复现/当前复现输入/epv32_cifar102_adaptation_20261205/all_sources.npz")
    parser.add_argument("--reference-data", type=Path, default=HERE.parent / "entry_validation/labelled_32.npz",
                        help="the 32 labelled images used by the published reference CSVs")
    parser.add_argument("--out", type=Path, default=HERE / "board_validation")
    parser.add_argument("--work-root", type=Path, default=HERE,
                        help="directory containing this run's bitstream/<target> outputs")
    args = parser.parse_args()
    args.work_root = args.work_root.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    password = os.environ.get("EPV32_DEMO_PASSWORD")
    if not password:
        raise RuntimeError("EPV32_DEMO_PASSWORD is not set; use run_validate_board.ps1")
    with np.load(args.data, allow_pickle=False) as dataset:
        images = dataset["images"][:32]
        labels = dataset["labels"][:32]
    with np.load(args.reference_data, allow_pickle=False) as reference_dataset:
        reference_images = reference_dataset["images"]
        reference_labels = reference_dataset["labels"]
    if images.shape != (32, 32, 32, 3) or not np.array_equal(images, reference_images):
        raise ValueError("Bitstream comparison images differ from the labelled reference matrix")
    if not np.array_equal(labels, reference_labels):
        raise ValueError("Bitstream comparison labels differ from the labelled reference matrix")
    pixels_by_size = {size: quantized_pixels(area_pixels(images.transpose(0, 3, 1, 2), size)).transpose(0, 2, 3, 1)
                      for size in (10, 12)}
    rows_out, summaries, errors = [], {}, []
    raw_path = args.out / "raw_receipts.jsonl"
    raw_path.unlink(missing_ok=True)
    for target, (release_name, prefer_resident, expected_name) in TARGETS.items():
        published = ROOT / "03_实验与结果/results/pynq_z2" / release_name
        overlay = args.out / "overlays" / target
        if overlay.exists():
            shutil.rmtree(overlay)
        shutil.copytree(published, overlay)
        for name in ("epv32_pynq.bit", "epv32_pynq.hwh"):
            shutil.copy2(args.work_root / "bitstream" / target / name, overlay / name)
        expected = read_csv(HERE.parents[0] / "entry_validation" / expected_name)
        pixels = pixels_by_size[10 if target == "current10_resident" else 12]
        board = Board(os.environ.get("EPV32_DEMO_HOST") or "192.168.2.99",
                      os.environ.get("EPV32_DEMO_USER") or "xilinx", password,
                      live_image_clock=30.303, live_image_folder=f"epv32-day15-newbit-{target}",
                      overlay_dir=overlay, shared=True, prefer_resident=prefer_resident)
        try:
            ready = board.run()
            if ready.get("error"):
                raise RuntimeError(ready["error"])
            loaded_bit_sha256 = remote_sha(board, "epv32_pynq.bit")
            if loaded_bit_sha256 != sha(overlay / "epv32_pynq.bit"):
                raise RuntimeError(f"{target}: uploaded bitstream differs from this build")
            selected = board.select_model("image10")
            if selected.get("error"):
                raise RuntimeError(selected["error"])
            replies = list(request_images(board, [image.tobytes() for image in pixels], 32, False))
            differences = []
            for index, (reply, _) in enumerate(replies):
                old = expected[index]
                scores = [int(old[f"final_{name}"]) for name in CLASSES]
                layers = [int(old[key]) for key in ("conv1_cycles", "conv2_cycles", "pool_fc_cycles")]
                same = (reply.get("final_scores") == scores and reply.get("image_cycles") == int(old["image_cycles"])
                        and reply.get("autotile_layers") == layers and reply.get("inference_count") == 1)
                if not same or reply.get("error"):
                    differences.append(index)
                rows_out.append({"target": target, "index": index, "identical": int(same),
                                 "new_cycles": reply.get("image_cycles"), "published_cycles": old["image_cycles"],
                                 "new_conv2": reply.get("autotile_layers", [None, None])[1],
                                 "published_conv2": old["conv2_cycles"], "scores_equal": int(reply.get("final_scores") == scores)})
                with raw_path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps({"event": "inference", "target": target, "index": index,
                                             "receipt": reply}, ensure_ascii=False) + "\n")
            summaries[target] = {"release": release_name, "prefer_resident": prefer_resident,
                                 "built_bit_sha256": sha(args.work_root / "bitstream" / target / "epv32_pynq.bit"),
                                 "loaded_bit_sha256": loaded_bit_sha256,
                                 "published_bit_sha256": sha(published / "epv32_pynq.bit"),
                                 "firmware_sha256": sha(overlay / "resident.bin" if prefer_resident else overlay / "image10.bin"),
                                 "ready": ready, "selected": selected, "images": len(replies),
                                 "differences": differences, "all_passed": not differences and len(replies) == 32}
            print(target, summaries[target]["all_passed"], summaries[target]["differences"], flush=True)
        except Exception as exc:
            errors.append({"target": target, "error": str(exc)})
            summaries[target] = {"all_passed": False, "error": str(exc)}
        finally:
            board.close()
    if rows_out:
        with (args.out / "per_image.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows_out[0]))
            writer.writeheader()
            writer.writerows(rows_out)
    result = {"all_passed": not errors and len(summaries) == 3 and all(item["all_passed"] for item in summaries.values()),
              "targets": summaries, "errors": errors, "data_sha256": sha(args.data),
              "reference_data": str(args.reference_data), "reference_data_sha256": sha(args.reference_data),
              "images_per_target": 32, "total_comparisons": 96,
              "work_root": str(args.work_root)}
    (args.out / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    if not result["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
