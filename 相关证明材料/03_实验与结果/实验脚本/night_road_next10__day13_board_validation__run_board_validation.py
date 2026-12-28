#!/usr/bin/env python3
"""Run identical image12 uploads on formal and day-13 candidate PYNQ-Z2 overlays."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "demo/pynq_z2"))
sys.path.insert(0, str(ROOT))
from server import Board

WORK = Path("E:/codexproject/day13_board_work")
IMAGE = ROOT / "03_实验与结果/results/bench/image_resolution_20261205/image12.mem"
EXPECTED_INPUT_SHA256 = "a780b433bbc7f19e3f787888528b7d55593d8cb3129c80ed10dea1791544b38a"
EXPECTED_FIRMWARE_SHA256 = "153bf12aaab6a1409dc1f6ca0de80019ff5e49153257e0b70de5681998344a8b"
CLASSES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def image12_bytes() -> bytes:
    words = [int(line, 16) for line in IMAGE.read_text(encoding="ascii").splitlines() if line.strip()]
    if len(words) != 108:
        raise RuntimeError(f"image12.mem has {len(words)} words, expected 108")
    return b"".join(struct.pack("<I", word) for word in words)


def append_jsonl(path: Path, value: dict) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-root", type=Path, default=WORK)
    parser.add_argument("--output", type=Path, default=HERE)
    parser.add_argument("--repeat", type=int, default=12)
    parser.add_argument("--host", default=os.environ.get("EPV32_DEMO_HOST") or "192.168.2.99")
    parser.add_argument("--user", default=os.environ.get("EPV32_DEMO_USER") or "xilinx")
    args = parser.parse_args()
    if args.repeat < 10:
        parser.error("--repeat must be at least 10")
    password = os.environ.get("EPV32_DEMO_PASSWORD")
    if not password:
        raise RuntimeError("EPV32_DEMO_PASSWORD is not set; use run_board_validation.ps1")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / "raw_receipts.jsonl").unlink(missing_ok=True)
    raw = IMAGE.read_bytes()
    pixels = image12_bytes()
    if sha(IMAGE) != EXPECTED_INPUT_SHA256 or len(pixels) != 432:
        raise RuntimeError("image12 input does not match the day-12 archived input")
    build = json.loads((output / "build.json").read_text(encoding="utf-8"))
    formal_dir = args.work_root / "overlays/formal"
    candidate_dir = args.work_root / "overlays/candidate"
    if sha(formal_dir / "image10.bin") != EXPECTED_FIRMWARE_SHA256 or sha(candidate_dir / "image10.bin") != EXPECTED_FIRMWARE_SHA256:
        raise RuntimeError("board firmware differs from the accepted current12 firmware")
    rows: list[dict] = []
    errors: list[dict] = []
    statuses: list[dict] = []
    boards: dict[str, Board] = {}

    def connect(arm: str) -> Board:
        board = boards.get(arm)
        if board is not None:
            board.close()
        overlay = formal_dir if arm == "formal" else candidate_dir
        board = Board(args.host, args.user, password, live_image_clock=30.303,
                      live_image_folder=f"epv32-day13-{arm}", overlay_dir=overlay,
                      shared=True, prefer_resident=False)
        boards[arm] = board
        status = board.run()
        if status.get("error"):
            raise RuntimeError(status["error"])
        statuses.append({"arm": arm, "event": "connected", "bit_sha256": sha(overlay / "epv32_pynq.bit"),
                         "status": status})
        append_jsonl(output / "raw_receipts.jsonl", {"event": "connected", "arm": arm, "receipt": status})
        print(f"{arm}: connected, clock={status.get('clock_mhz')} MHz, image_size={status.get('image_size')}", flush=True)
        return board

    def run_one(board: Board, arm: str, phase: str, iteration: int) -> dict:
        started = perf_counter()
        response = board.run(image=pixels, adaptive=True, model="image10")
        elapsed_ms = (perf_counter() - started) * 1000
        append_jsonl(output / "raw_receipts.jsonl", {"event": "inference", "arm": arm, "phase": phase,
                                                     "iteration": iteration, "receipt": response})
        if response.get("error"):
            raise RuntimeError(response["error"])
        scores = response.get("scores")
        final_scores = response.get("final_scores", scores)
        layers = response.get("autotile_layers")
        if scores is None or len(scores) != 10 or final_scores is None or len(final_scores) != 10 or layers is None or len(layers) != 3:
            raise RuntimeError(f"incomplete inference receipt: {response}")
        whole_cycles = response.get("image_cycles", response.get("autotile_cycles"))
        if whole_cycles is None:
            raise RuntimeError(f"board did not return whole-image cycles: {response}")
        row = {
            "arm": arm, "phase": phase, "iteration": iteration,
            "bit_sha256": sha((formal_dir if arm == "formal" else candidate_dir) / "epv32_pynq.bit"),
            "firmware_sha256": sha((formal_dir if arm == "formal" else candidate_dir) / "image10.bin"),
            "input_sha256": sha(IMAGE), "clock_mhz": response.get("clock_mhz"),
            "prediction": response.get("prediction"), "predicted_class": CLASSES[response["prediction"]],
            "conv1_cycles": layers[0], "conv2_cycles": layers[1], "pool_fc_cycles": layers[2],
            "layer_sum_cycles": response.get("autotile_cycles"), "cycles": whole_cycles,
            "inference_count": response.get("inference_count"), "mirror_cycles": response.get("mirror_cycles"),
            "request_ms": f"{elapsed_ms:.3f}",
            "image_id": response.get("image_id"), "core_request_id": response.get("core_request_id"),
            "axi_upload_ms": response.get("axi_upload_ms"), "arm_wait_ms": response.get("arm_wait_ms"),
            "axi_read_ms": response.get("axi_read_ms"),
            **{f"conv{layer}_{metric}": response.get(f"conv{layer}_{metric}")
               for layer in (1, 2) for metric in ("vector_words", "vector_macs", "vector_stalls")},
            **{f"first_score_{index}": score for index, score in enumerate(scores)},
            **{f"score_{index}": score for index, score in enumerate(final_scores)},
        }
        rows.append(row)
        print(f"{arm}/{phase}/{iteration}: conv1={layers[0]} conv2={layers[1]} pool_fc={layers[2]} "
              f"whole={whole_cycles} mirror={response.get('mirror_cycles')} final_scores={final_scores}", flush=True)
        return row

    def phase(arm: str, name: str, count: int, *, reconnect: bool = False, switch: bool = False) -> None:
        try:
            board = connect(arm) if reconnect or arm not in boards else boards[arm]
            for iteration in range(1, count + 1):
                if switch:
                    first = board.select_model("image")
                    second = board.select_model("image10")
                    statuses.append({"arm": arm, "event": "firmware_switch", "phase": name,
                                     "iteration": iteration, "image": first, "image10": second})
                    append_jsonl(output / "raw_receipts.jsonl", {"event": "firmware_switch", "arm": arm,
                                                                 "phase": name, "iteration": iteration,
                                                                 "image_receipt": first, "image10_receipt": second})
                    if first.get("error") or second.get("error"):
                        raise RuntimeError(f"firmware switch failed: {first}; {second}")
                run_one(board, arm, name, iteration)
        except Exception as exc:
            error = {"arm": arm, "phase": name, "error_type": type(exc).__name__, "error": str(exc)}
            errors.append(error)
            append_jsonl(output / "raw_receipts.jsonl", {"event": "error", **error})
            print(f"ERROR {arm}/{name}: {type(exc).__name__}: {exc}", flush=True)
            if arm in boards:
                boards[arm].close()

    try:
        phase("formal", "formal_initial", 3, reconnect=True)
        phase("candidate", "candidate_initial", args.repeat, reconnect=True)
        phase("candidate", "candidate_after_bit_reload", 3, reconnect=True)
        phase("candidate", "candidate_after_firmware_switch", 3, switch=True)
        phase("candidate", "candidate_after_second_bit_reload", 3, reconnect=True)
        phase("formal", "formal_return", 1, reconnect=True)
        phase("candidate", "candidate_final_reload", 2, reconnect=True)
    finally:
        for board in boards.values():
            board.close()

    fields = ["arm", "phase", "iteration", "bit_sha256", "firmware_sha256", "input_sha256", "clock_mhz",
              "prediction", "predicted_class", "conv1_cycles", "conv2_cycles", "pool_fc_cycles",
              "layer_sum_cycles", "cycles", "inference_count", "mirror_cycles",
              "request_ms", "image_id", "core_request_id", "axi_upload_ms", "arm_wait_ms", "axi_read_ms",
              *(f"conv{layer}_{metric}" for layer in (1, 2)
                for metric in ("vector_words", "vector_macs", "vector_stalls")),
              *(f"first_score_{index}" for index in range(10)),
              *(f"score_{index}" for index in range(10))]
    with (output / "board_runs.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    (output / "board_statuses.json").write_text(json.dumps(statuses, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output / "board_errors.json").write_text(json.dumps(errors, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary = {
        "input_file": str(IMAGE), "input_sha256": sha(IMAGE), "uploaded_bytes": len(pixels),
        "uploaded_sha256": hashlib.sha256(pixels).hexdigest(),
        "firmware_sha256": EXPECTED_FIRMWARE_SHA256, "runs": len(rows), "errors": errors,
        "phases": {name: sum(row["phase"] == name for row in rows) for name in dict.fromkeys(row["phase"] for row in rows)},
        "build": build,
    }
    (output / "board_run_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"runs": len(rows), "errors": errors, "phases": summary["phases"]}, ensure_ascii=False, indent=2), flush=True)
    if errors or not rows:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
