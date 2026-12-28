#!/usr/bin/env python3
"""Validate the fixed resident firmware on formal and candidate PYNQ-Z2 RTL."""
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

WORK = Path("E:/codexproject/day14_resident_weight_buffer")
FORMAL = ROOT / "03_实验与结果/results/pynq_z2/image_night12_conv2_bias_reuse_30mhz"
SIM = WORK / "sim"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pixels(path, count):
    words = [int(line, 16) for line in path.read_text(encoding="ascii").splitlines() if line.strip()]
    data = b"".join(struct.pack("<I", word) for word in words)
    if len(data) < count:
        raise RuntimeError(f"{path}: expected at least {count} bytes")
    return data[:count]


def main():
    global WORK, SIM
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-root", type=Path, default=WORK)
    parser.add_argument("--sim", type=Path, default=SIM)
    args = parser.parse_args()
    WORK, SIM = args.work_root, args.sim
    password = os.environ.get("EPV32_DEMO_PASSWORD")
    if not password:
        raise RuntimeError("EPV32_DEMO_PASSWORD is not set")
    host = os.environ.get("EPV32_DEMO_HOST", "192.168.2.99")
    user = os.environ.get("EPV32_DEMO_USER", "xilinx")
    sim = json.loads((HERE / "simulation.json").read_text(encoding="utf-8"))
    rows = sim["formal"]["rows"]
    original = pixels(SIM / "image10_original.mem", 432)
    original10 = pixels(SIM / "image10_original.mem", 300)
    zero = pixels(SIM / "image10_zero.mem", 432)
    image8 = original[:192]
    keyword_zero = bytes(512)
    keyword_changed = bytes([3]) * 512
    mirror_case = next(row["name"] for row in rows if (int(row["counts"]) & 255) == 2)
    mirror_input = pixels(SIM / f"{mirror_case}.mem", 432)
    raw_path = HERE / "raw_receipts.jsonl"
    raw_path.unlink(missing_ok=True)
    rows_out, statuses, errors = [], [], []
    boards = {}

    def raw(value):
        with raw_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n")

    def connect(arm, old=False):
        if arm in boards:
            boards[arm].close()
        overlay = WORK / "overlays" / ("old_resident" if old else arm)
        board = Board(host, user, password, live_image_clock=30.303,
                      live_image_folder=f"epv32-day14-{arm}-{'old' if old else 'fixed'}",
                      overlay_dir=overlay, shared=True, prefer_resident="independent" not in arm)
        boards[arm] = board
        status = board.run()
        if status.get("error"):
            raise RuntimeError(status["error"])
        statuses.append({"arm": arm, "old_resident": old, "event": "connected",
                         "bit_sha256": sha(overlay / "epv32_pynq.bit"), "status": status})
        raw({"event": "connected", "arm": arm, "old_resident": old, "receipt": status})
        print(arm, "old" if old else "fixed", status, flush=True)
        return board

    def run_one(board, arm, phase, name, data, model, adaptive=None, keyword=False):
        started = perf_counter()
        if keyword:
            response = board.run_keyword(data, model=model)
        else:
            response = board.run(image=data, adaptive=adaptive, model=model)
        elapsed = (perf_counter() - started) * 1000
        raw({"event": "inference", "arm": arm, "phase": phase, "name": name, "receipt": response})
        if response.get("error"):
            raise RuntimeError(response["error"])
        scores = response.get("scores")
        if scores is None:
            raise RuntimeError(f"No scores: {response}")
        row = {"arm": arm, "phase": phase, "name": name, "clock_mhz": response.get("clock_mhz"),
               "prediction": response.get("prediction"), "request_ms": f"{elapsed:.3f}",
               "bit_sha256": sha((WORK / "overlays" / ("old_resident" if arm == "old" else arm)) / "epv32_pynq.bit"),
               "firmware_sha256": sha((WORK / "overlays" / ("old_resident" if arm == "old" else arm)) / "resident.bin"),
               "core_request_id": response.get("core_request_id"), "inference_count": response.get("inference_count"),
               "mirror_cycles": response.get("mirror_cycles"), "image_cycles": response.get("image_cycles"),
               "cycles": response.get("cycles"), "model": response.get("model"), "program": response.get("program"),
               **{f"score{i}": value for i, value in enumerate(scores)},
               **{f"final{i}": value for i, value in enumerate(response.get("final_scores", []))}}
        layers = response.get("autotile_layers")
        if layers is not None:
            row.update({f"layer{i}": value for i, value in enumerate(layers)})
            row["layer_sum"] = response.get("autotile_cycles")
        rows_out.append(row)
        print(arm, phase, name, layers, response.get("image_cycles"), response.get("mirror_cycles"), scores, flush=True)
        return row

    def switch(board, arm, phase):
        first = board.select_model("image")
        second = board.select_model("image10")
        statuses.append({"arm": arm, "phase": phase, "image": first, "image10": second})
        raw({"event": "model_switch", "arm": arm, "phase": phase, "image": first, "image10": second})
        if first.get("error") or second.get("error"):
            raise RuntimeError(f"Switch failed: {first}; {second}")

    try:
        old = connect("old", old=True)
        run_one(old, "old", "old_resident", "image10_original", original, "image10", True)
        old.close()

        formal = connect("formal")
        for i in range(3):
            run_one(formal, "formal", "initial", f"image10_original_{i}", original, "image10", True)
        run_one(formal, "formal", "normal_entry", "image8_single", image8, "image", False)
        formal.close()

        candidate = connect("resident")
        for i in range(10):
            run_one(candidate, "resident", "initial", f"image10_original_{i}", original, "image10", True)
        run_one(candidate, "resident", "writable", "image10_zero", zero, "image10", True)
        run_one(candidate, "resident", "four_modes", "image8_fast", image8, "image", True)
        run_one(candidate, "resident", "four_modes", "image8_balanced", image8, "image", "balanced")
        run_one(candidate, "resident", "four_modes", "image10_accurate", original, "image10", True)
        run_one(candidate, "resident", "four_modes", "image10_accurate_balanced", original, "image10", "balanced")
        run_one(candidate, "resident", "mirror", "mirror_trigger", mirror_input, "image10", True)
        run_one(candidate, "resident", "mirror", "mirror_disabled", original, "image10", False)
        run_one(candidate, "resident", "keywords", "keyword_zero", keyword_zero, "kws", keyword=True)
        run_one(candidate, "resident", "keywords", "keyword_changed", keyword_changed, "kws", keyword=True)
        run_one(candidate, "resident", "keywords", "keyword_zero_again", keyword_zero, "kws", keyword=True)
        switch(candidate, "resident", "image_image10")
        run_one(candidate, "resident", "switch", "image10_after_switch", original, "image10", True)
        run_one(candidate, "resident", "switch", "image_after_switch", image8, "image", False)
        keyword_selected = candidate.select_model("kws")
        statuses.append({"arm": "resident", "phase": "image_keyword", "kws": keyword_selected})
        raw({"event": "model_switch", "arm": "resident", "phase": "image_keyword", "kws": keyword_selected})
        if keyword_selected.get("error"):
            raise RuntimeError(f"Keyword switch failed: {keyword_selected}")
        run_one(candidate, "resident", "switch", "keyword_after_image", keyword_zero, "kws", keyword=True)
        image_selected = candidate.select_model("image10")
        statuses.append({"arm": "resident", "phase": "keyword_image", "image10": image_selected})
        raw({"event": "model_switch", "arm": "resident", "phase": "keyword_image", "image10": image_selected})
        if image_selected.get("error"):
            raise RuntimeError(f"Image switch failed: {image_selected}")
        run_one(candidate, "resident", "switch", "image_after_keyword", original, "image10", True)
        candidate.close()

        candidate = connect("resident")
        for i in range(3):
            run_one(candidate, "resident", "bit_reload", f"image10_reload_{i}", original, "image10", True)
        run_one(candidate, "resident", "bit_reload", "keyword_after_reload", keyword_zero, "kws", keyword=True)
        candidate.close()

        independent_formal = connect("current12_independent_formal")
        for i in range(3):
            run_one(independent_formal, "current12_independent_formal", "independent_formal",
                    f"independent_formal_image10_{i}", original, "image10", True)
        independent_formal.close()

        independent = connect("independent")
        for i in range(3):
            run_one(independent, "independent", "independent", f"independent_image10_{i}", original, "image10", True)
        independent.close()

        current10_formal = connect("current10_independent_formal")
        run_one(current10_formal, "current10_independent_formal", "current10_independent",
                "current10_independent_image10", original10, "image10", True)
        current10_formal.close()

        current10_formal_resident = connect("current10_resident_formal")
        for i in range(3):
            run_one(current10_formal_resident, "current10_resident_formal", "current10_resident_formal",
                    f"current10_resident_formal_image10_{i}", original10, "image10", True)
        current10_formal_resident.close()

        current10 = connect("current10_resident")
        for i in range(3):
            run_one(current10, "current10_resident", "current10_resident",
                    f"current10_resident_image10_{i}", original10, "image10", True)
        run_one(current10, "current10_resident", "current10_resident",
                "current10_resident_keyword", keyword_zero, "kws", keyword=True)
        current10.close()

        formal = connect("formal")
        run_one(formal, "formal", "return", "image10_return", original, "image10", True)
        formal.close()
    except Exception as exc:
        errors.append({"type": type(exc).__name__, "error": str(exc)})
        raw({"event": "error", **errors[-1]})
        print("ERROR", errors[-1], flush=True)
    finally:
        for board in boards.values():
            board.close()
    fields = ["arm", "phase", "name", "clock_mhz", "prediction", "request_ms", "bit_sha256", "firmware_sha256",
              "core_request_id", "inference_count", "mirror_cycles", "image_cycles", "cycles", "model", "program",
              "layer0", "layer1", "layer2", "layer_sum", *(f"score{i}" for i in range(12)),
              *(f"final{i}" for i in range(10))]
    with (HERE / "board_runs.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows_out)
    (HERE / "board_statuses.json").write_text(json.dumps(statuses, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (HERE / "board_errors.json").write_text(json.dumps(errors, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary = {"runs": len(rows_out), "errors": errors, "mirror_case": mirror_case,
               "old_resident_sha256": sha(WORK / "overlays/old_resident/resident.bin"),
               "fixed_resident_sha256": sha(WORK / "overlays/resident/resident.bin")}
    (HERE / "board_run_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    if errors or not rows_out:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
