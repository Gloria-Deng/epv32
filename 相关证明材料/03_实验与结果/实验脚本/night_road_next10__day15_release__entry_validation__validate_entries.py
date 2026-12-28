#!/usr/bin/env python3
"""Validate release selection through the normal CLI without connecting a board."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
CASES = (
    ("current12_resident", "image_night12_wbuf36_resident_30mhz", 12, True),
    ("current12_independent", "image_night12_wbuf36_independent_30mhz", 12, False),
    ("current10_resident", "image10_wbuf36_resident_30mhz", 10, True),
)


def run(name, arguments, expected=None, configured=True):
    environment = dict(os.environ, PYTHONIOENCODING="utf-8")
    environment.pop("EPV32_DEMO_PASSWORD", None)
    result = subprocess.run([sys.executable, *arguments], cwd=ROOT, env=environment,
                            capture_output=True, text=True, encoding="utf-8")
    (HERE / f"{name}.log").write_text(result.stdout + result.stderr, encoding="utf-8")
    if result.returncode:
        raise RuntimeError(f"{name} failed with exit {result.returncode}: {result.stderr}")
    if expected is not None:
        selection = json.loads(result.stdout.removeprefix("Release selection: "))
        size, resident = expected
        assert selection["configured"] is configured, selection
        assert selection["input_size"] == size, selection
        assert selection["reference_size"] == size, selection
        assert selection["prefer_resident"] is resident, selection
        assert selection["image_model"] == "image10", selection
        return selection
    return result.stdout.strip()


def main():
    report = []
    archived_statuses = json.loads((ROOT / "03_实验与结果/results/bench/night_road_next10/day14_resident_weight_buffer/"
                                    "board_statuses.json").read_text(encoding="utf-8"))
    for name, overlay, size, resident in CASES:
        command = ["02_验证与工具/tools/run_shared_inference.py", "--overlay-dir", f"03_实验与结果/results/pynq_z2/{overlay}",
                   "--show-config"]
        selection = run(name, command, (size, resident))
        bit_sha256 = hashlib.sha256((ROOT / selection["bitstream"]).read_bytes()).hexdigest()
        archived = [row for row in archived_statuses if row.get("bit_sha256") == bit_sha256
                    and row["status"]["ready"]]
        assert archived, selection
        ready = archived[0]["status"]
        assert ready["image_sizes"][selection["image_model"]] == size, ready
        assert ready["resident_firmware"] is resident, ready
        report.append({"case": name, "command": [sys.executable, *command], "exit_code": 0,
                       "input_size": selection["input_size"], "reference_size": selection["reference_size"],
                       "prefer_resident": selection["prefer_resident"], "image_model": selection["image_model"],
                       "reference_model": selection["reference_model"], "log": f"{name}.log",
                       "archived_ready_arm": archived[0]["arm"],
                       "archived_ready_image_sizes": ready["image_sizes"],
                       "archived_ready_resident_firmware": ready["resident_firmware"]})
    road_command = ["02_验证与工具/tools/run_shared_inference.py", "--overlay-dir",
                    "03_实验与结果/results/pynq_z2/image10_wbuf36_resident_30mhz",
                    "--road-framing", "context", "--show-config"]
    road = run("current10_road", road_command, (10, True))
    report.append({"case": "current10_road", "command": [sys.executable, *road_command],
                   "input_size": road["input_size"], "exit_code": 0, "log": "current10_road.log"})
    legacy_command = ["02_验证与工具/tools/run_shared_inference.py", "--overlay-dir",
                      "03_实验与结果/results/pynq_z2/image10_conv1_4x4_30mhz", "--image-10", "--show-config"]
    legacy = run("legacy_image10", legacy_command, (10, True), configured=False)
    assert legacy["configured"] is False
    report.append({"case": "legacy_image10", "command": [sys.executable, *legacy_command],
                   "configured": False, "input_size": 10, "exit_code": 0, "log": "legacy_image10.log"})
    legacy12_command = ["02_验证与工具/tools/run_shared_inference.py", "--overlay-dir",
                        "03_实验与结果/results/pynq_z2/image_night12_conv2_bias_reuse_30mhz",
                        "--image-10", "--show-config"]
    legacy12 = run("legacy_image12", legacy12_command, (12, True), configured=False)
    report.append({"case": "legacy_image12", "command": [sys.executable, *legacy12_command],
                   "configured": False, "input_size": legacy12["input_size"], "exit_code": 0,
                   "log": "legacy_image12.log"})
    override_command = ["02_验证与工具/tools/run_shared_inference.py", "--overlay-dir",
                        "03_实验与结果/results/pynq_z2/image_night12_wbuf36_independent_30mhz", "--image-model-dir",
                        "03_实验与结果/results/bench/image_resolution_20261205/mixed12", "--show-config"]
    override = run("explicit_model_override", override_command, (12, False))
    assert Path(override["reference_model"]).parts[-2:] == ("image_resolution_20261205", "mixed12")
    report.append({"case": "explicit_model_override", "command": [sys.executable, *override_command],
                   "exit_code": 0, "log": "explicit_model_override.log"})
    board_command = ["-c",
        "import sys; sys.path.insert(0, 'tools'); sys.path.insert(0, 'demo/pynq_z2'); "
        "from release_config import load_release_config; from server import Board; "
        "c=load_release_config('03_实验与结果/results/pynq_z2/image_night12_wbuf36_independent_30mhz'); "
        "b=Board('unused','unused','unused',live_image_clock=30,overlay_dir=c['overlay_dir'],"
        "prefer_resident=c['prefer_resident']); print('server Board prefer_resident=' + str(b.prefer_resident)); "
        "assert b.prefer_resident is False"]
    board = run("server_board_config", board_command)
    report.append({"case": "server_board_config", "command": [sys.executable, *board_command],
                   "result": board, "exit_code": 0, "log": "server_board_config.log"})
    summary = {"all_passed": True, "board_connected": False, "cases": report}
    (HERE / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                       encoding="utf-8")
    blocks = []
    for row in report:
        command = row.get("command", [sys.executable, "02_验证与工具/tools/run_shared_inference.py"])
        blocks.append("$ " + subprocess.list2cmdline(command) + "\n" +
                      (HERE / row["log"]).read_text(encoding="utf-8").rstrip() + "\nexit_code=0\n")
    (HERE / "validation_output.txt").write_text("\n".join(blocks), encoding="utf-8")
    print(f"PASS: {len(report)} checks; board_connected=false; outputs in {HERE}")


if __name__ == "__main__":
    main()
