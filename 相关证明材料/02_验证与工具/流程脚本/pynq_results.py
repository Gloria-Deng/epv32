"""Read the recorded PYNQ-Z2 inference results used in the project materials."""
# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = "03_实验与结果/文本与日志/board__pynq_z2_20261202.txt"
ALL_SAMPLES_SOURCE = "03_实验与结果/文本与日志/board__pynq_z2_20261202_all24.txt"
AUTOTILE_SOURCE = "03_实验与结果/文本与日志/board__pynq_z2_20261202_autotile.txt"
AUTOTILE_25MHZ_SOURCE = "03_实验与结果/文本与日志/board__pynq_z2_20261202_autotile_25mhz.txt"
FALLBACK_NATIVE_SOURCE = "03_实验与结果/文本与日志/board__pynq_z2_20261202_fallback_native.txt"
FALLBACK_SOFTWARE_SOURCE = "03_实验与结果/文本与日志/board__pynq_z2_20261202_fallback_software.txt"
FALLBACK_SELFTEST_SOURCE = "03_实验与结果/结构化记录/board__pynq_z2_20261202_fallback_all18_summary.json"
KWS_BUNDLE = "03_实验与结果/results/bench/kws/wuzhen_50487971_pool2"
KWS_STREAM_COMPARISON = "03_实验与结果/结构化记录/kws__continuous_20261202__comparison.json"
CIFAR_IMAGE_RESULTS = "03_实验与结果/结构化记录/cifar_resolution.json"


def read_kws_results():
    bundle = ROOT / KWS_BUNDLE
    evaluation = json.loads((bundle / "eval.json").read_text(encoding="utf-8"))
    board = json.loads((bundle / "board_eval.json").read_text(encoding="utf-8"))
    streaming = json.loads((ROOT / KWS_STREAM_COMPARISON).read_text(encoding="utf-8"))
    return {
        "test_count": evaluation["samples"],
        "fp_percent": f"{evaluation['top1']:.2%}",
        "int8_percent": f"{board['top1']:.2%}",
        "scores_compared": board["python_scores_compared"],
        "clock": board["clock_mhz"],
        "ms": board["median_ms"],
        "stream_old_ms": streaming["scalar_and_epv_20ms_poll"]["median_host_window_ms"],
        "stream_ms": streaming["epv_2ms_poll"]["median_host_window_ms"],
    }


def read_fallback_results(source):
    transcript = (ROOT / source).read_text(encoding="utf-8")
    clock = float(re.search(r"^EPV32 FCLK0=([0-9.]+) MHz$", transcript, re.M)[1])
    cycles = int(re.search(r"^CONV cycles=(\d+)$", transcript, re.M)[1])
    traps = int(re.search(r"^TRAPS total=(\d+)$", transcript, re.M)[1])
    output = bytes.fromhex(re.search(r"^OUT_HEX=([0-9a-f]+)$", transcript, re.M)[1])
    return {"clock": clock, "cycles": cycles, "traps": traps,
            "ms": cycles / (clock * 1000), "output": output}


def read_fallback_selftest():
    return json.loads((ROOT / FALLBACK_SELFTEST_SOURCE).read_text(encoding="utf-8"))


def read_pynq_results(source=SOURCE):
    text = (ROOT / source).read_text(encoding="utf-8")
    clock_mhz = re.search(r"FCLK0=(\d+\.\d+) MHz", text).group(1)
    samples = []
    for sample in re.split(r"(?=^SAMPLE=)", text, flags=re.M)[1:]:
        sample_id, label = re.match(r"SAMPLE=(\d+) LABEL=(\d+)", sample).groups()
        modes = re.findall(r"^MODE (\w+) cycles=(\d+) top1=(\d+)", sample, re.M)
        row = {
            "id": sample_id,
            "label": label,
            "cycles": {mode: int(cycles) for mode, cycles, _ in modes},
            "top1": {mode: prediction for mode, _, prediction in modes},
            "speedup": re.search(r"^SCALAR/EPV=(\S+)", sample, re.M).group(1),
            "equal": "EQ01=1 EQ02=1" in sample,
            "reference_ok": "REF_OK=1" in sample,
            "logits": re.search(r"^LOGITS=(.+)", sample, re.M).group(1),
        }
        for mode in ("AUTOTILE", "AUTOTILE_UNFUSED"):
            if mode not in row["cycles"]:
                continue
            l1, l2, pool_fc = re.search(
                rf"^{mode}_LAYERS l1=(\d+) l2=(\d+) pool_fc=(\d+)$", sample, re.M
            ).groups()
            name = mode.lower()
            row[f"{name}_layers"] = {"conv1_relu": int(l1), "conv2_relu": int(l2),
                                     "pool_fc": int(pool_fc)}
            row[f"{name}_equal"] = f"{mode}_DIFF=0" in sample.splitlines()
        samples.append(row)
    return clock_mhz, samples

UTILIZATION = "03_实验与结果/文本与日志/pynq_z2__utilization_placed.rpt"
TIMING = "03_实验与结果/文本与日志/pynq_z2__timing_summary_routed.rpt"
AUTOTILE_UTILIZATION = "03_实验与结果/文本与日志/pynq_z2__autotile__utilization_placed.rpt"
AUTOTILE_TIMING = "03_实验与结果/文本与日志/pynq_z2__autotile__timing_summary_routed.rpt"


def read_pynq_implementation(utilization_source=UTILIZATION, timing_source=TIMING):
    utilization = (ROOT / utilization_source).read_text(encoding="utf-8")
    rows = {}
    for resource in ("Slice LUTs", "Slice Registers", "Block RAM Tile", "DSPs"):
        row = re.search(r"^\|\s*" + resource + r"\s*\|(.+)\|$", utilization, re.M)
        used, _, _, capacity, percent = [value.strip() for value in row[1].split("|")]
        rows[resource] = (used, capacity, percent)
    timing = (ROOT / timing_source).read_text(encoding="utf-8")
    slack = re.search(
        r"^clk_fpga_0[ \t]+(-?\d+\.\d+)[ \t]+\S+[ \t]+\d+[ \t]+\d+[ \t]+(-?\d+\.\d+)",
        timing,
        re.M,
    )
    wns, whs = slack.groups()
    return rows, wns, whs
