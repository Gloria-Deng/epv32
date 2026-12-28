"""Compare two image firmware builds on the widened RTL with the same input."""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
TRACE = ROOT / "03_实验与结果/results/bench/image_conv2_weight_trace_20261205"
sys.path.insert(0, str(ROOT))
from tools.trace_conv2_weights import compatibility_rtl

MODULES = ("epv32_core.v", "epv32_alu.v", "epv32_rf.v", "epv32_csr.v", "epv32_muldiv.v",
           "epv32_epv.v", "epv32_soc.v", "board/epv32_pynq_top.v")
KEYS = ("entry", "end", "weights", "weights_end", "activations", "activations_end",
        "multipliers", "multipliers_end")


def ranges(elf):
    nm = shutil.which("riscv64-unknown-elf-nm") or "E:/msys64/ucrt64/bin/riscv64-unknown-elf-nm.exe"
    output = subprocess.check_output([nm, "-S", str(elf)], text=True)
    symbols = {}
    for line in output.splitlines():
        parts = line.split()
        if len(parts) == 4:
            start = int(parts[0], 16)
            symbols[parts[3]] = (start, start + int(parts[1], 16))
    conv2 = next(name for name in symbols if name.startswith("at_cifar10_int8_op_conv2.") and "without" not in name)
    return symbols[conv2] + symbols["at_cifar10_int8_w_conv2"] + symbols["l1a"] + symbols["at_cifar10_int8_m_conv2"]


def main(size=10):
    old_path = TRACE / "firmware/current_bundle/image10/src" if size == 10 else Path("E:/codexproject/epv32_day8_night12_base/image12/src")
    new_path = Path("E:/codexproject/epv32_day8_wide_auto/image10/src" if size == 10 else "E:/codexproject/epv32_day8_night12/image12/src")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous-src", type=Path, default=old_path)
    parser.add_argument("--new-src", type=Path, default=new_path)
    parser.add_argument("--out", type=Path, default=Path("E:/codexproject/day8_ab"))
    args = parser.parse_args()
    out = args.out.resolve()
    rtl = compatibility_rtl(out)
    bench = HERE / ("ab_bench.v" if size == 10 else "ab_bench12.v")
    image = TRACE / "image10.mem" if size == 10 else ROOT / "03_实验与结果/results/bench/image_resolution_20261205/image12.mem"
    if image.resolve() != out / image.name:
        shutil.copyfile(image, out / image.name)
    simulator = out / f"ab{size}.vvp"
    subprocess.run(["iverilog", "-g2012", "-DEPV_ENABLE_VREQ4_RELU", "-s", "pynq_conv2_profile",
                    "-I", str(rtl), "-o", str(simulator), str(bench), *(str(rtl / item) for item in MODULES)],
                   cwd=ROOT, check=True)
    answers = []
    for tag, src in (("previous", args.previous_src), ("widened", args.new_src)):
        folder = out / f"{tag}{size}"
        folder.mkdir(exist_ok=True)
        for filename in ("firmware_lo.mem", "firmware_hi.mem"):
            shutil.copyfile(src / filename, folder / filename)
        options = [f"+{key}={value:08x}" for key, value in zip(KEYS, ranges(src / "firmware.elf"), strict=True)]
        execution = subprocess.run(["vvp", str(simulator), *options], cwd=folder, capture_output=True,
                                   text=True, encoding="utf-8", errors="replace", timeout=900, check=True)
        result = next((line for line in execution.stdout.splitlines() if line.startswith("RESULTS ")), None)
        if result is None:
            raise SystemExit(f"{tag} firmware did not return an image result.\n{execution.stdout[-800:]}")
        print(f"{tag} {result}", flush=True)
        answers.append(result.split()[1:])
    # The packed first-pass scores, mirror decision and final scores exclude all cycle counts.
    before, after = answers
    equal = before[3:7] == after[3:7] and before[9:14] == after[9:14]
    print(f"Scores and mirror decision equal: {equal}. Conv2 cycles: {before[1]} -> {after[1]}.")
    return int(not equal)


if __name__ == "__main__":
    raise SystemExit(main())
