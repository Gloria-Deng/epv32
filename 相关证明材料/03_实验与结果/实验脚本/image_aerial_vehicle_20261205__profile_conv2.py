"""Run the existing RTL read counters on the two convolution schedules."""

import argparse
from pathlib import Path
import shutil
import subprocess


ROOT = Path(__file__).resolve().parents[3]
BENCH = ROOT / "03_实验与结果/results/bench"
RTL = ROOT / "rtl"


def address_ranges(elf, nm):
    symbols = {}
    for line in subprocess.check_output([nm, "-S", elf], text=True).splitlines():
        parts = line.split()
        if len(parts) != 4:
            continue
        address, size, _, name = parts
        start = int(address, 16)
        symbols[name] = (start, start + int(size, 16))
    conv2 = next(name for name in symbols
                 if name.startswith("at_cifar10_int8_op_conv2.") and "without" not in name)
    return symbols[conv2], symbols["at_cifar10_int8_w_conv2"], symbols["l1a"], symbols["at_cifar10_int8_m_conv2"]


def measure(size, pairs, out, nm):
    if size == 10:
        bench = BENCH / "image_conv2_20261205/pynq_conv2_loads.v"
        pic = BENCH / "cifar10_conv2_20261204/image10.mem"
    else:
        bench = BENCH / "image_resolution_20261205/pynq_conv2_profile12.v"
        pic = bench.with_name("image12.mem")
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(pic, out / pic.name)
    modules = ("epv32_core.v", "epv32_alu.v", "epv32_rf.v", "epv32_csr.v", "epv32_muldiv.v",
               "epv32_epv.v", "epv32_soc.v", "board/epv32_pynq_top.v")
    simulator = (out / "profile.vvp").resolve()
    subprocess.run(["iverilog", "-g2012", "-s", "pynq_conv2_profile", "-I", RTL,
                    "-o", simulator, bench, *(RTL / name for name in modules)], check=True)
    summaries = []
    for variant, firmware in pairs:
        source = firmware / "image10/src"
        folder = out / variant
        folder.mkdir(exist_ok=True)
        for memory in ("firmware_lo.mem", "firmware_hi.mem"):
            shutil.copyfile(source / memory, folder / memory)
        keys = ("entry", "end", "weights", "weights_end", "activations",
                "activations_end", "multipliers", "multipliers_end")
        intervals = address_ranges(source / "firmware.elf", nm)
        options = [f"+{key}={value:08x}" for key, value in zip(keys, sum(intervals, ()), strict=True)]
        result = subprocess.check_output(["vvp", simulator, *options], cwd=folder, text=True)
        measurements = [line for line in result.splitlines() if line.startswith(("Conv2 cycles=", "conv2 activation_"))]
        summaries.append(f"{size}x{size} {variant}\n" + "\n".join(measurements))
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("previous10", "current10", "previous12", "current12", "out", "report"):
        parser.add_argument("--" + argument, type=Path, required=True)
    parser.add_argument("--nm", default="riscv64-unknown-elf-nm")
    args = parser.parse_args()
    records = measure(10, (("previous", args.previous10), ("current", args.current10)),
                      args.out / "10", args.nm)
    records.extend(measure(12, (("previous", args.previous12), ("current", args.current12)),
                           args.out / "12", args.nm))
    args.report.write_text("\n\n".join(records) + "\n", encoding="utf-8")
    print("\n\n".join(records))


if __name__ == "__main__":
    main()
