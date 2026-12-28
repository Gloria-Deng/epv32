"""Count real second-convolution reads in the existing PYNQ-Z2 RTL simulation."""

import argparse
from pathlib import Path
import re
from shutil import copyfile
import subprocess
import sys

import numpy as np

STUDY = Path(__file__).resolve().parent
ROOT = STUDY.parents[2]
sys.path.insert(0, str(ROOT / "tools"))

from eval_cifar_flip import array_batches


def count(simulator, work, firmware, nm):
    src = firmware / "image10/src"
    work.mkdir(exist_ok=True)
    for name in ("firmware_lo.mem", "firmware_hi.mem"):
        copyfile(src / name, work / name)
    symbols = {}
    for line in subprocess.check_output([nm, "-S", src / "firmware.elf"], text=True).splitlines():
        if found := re.fullmatch(r"([0-9a-f]+) ([0-9a-f]+) [tBr] (\S+)", line):
            address, size = (int(value, 16) for value in found.groups()[:2])
            symbols[found[3]] = address, address + size
    entry = next(name for name in symbols if name.startswith("at_cifar10_int8_op_conv2.")
                 and "without" not in name)
    addresses = [symbols[name] for name in (entry, "at_cifar10_int8_w_conv2", "l1a", "at_cifar10_int8_m_conv2")]
    keys = ("entry", "end", "weights", "weights_end", "activations", "activations_end",
            "multipliers", "multipliers_end")
    options = [f"+{key}={addr:08x}" for key, addr in zip(keys, sum(addresses, ()), strict=True)]
    completed = subprocess.run(["vvp", simulator, *options], cwd=work, text=True,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if completed.returncode:
        raise RuntimeError(completed.stdout)
    return completed.stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("before", "after", "photos", "nm", "work", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    rtl = ROOT / "rtl"
    sources = [rtl / name for name in ("epv32_core.v", "epv32_alu.v", "epv32_rf.v", "epv32_csr.v",
                                       "epv32_muldiv.v", "epv32_epv.v", "epv32_soc.v", "board/epv32_pynq_top.v")]
    fixture = STUDY.parent / "image_resolution_20261205/pynq_conv2_profile12.v"
    simulator = work / "conv2.vvp"
    subprocess.run(["iverilog", "-g2012", "-s", "pynq_conv2_profile", "-I", rtl, "-o", simulator, fixture,
                    *sources], check=True)
    with np.load(args.photos) as source:
        image, _ = next(array_batches(source["images"][:1], source["labels"][:1], None, 12))
    words = np.frombuffer(image.tobytes(), dtype="<u4")
    binary_input = "".join(f"{word:08x}\n" for word in words)
    (work / "image12.mem").write_text(binary_input, encoding="ascii")
    results = []
    for name, firmware in (("before", args.before), ("after", args.after)):
        folder = work / name
        folder.mkdir(exist_ok=True)
        results.append(name + "\n" + count(simulator, folder, firmware, args.nm))
    outcome = "\n".join(results)
    print(outcome)
    args.out.write_text(outcome, encoding="utf-8")


if __name__ == "__main__":
    main()
