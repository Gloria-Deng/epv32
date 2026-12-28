#!/usr/bin/env python3
"""Verify independent/resident weight ranges and preserve the old collision evidence."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
import sys
sys.path.insert(0, str(ROOT / "flow"))
import toolchain_env as tc_env
WORK = tc_env.default_work_dir("epv32_enhanced_rebuild_20261207/current12")
NM = tc_env.find_tool("riscv64-unknown-elf-nm") or Path("riscv64-unknown-elf-nm")
OBJDUMP = tc_env.find_tool("riscv64-unknown-elf-objdump") or Path("riscv64-unknown-elf-objdump")
OLD_RESIDENT = HERE / "old_resident.bin"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def symbols(path):
    text = subprocess.check_output([str(NM), "-S", "-n", str(path)], text=True, encoding="utf-8")
    table = {}
    for line in text.splitlines():
        fields = line.split()
        if len(fields) == 4:
            table[fields[3]] = {"address": int(fields[0], 16), "bytes": int(fields[1], 16)}
    return table


def main():
    global WORK, NM, OBJDUMP
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--toolchain", type=Path, default=NM.parent)
    parser.add_argument("--output", type=Path, default=HERE / "layout_verification.json")
    parser.add_argument("--independent-address", type=lambda value: int(value, 0), default=0x800075EC)
    parser.add_argument("--independent-unaligned", action="store_true")
    args = parser.parse_args()
    WORK = args.work
    NM, OBJDUMP = args.toolchain / NM.name, args.toolchain / OBJDUMP.name
    independent_elf = WORK / "image10/src/firmware.elf"
    resident_elf = WORK / "shared/resident.elf"
    independent = symbols(independent_elf)
    resident = symbols(resident_elf)
    independent_weight = independent["at_cifar10_int8_w_conv2"]
    resident_weight = resident["epv32_image10_cifar10_int8_w_conv2"]
    image8_weight = resident["epv32_image8_cifar10_int8_w_conv2"]
    independent_bin = (WORK / "image10/src/firmware.bin").read_bytes()
    resident_bin = (WORK / "shared/resident.bin").read_bytes()
    def extract(data, item):
        start = item["address"] - 0x80000000
        return data[start:start + item["bytes"]]
    def qualifying(item):
        return sum(((item["address"] + i * 16) & 0xf) == 0xc for i in range(576))
    checks = {
        "independent_address": independent_weight["address"] == args.independent_address,
        "independent_layout_as_expected": qualifying(independent_weight) == (0 if args.independent_unaligned else 576),
        "resident_image10_576_addresses_end_in_C": qualifying(resident_weight) == 576,
        "resident_image8_576_addresses_end_in_C": qualifying(image8_weight) == 576,
        "resident_image10_weights_equal_independent": extract(resident_bin, resident_weight) == extract(independent_bin, independent_weight),
        "resident_image10_weights_differ_from_image8": extract(resident_bin, resident_weight) != extract(resident_bin, image8_weight),
        "resident_fits_ram": len(resident_bin) <= 48 * 1024 - 512,
    }
    listing = subprocess.check_output([str(OBJDUMP), "-d", "--disassemble=epv32_image10_request", str(resident_elf)],
                                      text=True, encoding="utf-8")
    (HERE / "logs" / f"{args.output.stem}_resident_image10_request_disassembly.txt").write_text(listing, encoding="utf-8")
    all_symbols = subprocess.check_output([str(NM), "-a", "-n", str(resident_elf)], text=True, encoding="utf-8")
    (HERE / "logs" / f"{args.output.stem}_resident_symbols.txt").write_text(all_symbols, encoding="utf-8")
    checks["two_infer_image_implementations"] = len(re.findall(r" t infer_image$", all_symbols, re.M)) == 2
    result = {"work": str(WORK), "independent": independent_weight,
              "independent_qualifying_reads": qualifying(independent_weight), "resident_image10": resident_weight,
              "resident_image8": image8_weight,
              "independent_sha256": sha(WORK / "image10/src/firmware.bin"),
              "resident_sha256": sha(WORK / "shared/resident.bin"),
              "old_resident_sha256": sha(OLD_RESIDENT),
              "old_resident_address": "0x800046D4", "old_resident_qualifying_reads": 0,
              "old_behavior": "Old resident used duplicate generated static names and placed conv2 at 0x800046D4, giving 0/576 qualifying reads. The current12 board sample matched independent scores and cycles, so no 8x8 misroute is claimed.",
              "checks": checks, "all_passed": all(checks.values())}
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    if not result["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
