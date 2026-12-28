"""Compare the VDOT8 endpoint firmware against Python on recorded features."""

from argparse import ArgumentParser
from pathlib import Path
import csv
import json
import os
import re
import subprocess

import numpy as np

from endpoint_features import ROOT, receptive_fields
from endpoint_int8 import scores


VERSION = "rv32im_zicsr_zifencei"
C_TEST = r"""
#include <stdint.h>
#include "epv32_hw.h"
#include "measured_inputs.h"

extern void reply_endpoint_logits(const int8_t *, int32_t *);

int main(void)
{
    uint32_t total = 0;
    for (int i = 0; i < COUNT; ++i) {
        int32_t out[4];
        uint32_t start = epv_rd_cycle();
        reply_endpoint_logits(input[i], out);
        total += (uint32_t)epv_rd_cycle() - start;
        for (int k = 0; k < 4; ++k)
            if (out[k] != expected[i][k])
                return 1 + 4 * i + k;
    }
    epv_puts("REPLY_ENDPOINT_CYCLES ");
    epv_putu(total);
    epv_puts("\n");
    return 0;
}
"""


def array(rows, name, dtype):
    text = ",\n".join("  {" + ", ".join(map(str, row)) + "}" for row in rows)
    return (f"static const {dtype} {name}[COUNT][{rows.shape[1]}] __attribute__((aligned(16))) = {{\n"
            f"{text}\n}};\n")


def run(command, environment, directory):
    completed = subprocess.run([str(arg) for arg in command], cwd=directory, env=environment,
                               capture_output=True, check=False)
    if completed.returncode:
        raise RuntimeError(completed.stdout.decode(errors="replace") + completed.stderr.decode(errors="replace"))
    return completed.stdout.decode(errors="replace")


def main():
    parser = ArgumentParser(description=__doc__)
    for key in ("bundle", "out", "sim", "training-cache", "toolchain"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    args.out = args.out.resolve()
    work = args.out
    environment = dict(os.environ)
    environment["PATH"] = str(args.toolchain) + os.pathsep + environment["PATH"]
    collected = []
    for name in ("TS3004d.Array1-01", "IS1003d.Array1-01", "validation-continuous"):
        power = np.load(args.training_cache / (name + ".npy"))
        centers = np.linspace(3000, (len(power)-4)*10, 64, dtype=np.int64) // 10 * 10
        collected.append(receptive_fields(power, centers))
    features = np.concatenate(collected).reshape(-1, 64)
    with np.load(args.bundle / "endpoint_weights.npz") as model:
        expected = scores(features, model)
    (work / "measured_inputs.h").write_text(f"#define COUNT {len(features)}\n"
                                          + array(features, "input", "int8_t")
                                          + array(expected, "expected", "int32_t"), encoding="ascii")
    tester = work / "test.c"
    tester.write_text(C_TEST, encoding="ascii")
    elf = work / "endpoint.elf"
    binary = work / "endpoint.bin"
    impl = Path(__file__).with_name("reply_endpoint.c").resolve()
    run([args.toolchain / "riscv64-unknown-elf-gcc.exe", f"-march={VERSION}", "-mabi=ilp32",
         "-O2", "-nostdlib", "-nostartfiles", "-DEPV32_REPLY_VECTOR",
         "-I", ROOT / "01_设计源码/sw/inc", "-I", args.bundle.resolve(), "-T", ROOT / "01_设计源码/sw/mem/epv32.ld",
         ROOT / "01_设计源码/sw/mem/crt0.S", ROOT / "01_设计源码/sw/lib/platform.c", impl, tester,
         "-lgcc", "-o", elf], environment, work)
    run([args.toolchain / "riscv64-unknown-elf-objcopy.exe", "-O", "binary", elf, binary], environment, work)
    capture = work / "output.json"
    environment.update(EPV_IMAGE=str(binary), EPV_BASE="0x80000000", EPV_MAXCYC="5000000",
                       EPV_RESULT=str(capture), EPV_TRACE="", EPV_TOHOST="0")
    run([args.sim.resolve()], environment, work)
    result = json.loads(capture.read_text(encoding="utf-8"))
    if result["stop_reason"] != "COMMIT" or result["commit_val"] != 0:
        raise ValueError(result)
    serial = " ".join(str(item) for item in result.values() if isinstance(item, str))
    cycles = int(re.search(r"REPLY_ENDPOINT_CYCLES (\d+)", serial)[1])
    row = dict(features=len(features), integer_scores=expected.size, cycles=cycles,
               mean_cycles=round(cycles / len(features), 3), verification_image_bytes=binary.stat().st_size)
    with (work / "endpoint_verification.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, list(row))
        writer.writeheader()
        writer.writerow(row)
    print(row)


if __name__ == "__main__":
    main()
