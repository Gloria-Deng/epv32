"""Run EPV32's convolution checks and keyword inference over AXI."""

import argparse
import base64
from pathlib import Path
import re
import struct
import sys
import time

from pynq import Clocks, Overlay

KWS_CLASSIFY_ONLY = 1 << 4
CIFAR_UPLOAD_COMPARE = 30
CIFAR_UPLOAD_CLASSIFY = 31
CIFAR_STREAM_ID = 0x45505631


class ContinuousImages:
    def __init__(self, gpio, input_port):
        self.registers = gpio.mmio.array
        self.input_port = input_port
        self.sequence = 0

    def run(self, features, timings):
        if not self.sequence:
            # Complete the GPIO writes before submitting work on the input AXI device.
            self.registers[0] = 0
            self.registers[2]
            self.registers[0] = (1 << 31) | (CIFAR_UPLOAD_CLASSIFY << 16)
            self.registers[2]
        self.sequence = self.sequence % 0xFFFFFFFF + 1
        upload_start = time.perf_counter_ns()
        self.input_port.write(0, features + bytes(-len(features) % 4))
        execution_start = time.perf_counter_ns()
        self.input_port.write(0x200, self.sequence)
        deadline = time.monotonic() + 15
        while True:
            completed = self.input_port.read(0x204)
            if completed == self.sequence:
                break
            if time.monotonic() >= deadline:
                self.sequence = 0
                raise RuntimeError("EPV32 did not finish the continuous image request")
            time.sleep(0.00005)
        read_start = time.perf_counter_ns()
        words = [self.input_port.read(address) for address in range(0x208, 0x220, 4)]
        timings.update(axi_upload_ms=(execution_start - upload_start) / 1e6,
                       arm_wait_ms=(read_start - execution_start) / 1e6,
                       axi_read_ms=(time.perf_counter_ns() - read_start) / 1e6)
        return b"EPV\x01" + struct.pack("<6I", *words)[:22], completed


def run_sample(gpio, sample, features=None, fallback=None, report=True, poll_interval=0.02,
               direct=False, timings=None, raw=False, input_port=None):
    control = (1 << 31) | (sample << 16)
    registers = gpio.mmio.array
    if direct:
        def write_control(value):
            registers[0] = value

        def read_status():
            return int(registers[2])
    else:
        def write_control(value):
            gpio.write(0x00, value)

        def read_status():
            return gpio.read(0x08)

    write_control(0)
    upload_start = time.perf_counter_ns()
    if features is not None:
        if input_port is not None:
            # The reset and input registers are on separate AXI devices.
            read_status()
            input_port.write(0, features + bytes(-len(features) % 4))
            input_port.read(0)
        else:
            for i in range(0, len(features), 2):
                pair = int.from_bytes(features[i:i + 2], "little")
                registers[0] = (1 << 30) | ((i // 2) << 16) | pair
        if report:
            print(f"KWS_CLIP={sample} FEATURE_BYTES={len(features)} "
                  f"AXI_UPLOAD_US={(time.perf_counter_ns() - upload_start) // 1000}", flush=True)
    execution_start = time.perf_counter_ns()
    write_control(control)
    deadline = time.monotonic() + 15
    status = read_status()
    while not status & (1 << 31) and time.monotonic() < deadline:
        time.sleep(poll_interval)
        status = read_status()

    read_start = time.perf_counter_ns()
    length = (status >> 8) & 0xFFF
    output = bytearray()
    for address in range(length):
        write_control(control | address)
        output.append(read_status() & 0xFF)
    if timings is not None:
        timings.update(axi_upload_ms=(execution_start - upload_start) / 1e6,
                       arm_wait_ms=(read_start - execution_start) / 1e6,
                       axi_read_ms=(time.perf_counter_ns() - read_start) / 1e6)
    if not raw:
        console = output.decode("ascii", errors="replace").replace("\r", "")
        if report:
            print(console, end="", flush=True)
    if not status & (1 << 31):
        raise RuntimeError(f"EPV32 sample {sample} did not finish")
    exit_code = (status >> 20) & 0xFF
    if exit_code:
        raise RuntimeError(f"EPV32 sample {sample} returned {exit_code}")
    if raw:
        return bytes(output)
    if not report:
        return console

    if fallback:
        traps = re.search(r"^TRAPS total=(\d+)$", console, re.M)
        if not traps or bool(int(traps[1])) != (fallback == "software"):
            raise RuntimeError(f"Unexpected EPV exception count for {fallback} overlay")
        return
    cycles = {mode: int(count) for mode, count in re.findall(r"MODE (\w+) cycles=(\d+)", console)}
    print(f"SCALAR/EPV={cycles['SCALAR'] / cycles['EPV']:.2f}x", flush=True)
    if "AUTOTILE" in cycles:
        auto = cycles["AUTOTILE"]
        print(f"SCALAR/AUTOTILE={cycles['SCALAR'] / auto:.2f}x "
              f"EPV/AUTOTILE={cycles['EPV'] / auto:.2f}x", flush=True)
    if "AUTOTILE_UNFUSED" in cycles:
        saved = cycles["AUTOTILE_UNFUSED"] - cycles["AUTOTILE"]
        print(f"FUSION_SAVED_CYCLES={saved}", flush=True)


def run_keyword_stream(gpio):
    print("KWS_STREAM_READY", flush=True)
    for line in sys.stdin:
        if line.rstrip() == "KWS_BEGIN":
            break
    for index, line in enumerate(sys.stdin):
        features = base64.b64decode(line.strip(), validate=True)
        if len(features) != 512:
            raise ValueError("each keyword window must contain 512 feature bytes")
        console = run_sample(gpio, KWS_CLASSIFY_ONLY, features, report=False, poll_interval=0.002)
        cycles, prediction = re.search(r"^MODE EPV cycles=(\d+) top1=(\d+)$", console, re.M).groups()
        scores = re.search(r"^KWS_LOGITS=([\d -]+)$", console, re.M)[1]
        print(f"KWS_STREAM step={index} cycles={cycles} top1={prediction} scores={scores}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", nargs="*", type=int, help="CIFAR sample indices from 0 to 23")
    feature_arguments = parser.add_mutually_exclusive_group()
    feature_arguments.add_argument("--kws-features", action="append",
                                   help="one 512-byte keyword input encoded in base64")
    feature_arguments.add_argument("--kws-feature-file", type=Path,
                                   help="consecutive 512-byte keyword inputs")
    feature_arguments.add_argument("--kws-stream", action="store_true",
                                   help="read one base64 keyword window per line from standard input")
    parser.add_argument("--fallback", choices=("native", "software"),
                        help="run the convolution and check whether EPV exceptions occurred")
    args = parser.parse_args()
    samples = args.sample or [3]
    if any(sample not in range(24) for sample in samples):
        parser.error("sample indices must be between 0 and 23")
    if args.kws_feature_file:
        packed = args.kws_feature_file.read_bytes()
        if not packed:
            parser.error("the keyword input file must contain at least one sample")
        features = [packed[start:start + 512] for start in range(0, len(packed), 512)]
    else:
        features = [base64.b64decode(item, validate=True) for item in args.kws_features or []]
    if any(len(item) != 512 for item in features):
        parser.error("each keyword input must contain 512 feature bytes")
    overlay = Overlay(str(Path(__file__).with_name("epv32_pynq.bit")))
    print(f"EPV32 FCLK0={Clocks.fclk0_mhz:.3f} MHz", flush=True)
    if args.fallback:
        run_sample(overlay.epv_control, 0, fallback=args.fallback)
    elif args.kws_stream:
        run_keyword_stream(overlay.epv_control)
    elif features:
        for sample, item in enumerate(features):
            run_sample(overlay.epv_control, sample & (KWS_CLASSIFY_ONLY - 1), item, poll_interval=0.002)
    else:
        for sample in samples:
            run_sample(overlay.epv_control, sample)
    print("EPV32_PYNQ_OK", flush=True)


if __name__ == "__main__":
    main()
