"""Run EPV32's convolution checks and keyword inference over AXI."""

import argparse
import base64
import ctypes
import os
from pathlib import Path
import re
import struct
import sys
import time

from pynq import Clocks, Overlay

KWS_CLASSIFY_ONLY = 1 << 4
CIFAR_UPLOAD_BALANCED = 29
CIFAR_RESIDENT_HIGH = 27
CIFAR_RESIDENT_HIGH_BALANCED = 26
CIFAR_UPLOAD_COMPARE = 30
CIFAR_UPLOAD_CLASSIFY = 31
CIFAR_STREAM_ID = 0x45505631
CIFAR_ADAPTIVE_ID = 0x45505632
IMAGE_BALANCED_PROTOCOL = b"EPV32_IMAGE_BALANCED_V1\0"
SHARED_FIRMWARE_ID = 0x45505633
SUFFIX_INPUT_ID = 0x45505634
SUFFIX_INPUT_OFFSET = 0x260
FIRMWARE_OFFSET = 0x4000
FIRMWARE_RAM_BYTES = 48 * 1024


def image10_secondary_scale(firmware):
    marker = re.search(rb"EPV32_IMAGE10_SECONDARY(\d+)_V1\0", firmware)
    return int(marker[1]) if marker else 0


def _load_native_writer():
    if sys.byteorder != "little" or os.environ.get("EPV32_PYTHON_IO") == "1":
        return None
    try:
        library = ctypes.CDLL(str(Path(__file__).resolve().with_name("epv32_mmio_write.so")))
        writer = library.epv32_write_words
    except (OSError, AttributeError):
        return None
    writer.argtypes = (ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t)
    writer.restype = None
    return writer


_NATIVE_WRITE_WORDS = _load_native_writer()
NATIVE_WORD_WRITER = _NATIVE_WRITE_WORDS is not None


def write_input_words(input_port, offset, data, *, native=False):
    """Write little-endian words to the input AXI window, padding the last word."""
    if len(data) % 4:
        data += bytes(-len(data) % 4)
    try:
        mapped = memoryview(input_port.array)
    except (AttributeError, TypeError):
        input_port.write(offset, data)
        return
    if offset < 0 or offset % 4 or mapped.itemsize != 4 or mapped.format not in ("I", "L"):
        input_port.write(offset, data)
        return
    if (native and _NATIVE_WRITE_WORDS is not None and isinstance(data, bytes) and data
            and mapped.ndim == 1 and mapped.c_contiguous and not mapped.readonly
            and offset + len(data) <= mapped.nbytes
            and getattr(input_port, "device", None) is not None
            and input_port.device.has_capability("MEMORY_MAPPED")):
        address = ctypes.addressof(ctypes.c_uint32.from_buffer(mapped, offset))
        if address % 4 == 0:
            _NATIVE_WRITE_WORDS(address, data, len(data) // 4)
            return
    words = struct.unpack(f"<{len(data) // 4}I", data)
    # Keep individual 32-bit AXI stores for this device mapping.
    for index, word in enumerate(words, offset // 4):
        mapped[index] = word


def load_firmware(gpio, input_port, firmware):
    if not 0 < len(firmware) <= FIRMWARE_RAM_BYTES - 512:
        raise ValueError("Firmware must fit in 48 KiB RAM with 512 bytes reserved for input")
    gpio.write(0, 0)
    gpio.read(8)
    # crt0 clears the selected program's uninitialized data after reset.
    write_input_words(input_port, FIRMWARE_OFFSET, firmware, native=True)
    input_port.read(0x248)


class ContinuousPort:
    def __init__(self, gpio, input_port):
        self.registers = gpio.mmio.array
        self.input_port = input_port
        self.input_words = input_port.array
        self.sequence = 0
        self.model_sequence = 0
        self._mode = None
        self.suffix_input = input_port.read(0x24C) == SUFFIX_INPUT_ID

    def select_mode(self, mode):
        if mode != self._mode:
            # Complete the mode change before submitting on the other AXI device.
            self.registers[0] = (1 << 31) | (mode << 16)
            self.registers[2]
            self._mode = mode

    def submit(self, features, timings, mode, maximum_id, flags=0, *, suffix=None):
        if not self.sequence:
            self.registers[0] = 0
            self.registers[2]
            self._mode = None
            self.model_sequence = 0
        self.select_mode(mode)
        self.sequence = self.sequence % maximum_id + 1
        self.model_sequence = self.model_sequence % maximum_id + 1
        tag = self.sequence | flags
        upload_start = time.perf_counter_ns()
        write_input_words(self.input_port, 0, features)
        if suffix is not None:
            if not self.suffix_input:
                raise ValueError("Select the shared FPGA configuration with the upper-band keyword input")
            write_input_words(self.input_port, SUFFIX_INPUT_OFFSET, suffix)
        execution_start = time.perf_counter_ns()
        self.input_port.write(0x200, tag)
        deadline = time.monotonic() + 15
        while True:
            completed = int(self.input_words[0x204 // 4])
            if completed == tag:
                break
            if time.monotonic() >= deadline:
                self.sequence = 0
                raise RuntimeError("EPV32 did not finish the inference request")
            time.sleep(0.00005)
        read_start = time.perf_counter_ns()
        timings.update(axi_upload_ms=(execution_start - upload_start) / 1e6,
                       arm_wait_ms=(read_start - execution_start) / 1e6)
        return read_start


class ContinuousImages(ContinuousPort):
    def __init__(self, gpio, input_port):
        super().__init__(gpio, input_port)
        self.adaptive = input_port.read(0x224) == CIFAR_ADAPTIVE_ID
        self.balanced = False
        self.balanced_margin = 8
        self.image_mode = CIFAR_UPLOAD_CLASSIFY

    def run(self, features, timings, adaptive=None, *, mirror_margin=None):
        if adaptive is not None and not self.adaptive:
            raise ValueError("This overlay does not support adaptive image inference")
        mode = self.image_mode
        if mirror_margin is not None:
            if not self.balanced or not adaptive or mirror_margin != self.balanced_margin:
                raise ValueError(f"Selected firmware does not support mirror margin {mirror_margin}")
            mode = CIFAR_RESIDENT_HIGH_BALANCED if mode == CIFAR_RESIDENT_HIGH else CIFAR_UPLOAD_BALANCED
        maximum_id = 0x7FFFFFFF if self.adaptive else 0xFFFFFFFF
        read_start = self.submit(features, timings, mode, maximum_id, 1 << 31 if adaptive else 0)
        words = self.input_words[0x208 // 4:0x220 // 4].tolist()
        result = {}
        if adaptive is not None:
            counts, mirror_cycles, image_cycles, *final = self.input_words[0x228 // 4:0x248 // 4].tolist()
            result = {"inference_count": counts & 0xFF, "margin": (counts >> 8) & 0xFF,
                      "mirror_cycles": mirror_cycles, "image_cycles": image_cycles,
                      "final_scores": list(struct.unpack("<10h", struct.pack("<5I", *final)))}
            prediction = (counts >> 16) & 0xFF
            if prediction:
                result["firmware_prediction"] = prediction - 1
        timings["axi_read_ms"] = (time.perf_counter_ns() - read_start) / 1e6
        return b"EPV\x01" + struct.pack("<6I", *words)[:22], self.model_sequence, result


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
            write_input_words(input_port, 0, features)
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
