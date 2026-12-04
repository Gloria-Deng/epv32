"""Serve repeated inference requests in one PYNQ shell session."""

import base64
import json
from pathlib import Path
import re
import struct
import sys

from pynq import Clocks, MMIO, Overlay
from run_epv32 import CIFAR_STREAM_ID, CIFAR_UPLOAD_CLASSIFY, CIFAR_UPLOAD_COMPARE, ContinuousImages, run_sample


PREFIX = "EPV32_DEMO "
CONVOLUTION_COUNTS = tuple(f"conv{layer}_{metric}" for layer in (1, 2)
                           for metric in ("vector_words", "vector_macs", "vector_stalls"))


def send(payload):
    print(PREFIX + json.dumps(payload), flush=True)


def infer(gpio, sample, rgb, clock_mhz, input_port=None, continuous=None):
    timings = {}
    classify = sample == CIFAR_UPLOAD_CLASSIFY
    poll_interval = 0.0002 if classify else 0.002
    if classify and continuous is not None:
        console, image_id = continuous.run(rgb, timings)
        timings["image_id"] = image_id
    else:
        if continuous is not None:
            continuous.sequence = 0
        console = run_sample(gpio, sample, rgb, report=False, poll_interval=poll_interval, direct=True,
                             timings=timings, raw=classify, input_port=input_port)
    if classify:
        if console.startswith((b"EPV\x01", b"EPV\x02")):
            result_size = struct.calcsize("<4sIII10b")
            profiled = console[3] == 2
            if len(console) != result_size + (24 if profiled else 0):
                raise RuntimeError("EPV32 sent an incomplete image result")
            _, l1, l2, pool_fc, *scores = struct.unpack_from("<4sIII10b", console)
            if profiled:
                timings.update(zip(CONVOLUTION_COUNTS, struct.unpack_from("<6I", console, result_size)))
            return {"sample": sample, "label": None, "clock_mhz": clock_mhz,
                    "scores": scores, "prediction": max(range(len(scores)), key=scores.__getitem__),
                    "autotile_cycles": l1 + l2 + pool_fc, "autotile_layers": [l1, l2, pool_fc], **timings}
        console = console.decode("ascii", errors="replace").replace("\r", "")
    modes = {name: (int(cycles), int(prediction)) for name, cycles, prediction in
             re.findall(r"^MODE (\w+) cycles=(\d+) top1=(\d+)", console, re.MULTILINE)}
    scores = re.search(r"^LOGITS=([\d -]+)$", console, re.MULTILINE)
    if not scores:
        raise RuntimeError("EPV32 did not return class scores")
    result = {"sample": sample, "label": None, "scores": [int(score) for score in scores[1].split()],
              "clock_mhz": clock_mhz, **timings}
    if rgb is None:
        summary = re.search(r"^SAMPLE=(\d+) LABEL=(\d+)$", console, re.MULTILINE)
        if not summary or int(summary[1]) != sample or "REF_OK=1" not in console:
            raise RuntimeError("EPV32 returned a different built-in sample or reference result")
        result["label"] = int(summary[2])
    if sample != CIFAR_UPLOAD_CLASSIFY:
        if "EQ01=1 EQ02=1" not in console or ("AUTOTILE" in modes and "AUTOTILE_DIFF=0" not in console):
            raise RuntimeError("EPV32 execution paths returned different results")
        result["epv_cycles"], result["prediction"] = modes["EPV"]
        result["scalar_cycles"], _ = modes["SCALAR"]
        result["speedup"] = result["scalar_cycles"] / result["epv_cycles"]
    if "AUTOTILE" in modes:
        result["autotile_cycles"], result["prediction"] = modes["AUTOTILE"]
        layers = re.search(r"^AUTOTILE_LAYERS l1=(\d+) l2=(\d+) pool_fc=(\d+)$", console, re.MULTILINE)
        if layers:
            result["autotile_layers"] = [int(value) for value in layers.groups()]
    if rgb is not None and "autotile_cycles" not in result:
        raise RuntimeError("The selected overlay does not provide AutoTile image inference")
    return result


def main():
    folder = Path(__file__).resolve().parent
    manifest = folder / "cifar_input.txt"
    size, samples = map(int, manifest.read_text(encoding="ascii").split()) if manifest.is_file() else (8, 24)
    overlay = Overlay(str(folder / "epv32_pynq.bit"), download=False)
    if "--reload" in sys.argv[1:] or not overlay.is_loaded():
        overlay.download()
    input_memory = overlay.mem_dict.get("epv_input") or overlay.ip_dict.get("epv_input")
    input_port = (MMIO(input_memory["phys_addr"], input_memory["addr_range"], device=overlay.device)
                  if input_memory else None)
    continuous = (ContinuousImages(overlay.epv_control, input_port)
                  if input_port is not None and input_port.read(0x220) == CIFAR_STREAM_ID else None)
    ready = {"ready": True, "clock_mhz": Clocks.fclk0_mhz, "image_size": size,
             "continuous_image": continuous is not None}
    send(ready)

    for line in sys.stdin:
        try:
            command, *payload = line.split()
            if not overlay.is_loaded():
                overlay.download()
                if continuous is not None:
                    continuous.sequence = 0
                ready["clock_mhz"] = Clocks.fclk0_mhz
            if command == "status":
                send(ready)
                continue
            rgb = None
            if command in ("image", "compare"):
                sample = CIFAR_UPLOAD_COMPARE if command == "compare" else CIFAR_UPLOAD_CLASSIFY
                if len(payload) != 1:
                    raise ValueError("Expected one encoded RGB input")
                rgb = base64.b64decode(payload[0], validate=True)
                if len(rgb) != size * size * 3:
                    raise ValueError(f"Expected one {size} × {size} compact RGB input")
            else:
                sample = int(command)
                if not 0 <= sample < samples:
                    raise ValueError("Sample is outside the firmware image table")
            send(infer(overlay.epv_control, sample, rgb, ready["clock_mhz"], input_port, continuous))
        except (RuntimeError, ValueError, KeyError, OSError) as exc:
            send({"error": str(exc)})


if __name__ == "__main__":
    main()
