"""Compare the same 00.png with both FPGA layouts and both image programs."""
# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
import csv
import os
from pathlib import Path
from time import perf_counter

from finals_check import out, s, ROOT


def run(dest):
    dest.mkdir(parents=True, exist_ok=True)
    source = s.STATIC/"samples/00.png"
    with source.open("rb") as stream:
        image = s.image_features(stream, 12).tobytes()
    independent = ROOT/"03_实验与结果/results/pynq_z2/image_night12_wbuf36_independent_30mhz"
    if (s.QUADRANT_OVERLAY/"image10.bin").read_bytes() != (independent/"image10.bin").read_bytes():
        raise ValueError("Comparison firmware differs")
    records = []
    for target, folder, resident in (("resident", s.QUADRANT_OVERLAY, True),
                                    ("independent", independent, False)):
        board = s.Board(os.getenv("EPV32_DEMO_HOST", "192.168.2.99"),
                        os.environ["EPV32_DEMO_USER"], os.environ["EPV32_DEMO_PASSWORD"],
                        clock=30, folder="epv32-layouts", overlay_dir=folder,
                        prefer_resident=resident, combine_requests=True)
        if resident:
            board.resident_binary = s.FINAL_RESIDENT
        try:
            ready = board.run()
            print(target, ready["clock_mhz"], flush=True)
            for compare in ([False, True] if resident else [True]):
                t = perf_counter()
                reply = board.run(image=image, model="image10", compare=compare, adaptive=False)
                ms = 1000*(perf_counter()-t)
                selection = reply["switch"]
                layers = reply["autotile_layers"]
                entry = dict(fpga=target, program=selection["program"], source="00.png", size=12,
                             clock_mhz=ready["clock_mhz"], written=selection["firmware_bytes"],
                             scalar=reply.get("scalar_cycles"), epv=reply.get("epv_cycles"),
                             conv1=layers[0], conv2=layers[1], pool_fc=layers[2],
                             sum3=reply["autotile_cycles"], whole=reply.get("image_cycles"),
                             board_request_ms=round(ms, 4), scores=reply["scores"])
                records.append(entry)
                print(entry, flush=True)
        finally:
            board.close()
    if not all(r["scores"] == records[0]["scores"] for r in records):
        raise ValueError("Classification differs")
    with (dest/"image12_layouts.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path, default=out/"experience")
    run(parser.parse_args().out)
