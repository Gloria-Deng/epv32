"""Exercise the same selections that are used during the live demo."""
# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
import csv
from io import BytesIO
import os
from time import perf_counter

from finals_check import s

def request_set(live=False, output=None):
    release = s.load_release_config(s.QUADRANT_OVERLAY)
    if live:
        board = s.Board(os.environ.get("EPV32_DEMO_HOST", "192.168.2.99"), os.environ["EPV32_DEMO_USER"],
                        os.environ["EPV32_DEMO_PASSWORD"], clock=30, folder=s.QUADRANT_FOLDER,
                        overlay_dir=s.QUADRANT_OVERLAY)
    else:
        board = s.OfflineReplayBoard(release)
    client = s.create_app(board, release=release, auto_offline_fallback=False).test_client()
    sample = (s.STATIC / "samples/00.png").read_bytes()
    records = []
    try:
        for name in ("connect", "image", "keyword", "image", "0", "image", "keyword", "0", "road"):
            path = "/api/connect" if name == "connect" else "/api/infer/" + name
            args = ({"data": {"image": (BytesIO(sample), "00.png"), "compare": "false"}} if name == "image"
                    else {"json": {"sample_index": 0}})
            start = perf_counter()
            res = client.post(path, **args)
            elapsed = (perf_counter() - start) * 1000
            item = res.get_json()
            if res.status_code != 200:
                raise RuntimeError(f"{path} {res.status_code} {item.get('error')}")
            selection = item.get("switch", item)
            record = dict(action=name, live=item["hardware_live"], model=selection.get("model"),
                          program=selection.get("program"), written_bytes=selection.get("firmware_bytes"),
                          request_id=item.get("core_request_id"), clock_mhz=item.get("clock_mhz"),
                          layers=item.get("autotile_layers"), kernel_cycles=item.get("autotile_cycles"),
                          image_cycles=item.get("image_cycles"), speech_cycles=item.get("cycles"),
                          scores=item.get("scores"), source=item.get("source_name"), api_ms=round(elapsed, 3))
            records.append(record)
            print(record, flush=True)
            if name == "image":
                if len(records) == 2:
                    preview = item["input_preview"]
                elif preview != item["input_preview"]:
                    raise RuntimeError("前后两张图像的实际输入不同")
        if any(r["scores"] != records[1]["scores"] for r in records if r["action"] in ("image", "0")):
            raise RuntimeError("同一张图在常驻与比较程序上的十类分数不同")
        if live:
            if records[2]["scores"] != records[6]["scores"]:
                raise RuntimeError("同一录音的分数不同")
            sequence = records[1:4]
            ids = [row["request_id"] for row in sequence]
            if any(row["program"] != "resident" or row["written_bytes"] != 0 for row in sequence):
                raise RuntimeError("图声切换期间重新装入程序")
            if ids != list(range(ids[0], ids[0]+3)):
                raise RuntimeError(f"图声请求顺序不连续 {ids}")
        if output:
            with open(output, "w", newline="", encoding="utf-8-sig") as stream:
                writer = csv.DictWriter(stream, fieldnames=records[0])
                writer.writeheader()
                writer.writerows(records)
    finally:
        board.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--output")
    args = parser.parse_args()
    request_set(args.live, args.output)
