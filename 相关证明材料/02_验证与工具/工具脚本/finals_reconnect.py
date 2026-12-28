"""Use a simulated lost response, then reopen the real board in the same app."""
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
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from finals_check import s, out
from finals_audio import demonstrate


def recover(folder):
    folder.mkdir(parents=True, exist_ok=True)
    config=s.load_release_config(s.QUADRANT_OVERLAY)
    board=s.Board(os.getenv("EPV32_DEMO_HOST","192.168.2.99"),os.environ["EPV32_DEMO_USER"],
                  os.environ["EPV32_DEMO_PASSWORD"],clock=30,folder=s.QUADRANT_FOLDER,
                  overlay_dir=s.QUADRANT_OVERLAY, prefer_resident=True)
    rows=[]
    image=(s.STATIC/"samples/00.png").read_bytes()
    def post(client, label, connect=False, strict=False):
        t=perf_counter()
        response = (client.post("/api/connect") if connect else
                    client.post("/api/infer/image",data={"image":(BytesIO(image),"00.png"),"compare":"false"}))
        ms=(perf_counter()-t)*1000
        item=response.get_json()
        row=dict(step=label, status=response.status_code, live=item.get("hardware_live"),
                 reconnect=item.get("can_reconnect"), elapsed_ms=round(ms,3), scores=item.get("scores"),
                 cycles=item.get("image_cycles"), written=item.get("switch",item).get("firmware_bytes"))
        rows.append(row)
        print(row,flush=True)
        if response.status_code != (503 if strict else 200):
            raise RuntimeError(str(item.get("error")))
        return row

    try:
        normal=s.create_app(board,release=config).test_client()
        strict=s.create_app(board,release=config,auto_offline_fallback=False).test_client()
        local=s.create_app(s.OfflineReplayBoard(config),release=config).test_client()
        post(normal,"initial",True)
        first=post(normal,"board")
        with patch.object(board,"run",side_effect=EOFError("lost reply (rehearsal)")):
            offline=post(normal,"fallback")
            post(strict,"strict",strict=True)
        board.close()
        post(normal,"reconnect",True)
        last=post(normal,"board again")
        if not (first["live"] and last["live"] and offline["live"] is False and
                first["scores"]==last["scores"]==offline["scores"] and first["cycles"]==last["cycles"]):
            raise ValueError("source or result differs")
        with (folder/"reconnect.csv").open("w",newline="",encoding="utf-8-sig") as stream:
            writer=csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        demonstrate(strict,local,folder/"speech-live.csv",True)
    finally:
        board.close()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=out/"experience")
    recover(parser.parse_args().out)
