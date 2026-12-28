"""Compare two resident images under one unchanged PYNQ overlay."""
# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
from pathlib import Path
from time import perf_counter
import argparse
import csv
import sys
import os

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"demo/pynq_z2"))
import server as s

PROGRAMS={"row":s.QUADRANT_OVERLAY/"resident.bin",
          "fixed":ROOT/"03_实验与结果/固件与内存镜像/finals__image8_4x4.bin","final":s.FINAL_RESIDENT}


def open_board(board_class=s.Board):
    return board_class(os.getenv("EPV32_DEMO_HOST","192.168.2.99"),os.environ["EPV32_DEMO_USER"],
                       os.environ["EPV32_DEMO_PASSWORD"],clock=30,folder="epv32-finals-session",
                       overlay_dir=s.QUADRANT_OVERLAY,prefer_resident=True,combine_requests=True)


def load_program(board, name, initial=False):
    path=PROGRAMS[name]
    t=perf_counter()
    if initial:
        board.resident_binary=path
        board.run()
        sent=perf_counter()
        selected=board.select_model("image")
    else:
        with board.lock:
            with board.connection.open_sftp() as transfer:
                transfer.put(str(path), f"/home/{board.user}/{board.folder}/resident.bin")
            sent=perf_counter()
            selected=board.exchange("reload-resident")
            if selected.get("error"):
                raise RuntimeError(selected["error"])
            board.update_model_status(selected)
    done=perf_counter()
    if selected["firmware_bytes"]!=path.stat().st_size or selected["image_size"]!=8:
        raise ValueError("The selected resident program or input size is different")
    return dict(variant=name,initial=initial,bytes=selected["firmware_bytes"],clock=board.ready["clock_mhz"],
                transfer_ms=1000*(sent-t),write_request_ms=1000*(done-sent),arm_load_ms=selected["load_ms"])


def single12():
    with (s.STATIC/"samples/00.png").open("rb") as stream:
        pixels=s.image_features(stream,12).tobytes()
    old=ROOT/"03_实验与结果/图表与数据表格/conv2_4x4_bias_reuse_20261206__board_23645.csv"
    with old.open() as stream:
        row=next(csv.DictReader(stream))
    scores=[int(v) for k,v in row.items() if k.startswith("original_") and k!="original_prediction"]
    start=perf_counter()
    board=open_board()
    board.resident_binary=s.FINAL_RESIDENT
    try:
        state=board.run()
        board.select_model("image10")
        ready=perf_counter()
        result=board.run(image=pixels,adaptive=False,model="image10")
        print("准备和请求秒数",round(ready-start,3),round(perf_counter()-ready,3))
        print("12×12 网页 00，历史整图",row["image_cycles"],scores)
        print("本次板卡 MHz、遍数、三段周期、整图周期、十类分数",state["clock_mhz"],result["inference_count"],
              result["autotile_layers"],result["image_cycles"],result["scores"])
        if scores!=result["scores"]:
            raise ValueError("同图输出有差异")
        print("十类一致，整图少",int(row["image_cycles"])-result["image_cycles"],"周期")
    finally:
        board.close()


def compare(index):
    t=perf_counter()
    path=s.STATIC/f"samples/{index:02}.png"
    with path.open("rb") as stream:
        pixels=s.image_features(stream,8).tobytes()
    board=open_board()
    print(f"网页 {index:02} 号图 → 8×8 快速档。正在连接 PYNQ-Z2，同一会话只配置一次硬件。",flush=True)
    results=[]
    try:
        for variant,label in (("row","原程序"),("final","优化后")):
            load=load_program(board,variant,initial=not results)
            print(label,"·",load["clock"],"MHz · 准备 %.2f 秒 · 写入 %d B"%((
                  load["transfer_ms"]+load["write_request_ms"])/1000, load["bytes"]),flush=True)
            start=perf_counter()
            r=board.run(image=pixels,model="image",adaptive=True)
            elapsed=(perf_counter()-start)*1000
            print("首遍",r["scores"],"前两名差",r["margin"],"实际",r["inference_count"],"遍",flush=True)
            print("三段",r["autotile_layers"],"整图",r["image_cycles"],"周期 · 核内 %.3f ms · 本次请求 %.2f ms"%
                  (r["image_cycles"]/(load["clock"]*1000),elapsed))
            print("最终",r["final_scores"],flush=True)
            results.append(r)
        a,b=results
        if any(a[k]!=b[k] for k in ("scores","final_scores","inference_count","prediction")):
            raise ValueError("同图输出有差异")
        print("十类分数与遍数一致。整图少",a["image_cycles"]-b["image_cycles"],"周期。")
    finally:
        board.close()
    print("含板卡准备的现场用时 %.2f 秒"%(perf_counter()-t))


def alternate(destination):
    pixels=[]
    for i in (1,0,*range(2,24)):
        with (s.STATIC/f"samples/{i:02}.png").open("rb") as stream:
            pixels.append((i,s.image_features(stream,8).tobytes()))
    destination.mkdir(parents=True,exist_ok=True)
    board=open_board()
    loads,rows,reference=[],[],{}
    try:
        for seq,name in enumerate(("fixed","final","final","fixed")):
            load=load_program(board,name,initial=seq==0)
            loads.append(dict(seq=seq,**load))
            for policy,adaptive in (("quick",True),("balanced","balanced")):
                for index,raw in pixels:
                    start=perf_counter()
                    r=board.run(image=raw,model="image",adaptive=adaptive)
                    ms=1000*(perf_counter()-start)
                    values=(r["scores"],r["final_scores"],r["prediction"],r["inference_count"])
                    if reference.setdefault((policy,index),values)!=values:
                        raise ValueError(f"Difference at {policy} {index}")
                    rows.append(dict(seq=seq,program=name,policy=policy,index=index,ms=round(ms,4),
                                     passes=r["inference_count"],cycles=r["image_cycles"],
                                     layers=r["autotile_layers"],scores=r["scores"],result=r["final_scores"]))
            print(seq,name,load["bytes"],len(rows),flush=True)
    finally:
        board.close()
    for filename,items in (("alternating-loads",loads),("alternating-images",rows)):
        with (destination/(filename+".csv")).open("w",newline="",encoding="utf-8") as f:
            writer=csv.DictWriter(f,fieldnames=items[0])
            writer.writeheader()
            writer.writerows(items)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--single12",action="store_true")
    parser.add_argument("sample",type=int,nargs="?",default=0,choices=range(24))
    parser.add_argument("--alternate",type=Path,help="write fixed and final firmware results in both orders")
    args=parser.parse_args()
    if args.alternate:
        alternate(args.alternate)
    elif args.single12:
        single12()
    else:
        compare(args.sample)
