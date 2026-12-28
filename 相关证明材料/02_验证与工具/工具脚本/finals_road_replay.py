"""Replay the exact production road rectangle and, separately, the annotated truck."""
# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse, csv
from io import BytesIO
from pathlib import Path
import numpy as np
import pandas as pd
from finals_check import s,out,bench
from finals_show import open_board
from finals_audio import reply
from vehicle_matching import iou_xyxy,assign_unique

BASE=bench/"night_road_next10/day18_same_segment_night_closure"
CLASSES="airplane automobile bird cat deer dog frog horse ship truck".split()


def frames():
    annotations={}
    for folder in sorted((BASE/"04_数据与参考/data").glob("batch*")):
        with next(folder.glob("独立*车辆标注.csv")).open(encoding="utf-8-sig") as source:
            for item in csv.DictReader(source):
                annotations.setdefault(item["image_id"],[]).append(item)
    with (BASE/"same_segment_frames.csv").open(encoding="utf-8-sig") as f:
        for item in csv.DictReader(f):
            sequence=item["sequence"]
            path=BASE/"data"/item["batch"]/"frames"/sequence/item["filename"]
            yield item,path,annotations.get(item["image_id"],[])


def xywh(obj):
    x,y,r,b=[float(obj[k]) for k in ("x1","y1","x2","y2")]
    return [x,y,r-x,b-y]


def run(dest):
    board=open_board()
    config=s.load_release_config(s.QUADRANT_OVERLAY)
    client=s.create_app(board,release=config,auto_offline_fallback=False).test_client()
    local=s.create_app(s.OfflineReplayBoard(config),release=config).test_client()
    dest.mkdir(exist_ok=True,parents=True)
    records=[]
    try:
        reply(client.post("/api/connect"))
        for item,path,truth in frames():
            data=path.read_bytes()
            target=next((obj for obj in truth if obj["truck_evaluable"]=="1"),None)
            def send(mode,box=None):
                def infer(c):
                    return reply(c.post("/api/infer/road",data={"image":(BytesIO(data),path.name),"box":box or []}))
                result=infer(client)
                ref=infer(local)
                xy=result["road"]["selected_box_pixels"]
                if not result["hardware_live"] or any(result[k]!=ref[k] for k in ("input_preview","scores","prediction","road")):
                    raise ValueError(item["image_id"]+" reference differs")
                assignment=assign_unique([dict(output_id="0",box=xy)],truth,box_format="xywh") if xy else []
                owner=assignment[0]["annotation_id"] if assignment else ""
                category=next((obj["official_category"] for obj in truth if obj["annotation_id"]==owner),"")
                nearby=max(truth,key=lambda a:iou_xyxy(xy,a,box_format="xywh")) if truth and xy else None
                largest=iou_xyxy(xy,nearby,box_format="xywh") if nearby else 0
                match=iou_xyxy(xy,target,box_format="xywh") if target and xy else 0
                records.append(dict(key=item["image_id"],mode=mode,track=target["annotation_id"] if target else "",
                                    truck_iou=match,owner=owner,category=category,
                                    nearest=nearby["annotation_id"] if nearby else "",
                                    nearest_type=nearby["official_category"] if nearby else "",nearest_iou=largest,
                                    box=xy,prediction=CLASSES[result["prediction"]],state=result["road"]["status"],
                                    request=result["core_request_id"],written=result["switch"]["firmware_bytes"],
                                    layers=result["autotile_cycles"],cycles=result["image_cycles"],
                                    scores=result["scores"],input=result["input_preview"]))
                return result
            auto=send("auto")
            if auto["scores"]!=[int(v) for v in item["scores"].split()] or auto["road"]["status"]!=item["road_status"]:
                raise ValueError(path.name+" earlier prediction differs")
            xy=auto["road"]["selected_box_pixels"]
            if xy:
                again=send("replay",xy)
                for key in ("input_preview","scores","prediction","image_cycles","autotile_cycles"):
                    if again[key]!=auto[key]:
                        raise ValueError(f"{item['image_id']} {key} replay differs")
            if target:
                send("annotation",xywh(target))
    finally:
        board.close()
    table=pd.DataFrame(records)
    table.to_csv(dest/"road-replay.csv",index=False,encoding="utf-8-sig",float_format="%.7f")
    print(table.groupby("mode").size().to_dict())
    print(table[table["mode"]=="annotation"].prediction.value_counts())
    print(table[(table["mode"]=="auto")&(table.state=="car")][
        ["key","truck_iou","owner","nearest","nearest_type","nearest_iou"]].to_string(index=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=out/"experience")
    run(parser.parse_args().out)
