"""Check the same image, road and audio interactions users have in the web UI."""
# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
from io import BytesIO
from pathlib import Path
import numpy as np
import pandas as pd
from finals_check import bench, configs, out, s
from finals_audio import reply, evaluate


def check(table, output):
    data = pd.read_csv(table)
    base = bench / "night_road_next10/day18_same_segment_night_closure"
    frames = pd.read_csv(base / "same_segment_frames.csv").set_index("image_id")
    rows = []
    for group, subset in data.groupby("对照组", sort=False):
        road = group == "夜间道路"
        size = 12 if road else int(group.split("×")[0])
        config = s.load_release_config(configs[size])
        client = s.create_app(s.OfflineReplayBoard(config), release=config).test_client()
        state = reply(client.post("/api/connect"))
        if state["hardware_live"] or state["can_reconnect"]:
            raise RuntimeError("offline status incorrect")
        for _, row in subset.iterrows():
            key = row["样本"]
            status = box = ""
            if road:
                frame = frames.loc[key]
                path = next((base / "04_数据与参考/data").rglob(frame.sequence + "/" + frame.filename))
                def send(coords=None):
                    with path.open("rb") as file:
                        return reply(client.post("/api/infer/road", data={"image":file, "box":coords or []}))
                result = send()
                status = result["road"]["status"]
                coords = result["road"]["selected_box_pixels"]
                box = str(coords)
                again = send(coords) if coords else None
                method = "坐标重放" if coords else "无框"
                db = int(bool(coords)!=bool(frame.located) or (bool(coords) and not np.allclose(
                    coords, np.fromstring(frame.chosen_box_xywh,sep=" "),atol=.006)))
                ds = int(status!=frame.road_status)
            else:
                index = int(key.split()[-1])
                result = reply(client.post(f"/api/infer/{index}",json={}))
                path = s.STATIC / f"samples/{index:02}.png"
                with path.open("rb") as file:
                    again = reply(client.post("/api/infer/image",data={"image":file, "compare":"false"}))
                method, db, ds = "同图上传", 0, 0
            if result["hardware_live"] or result["input_size"]!=size:
                raise RuntimeError(f"{key} wrong size or backend")
            expected = np.fromstring(row["记录十分数"],sep=" ",dtype=int)
            duplicate = int(again is not None and (
                again["scores"] != result["scores"] or again["input_preview"] != result["input_preview"]
                or again["prediction"] != result["prediction"] or again["hardware_live"]))
            rows.append([group,key,row["标注"],result["scores"],status,box,method,duplicate,
                         sum(np.asarray(result["scores"])!=expected),int(result["prediction"]!=expected.argmax()),ds,db])
    df = pd.DataFrame(rows,columns="组 样本 标注 分数 状态 坐标 复核 复核差异 分数差异 首位差异 状态差异 坐标差异".split())
    output.mkdir(exist_ok=True, parents=True)
    df.to_csv(output/"requests.csv",encoding="utf-8-sig",index=False)
    print(df.groupby("组").agg({"样本":"size",**{k:"sum" for k in df.columns[-5:]}}))
    print(df["复核"].value_counts())
    if df.iloc[:,-5:].to_numpy().any():
        raise RuntimeError("reference or replay differs")
    for index in range(len(s.list_road_samples())):
        reply(client.post("/api/infer/road",json={"sample_index":index}))
    print("history and road shortcuts",client.get("/api/xray").status_code,len(s.list_road_samples()))
    evaluate(False, output/"speech-local.csv")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table",nargs="?",type=Path,default=out/"网页参考.csv")
    parser.add_argument("--out",type=Path,default=out/"experience")
    args=parser.parse_args()
    check(args.table,args.out)
