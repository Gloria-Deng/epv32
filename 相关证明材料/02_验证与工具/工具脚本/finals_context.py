"""Measure crop context with the original locator, 12x12 model and car decision."""
# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
import csv
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd
from PIL import Image
from finals_check import s, out, bench
from road_decision import decide_road
from road_preparation import RoadPreparation, area_pixels, quantized_pixels
from vehicle_matching import assign_unique, iou_xyxy

sys.path.insert(0,str(bench/"night_road_next10/day19_night_lowlight_study"))
from evaluate_lowlight import cases
from subject_detail import detail
from aerial_crop import aerial_region_geometry


def dev(data_root):
    cur = data_root.parent / "data" / "当前复现输入"
    for study,cache in [("道路选框对照","bdd_road_selection"),
                        ("道路选框补充评估","bdd_road_selection_followup")]:
        yield from cases(data_root/study, cur/cache/"frames")
    yield from cases(data_root/"夜间轨迹复核/新夜间复核",
                     cur/"BDD夜间道路评分/全宽")


def classify(image, chosen, margin, ordinary, ref, bounds=(0.,0.,1.,1.)):
    t=perf_counter()
    rgb=detail(image, chosen, margin=margin,minimum=.04,confidence=.20,ordinary=ordinary,bounds=bounds)
    inp=quantized_pixels(area_pixels(rgb.transpose(2,0,1)[None],12)).transpose(0,2,3,1)
    duration=1000*(perf_counter()-t)
    return int(ref(inp)[0].argmax()), duration, inp[0]


def measure(group, sample, margins, dst):
    _,ref = s.OfflineReplayBoard._cifar_params(str(s.load_release_config(s.QUADRANT_OVERLAY)["reference_model"]))
    prep = RoadPreparation("aerial",use_image_cache=False)
    frames, targets = [], []
    for k,(seq,key,path,kind,truth,tracks) in enumerate(sample):
        with path.open("rb") as stream:
            px,_ = prep.prepare(stream,12)
        sel=prep.last_selection
        xy=sel["chosen_pixels"] if sel["found"] else None
        hit=assign_unique([dict(output_id="0",box=xy)],truth,box_format="xywh") if xy else []
        who=hit[0]["annotation_id"] if hit else ""
        category=next((obj["official_category"] for obj in truth if obj["annotation_id"]==who),"")
        options=[box for box,confidence in zip(sel["candidate_pixels"],sel["candidate_confidence"])
                 if confidence>=.2 and min(box[2:])>0]
        with Image.open(path) as src:
            image=src.convert("RGB")
        ordinary=prep.image_cache.ordinary_pixels(image)
        order=margins if k%2==0 else margins[::-1]
        for margin in order:
            pred,ms,inp=classify(image,sel["chosen"],margin,ordinary,ref)
            if margin==1.24 and not np.array_equal(inp,px):
                raise ValueError(f"{key} original 12x12 input differs")
            road=decide_road(sel,pred)
            frames.append(dict(margin=margin,sequence=seq,key=key,kind=kind,assigned=who,category=category,
                               prediction=pred,selected=bool(xy),status=road["status"],report=road["report_vehicle"],
                               crop_quant_ms=ms))
            for tid,obj in tracks:
                gt=[float(obj[n]) for n in ("x1","y1","x2","y2")]
                gt[2]-=gt[0]
                gt[3]-=gt[1]
                _,mark,bounds=aerial_region_geometry(image.size,gt,"replay")
                truth_pred,_,_=classify(image,mark,margin,ordinary,ref,bounds)
                best=max((iou_xyxy(b,obj,box_format="xywh") for b in options),default=0.)
                chosen_iou=iou_xyxy(xy,obj,box_format="xywh") if xy else 0.
                match=chosen_iou>=.5 and who==str(tid)
                targets.append(dict(margin=margin,sequence=seq,key=key,track=tid,best_iou=best,
                                    chosen_iou=chosen_iou,qualified=best>=.5,matched=match,
                                    vehicle=match and road["report_vehicle"],exact=match and pred==9,
                                    truth_pred=truth_pred,truth_exact=truth_pred==9,truth_vehicle=truth_pred in (1,9)))
    f=pd.DataFrame(frames)
    t=pd.DataFrame(targets)
    before=f[(f.margin==1.24)&(f.kind!="确认无车")&(f.status=="car")]
    previous=set(before.key)
    vehicle_before=set(t[(t.margin==1.24)&t.vehicle].key)
    exact_before=set(t[(t.margin==1.24)&t.exact].key)
    rows=[]
    for margin in margins:
        x=f[f.margin==margin]
        y=t[t.margin==margin]
        negative=x[x.kind=="确认无车"]
        pos=x[x.kind!="确认无车"]
        held=pos[(pos.status=="car")&pos.key.isin(previous)]
        current_vehicle=set(y[y.vehicle].key)
        current_exact=set(y[y.exact].key)
        track=y.groupby(["sequence","track"])[["vehicle","exact","truth_exact"]].any()
        rows.append(dict(margin=margin,segments=x.sequence.nunique(),frames=len(x),car_kept=len(held),
                         car_before=len(previous),verified_car=((pos.category=="car")&(pos.status=="car")).sum(),
                         neg=len(negative),false_positive=negative.report.sum(),targets=len(y),qualified=y.qualified.sum(),
                         matched=y.matched.sum(),vehicle=y.vehicle.sum(),exact=y.exact.sum(),
                         vehicle_gain=len(current_vehicle-vehicle_before),vehicle_loss=len(vehicle_before-current_vehicle),
                         exact_gain=len(current_exact-exact_before),exact_loss=len(exact_before-current_exact),
                         truth_vehicle=y.truth_vehicle.sum(),truth_exact=y.truth_exact.sum(),tracks=len(track),
                         track_vehicle=track.vehicle.sum(),track_exact=track.exact.sum(),
                         track_truth=track.truth_exact.sum(),crop_p50=x.crop_quant_ms.median(),
                         crop_p95=x.crop_quant_ms.quantile(.95)))
    dst.mkdir(exist_ok=True,parents=True)
    summary=pd.DataFrame(rows)
    for name,table in (("summary",summary),("frames",f),("targets",t)):
        table.to_csv(dst/f"{group}_{name}.csv",index=False,encoding="utf-8-sig",float_format="%.6f")
    print(summary.to_string(index=False),flush=True)
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_root",type=Path,help="experiments 开发复现记录目录")
    parser.add_argument("--other",type=Path)
    parser.add_argument("--out",type=Path,default=out/"experience/context")
    args=parser.parse_args()
    data=list(dev(args.data_root))
    if args.other:
        source=list(cases(args.other,args.other/"frames"))
        if {a[0].split("-")[0] for a in source}&{a[0].split("-")[0] for a in data}:
            raise ValueError("Repeated source sequence")
        choice=float((args.out/"selection.txt").read_text(encoding="ascii"))
        measure("other",source,[1.24,choice],args.out)
    else:


        results=measure("dev",data,[1.24,1.,1.12,1.36,1.48],args.out)
        candidate=results[results.margin!=1.24].copy()
        candidate["eligible"]=(candidate.car_kept==candidate.car_before)&(candidate.false_positive<=results.false_positive.iat[0])
        candidate["distance"]=(candidate.margin-1.24).abs()
        order=candidate.sort_values(["eligible","car_kept","exact","vehicle","truth_exact","truth_vehicle","distance"],
                                    ascending=[False,False,False,False,False,False,True])
        choice=order.margin.iat[0]
        (args.out/"selection.txt").write_text(f"{choice:.2f}\n",encoding="ascii")
        print("compare on separate clips",choice,"retains cars and false positives",bool(order.eligible.iat[0]))


if __name__=="__main__":
    main()
