"""Compare the current upload preprocessing with direct JPEG crop geometry on real files."""
# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
from argparse import ArgumentParser
from io import BytesIO
from pathlib import Path
from time import perf_counter
import os
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from finals_check import s, out, bench, image_batches

history=bench/"night_road_next10/day15_release/ordinary_file_timing_20261210"


def prepare(data, direct, size):
    start=perf_counter()
    with Image.open(BytesIO(data),formats=["JPEG","PNG","WEBP"]) as src:
        src.load()
        decoded=perf_counter()
        if not direct or src.format!="JPEG" or "exif" in src.info:
            ImageOps.exif_transpose(src,in_place=True)
        rgb=src if src.mode=="RGB" else src.convert("RGB")
        oriented=perf_counter()
        if direct:
            w,h=rgb.size
            side=min(w,h)
            x,y=.5*(w-side),.5*(h-side)
            box=(x,y,x+side,y+side)
            crop=perf_counter()
            square=rgb.resize((32,32),Image.Resampling.LANCZOS,box=box)
        else:

            crop=oriented
            square=ImageOps.fit(rgb,(32,32),method=Image.Resampling.LANCZOS)
        resized=perf_counter()
        pixels=s.area_pixels(np.asarray(square).transpose(2,0,1)[None],size)[0].transpose(1,2,0)
        quant=s.quantized_pixels(pixels)
        done=perf_counter()
    return quant,dict(decode_ms=1000*(decoded-start),exif_color_ms=1000*(oriented-decoded),
                      geometry_ms=1000*(crop-oriented) if direct else None,
                      resize_ms=1000*(resized-crop),quant_ms=1000*(done-resized))


def examples(files):
    samples={}
    for path in files:
        with Image.open(path) as image:
            key="landscape" if image.width>image.height else "portrait"
            if image.width!=image.height:
                samples.setdefault(key,path.read_bytes())
            if image.mode=="L":
                samples.setdefault("grey",path.read_bytes())
        if len(samples)==3:
            break

    with Image.open(BytesIO(samples["landscape"])) as src:
        exif=src.getexif()
        exif[274]=6
        buffer=BytesIO()
        src.save(buffer,format="JPEG",exif=exif)
        samples["orientation6"]=buffer.getvalue()
    samples["PNG"]=(s.STATIC/"samples/00.png").read_bytes()
    for key,raw in samples.items():
        for edge in (8,10,12):
            baseline=s.image_features(BytesIO(raw),edge)
            for direct in (False,True):
                if not np.array_equal(prepare(raw,direct,edge)[0],baseline):
                    raise ValueError(f"{key} {edge}px mismatch")
    print("representative inputs",list(samples),"all three sizes match",flush=True)


def benchmark(folder,dest,repeat):
    dest.mkdir(parents=True,exist_ok=True)
    frame=pd.read_csv(history/"主机准备分段复测.csv").drop_duplicates("原文件名")
    paths=[folder/name for name in frame["原文件名"]]
    examples(paths)
    ref=pd.read_csv(history/"覆盖来源逐请求.csv")
    ref=ref[ref["来源"].str.startswith("Open Images")].set_index("文件名")
    board=s.Board(os.environ.get("EPV32_DEMO_HOST","192.168.2.99"),os.environ["EPV32_DEMO_USER"],
                  os.environ["EPV32_DEMO_PASSWORD"],clock=30,folder="epv32-finals-jpeg",
                  overlay_dir=s.QUADRANT_OVERLAY,combine_requests=True)
    board.resident_binary=s.FINAL_RESIDENT
    rows=[]
    pixels={}
    try:
        start=perf_counter()
        state=board.run()
        ready=perf_counter()
        selection=board.select_model("image10")
        pd.DataFrame([dict(connect_ms=1000*(ready-start),select_ms=1000*(perf_counter()-ready),
                           firmware_bytes=selection["firmware_bytes"],clock=state["clock_mhz"])]).to_csv(dest/"setup.csv",index=False)
        groups=list(frame.groupby("来源",sort=False))
        for step in range(repeat):
            for source, group in (groups if step%2==0 else groups[::-1]):
                for direct in ((False,True) if step%2==0 else (True,False)):
                    for index,name in enumerate(group["原文件名"]):
                        path=folder/name
                        t=perf_counter()
                        data=path.read_bytes()
                        read=perf_counter()
                        features,parts=prepare(data,direct,12)
                        packet=features.tobytes()
                        sent=perf_counter()
                        result=board.run(image=packet,model="image10",adaptive=False)
                        done=perf_counter()
                        if pixels.setdefault(name,packet)!=packet:
                            raise RuntimeError(f"{name}: inconsistent input")
                        scores=result["scores"]
                        old=ref.loc[name]
                        if (scores!=old.iloc[-10:].astype(int).tolist() or result["prediction"]!=int(np.argmax(scores))
                                or old.index[-10:][result["prediction"]]!=old["预测"]
                                or result["image_cycles"]!=int(old["芯片周期"])):
                            raise RuntimeError(f"{name}: inconsistent result or time")
                        rows.append(dict(sequence=len(rows),pair=step,method="direct" if direct else "fit",
                                         source=source,file=name,first_in_group=index==0,
                                         read_ms=1000*(read-t),**parts,prep_ms=1000*(sent-t),request_ms=1000*(done-sent),
                                         total_ms=1000*(done-t),axi_upload_ms=result["axi_upload_ms"],
                                         axi_read_ms=result["axi_read_ms"],arm_wait_ms=result["arm_wait_ms"],
                                         core_cycles=result["image_cycles"],prediction=result["prediction"],scores=scores))
                    print(len(rows),source,"direct" if direct else "fit",flush=True)
                    pd.DataFrame(rows).to_csv(dest/"measurements.csv",index=False,float_format="%.5f")
    finally:
        board.close()
    df=pd.DataFrame(rows)

    for path in paths:
        raw=path.read_bytes()
        if pixels[path.name]!=s.image_features(BytesIO(raw),12).tobytes():
            raise ValueError(f"{path.name}: instrumentation changed pixels")
        for edge in (8,10):
            if not np.array_equal(prepare(raw,True,edge)[0],s.image_features(BytesIO(raw),edge)):
                raise ValueError(f"{path.name}: other size mismatch")
    stats=[]
    for (step,source),g in df.groupby(["pair","source"]):
        a,b=[g[g.method==name].set_index("file") for name in ("fit","direct")]
        delta=b[["prep_ms","request_ms","total_ms"]]-a[["prep_ms","request_ms","total_ms"]]
        delta.to_csv(dest/f"diff-{step}-{source.split()[-1]}.csv",float_format="%.5f")
        entry=dict(pair=step,source=source,first=g.method.iat[0],count=len(a),slower=int((delta.total_ms>0).sum()),
                   paired_prep=delta.prep_ms.median(),paired_total=delta.total_ms.median())
        for label, table in (("fit",a),("direct",b)):
            for key in ("prep_ms","total_ms"):
                entry[f"{label}_{key}_p50"]=table[key].median()
                entry[f"{label}_{key}_p95"]=table[key].quantile(.95)
        stats.append(entry)
    summary=pd.DataFrame(stats)
    summary.to_csv(dest/"summary.csv",index=False,float_format="%.5f")
    print(summary.to_string(index=False))


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("jpeg",type=Path)
    parser.add_argument("--out",type=Path,default=out/"experience/jpeg")
    parser.add_argument("--pairs",type=int,default=2)
    args=parser.parse_args()
    benchmark(args.jpeg,args.out,args.pairs)
