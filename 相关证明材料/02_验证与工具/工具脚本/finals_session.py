"""Same host, SSH session, bitstream and input. Time program loads separately."""
# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
import logging
from pathlib import Path
from threading import Thread
from time import perf_counter

import pandas as pd
import numpy as np
from werkzeug.serving import make_server

from finals_check import out, s, bench
from finals_show import open_board,load_program
from measure_shared_switch import example_inputs,input_features

SIZES={"image":8,"image10":12,"kws":None}


class MeasurementBoard(s.Board):


    adapt=True
    def image_command(self,image,compare=False,adaptive=None):
        return super().image_command(image,compare,self.adapt)


def sequences():
    images=[("image",s.STATIC/f"samples/{i:02}.png",None) for i in (1,0,*range(2,24))]
    examples=example_inputs(SIZES,s.QUADRANT_OVERLAY)
    mixed=[]
    counts=dict.fromkeys(examples,0)
    for name in ("image","image10","kws","image10","image","kws")*4:
        path,scores=examples[name][counts[name]%len(examples[name])]
        counts[name]+=1
        mixed.append((name,path,scores))
    return {"images":images,"mixed":mixed}


def direct(board,model,path):
    t=perf_counter()
    raw=input_features(path,SIZES[model]).tobytes()
    sent=perf_counter()
    r=board.run_keyword(raw,model=model) if model=="kws" else board.run(image=raw,adaptive=True,model=model)
    done=perf_counter()
    return r,dict(prepare_ms=(sent-t)*1000,return_ms=(done-sent)*1000,
                  total_ms=(done-t)*1000)


TIMING="""
addEventListener('change',e=>{
 if(e.target.id==='upload'||e.target.id==='kws-upload') window.changedAt=performance.now()
},true);
addEventListener('click',e=>{
 if(e.target.id==='run'||e.target.id==='kws-run') {
   window.clickedAt=e.timeStamp; window.frameTiming=null;
   const result=document.getElementById(e.target.id==='run'?'prediction':'kws-pred')
   const observer=new MutationObserver(()=>{
    if(!result.textContent || result.textContent==='—') return
    observer.disconnect()
    const done=performance.now()
    requestAnimationFrame(()=>{
      const at=performance.now()
      window.frameTiming={label:result.textContent,click_to_frame_ms:at-window.clickedAt,
                         render_ms:at-done, change_to_frame_ms:at-window.changedAt}
    })
   })
   observer.observe(result,{childList:true,subtree:true})
 }
},true);
"""


class Browser:
    def __init__(self,driver,board):


        self.active="image"
        apps={name:s.create_app(board,release=s.load_release_config(None if name=="image" else s.QUADRANT_OVERLAY),
                                auto_offline_fallback=False) for name in ("image","image10")}
        def dispatch(env,start):
            return apps[self.active](env,start)
        logging.getLogger("werkzeug").setLevel(logging.ERROR)
        self.server=make_server("127.0.0.1",0,dispatch,threaded=True)
        Thread(target=self.server.serve_forever,daemon=True).start()
        self.browser=driver.chromium.launch(channel="msedge",headless=True)
        self.page=self.browser.new_page(viewport={"width":1600,"height":900})
        self.page.add_init_script(TIMING)
        self.page.on("pageerror",lambda e:print("browser error",str(e),flush=True))
        self.page.goto(f"http://127.0.0.1:{self.server.server_port}/")
        self.page.wait_for_selector("#connection.connected")
        self.page.wait_for_selector("#samples button")
        self.tab="cifar"

    def one(self,board,model,path):
        speech=model=="kws"
        self.active="image" if speech else model
        tab="kws" if speech else "cifar"
        if self.tab!=tab:
            self.page.locator(f'[data-tab="{tab}"]').click()
            self.tab=tab
        prefix="#kws-" if speech else "#"
        self.page.locator(prefix+"upload").set_input_files(path)
        self.page.evaluate("window.frameTiming=null")
        with self.page.expect_response(lambda r:"/api/infer/" in r.url) as incoming:
            self.page.locator(prefix+"run").click()
        r=incoming.value.json()
        if r.get("error"):
            raise RuntimeError(r["error"])
        timing=self.page.wait_for_function("window.frameTiming",timeout=5000).json_value()
        if speech:
            if r["label"]!=timing["label"]:
                raise ValueError("displayed keyword mismatch")
        elif r["input_size"]!=SIZES[model]:
            raise ValueError("wrong input size")
        return r,dict(prepare_ms=r["preprocess_ms"],return_ms=r["request_ms" if speech else "board_request_ms"],
                      service_ms=r["service_ms"],total_ms=timing["click_to_frame_ms"],**timing)

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.browser.close()


def summaries(data,dest):
    keys=["channel","series","pair","index","model","file"]
    a,b=[data[data.variant==v].set_index(keys) for v in ("row","final")]
    joined=a.join(b,lsuffix="_row",rsuffix="_final",how="outer",validate="one_to_one")
    for col in ("prediction","first_scores","result","passes"):
        if not (joined[col+"_row"]==joined[col+"_final"]).all():
            raise ValueError("difference in "+col)

    joined["saved_ms"]=(joined.total_ms_row.round(6)-joined.total_ms_final.round(6)).round(6)
    joined["saved_core_ms"]=joined.core_ms_row-joined.core_ms_final
    joined=joined.reset_index()
    summary=[]
    for series,items in joined.groupby("series"):
        items.to_csv(dest/(series+"-pairs.csv"),index=False,float_format="%.5f")
        for channel,records in items.groupby("channel"):
            for name,g in [("all",records),*list(records.groupby("pair"))]:
                summary.append(dict(series=series,channel=channel,pair=name,count=len(g),
                                    first=g.order_row.iat[0] if name!="all" else "both",
                                    median_old=g.total_ms_row.median(),median_new=g.total_ms_final.median(),
                                    p95_old=g.total_ms_row.quantile(.95),p95_new=g.total_ms_final.quantile(.95),
                                    max_old=g.total_ms_row.max(),max_new=g.total_ms_final.max(),
                                    median_saved=g.saved_ms.median(),mean_saved=g.saved_ms.mean(),
                                    mean_core_saved=g.saved_core_ms.mean(),slower=(g.saved_ms<0).sum(),
                                    equal=(g.saved_ms==0).sum(),faster=(g.saved_ms>0).sum()))
    table=pd.DataFrame(summary)
    table.to_csv(dest/"summary.csv",index=False,float_format="%.5f")
    print(table.round(3).to_string(index=False))


def measure(dest, pairs, jpeg=None):
    from playwright.sync_api import sync_playwright
    dest.mkdir(parents=True,exist_ok=True)
    items=sequences()
    loads,rows=[],[]
    board=open_board(MeasurementBoard)
    try:
        boot=load_program(board,"row",initial=True)
        loads.append(boot)
        print("cold",boot,flush=True)
        last_connection=board.connection
        with sync_playwright() as driver:
            browser=Browser(driver,board)
            try:
                for pair in range(pairs):
                    order=("row","final") if not pair%2 else ("final","row")
                    for variant in order:
                        load=load_program(board,variant)
                        loads.append(dict(pair=pair,**load))
                        last=0
                        for channel,fn in [("file",direct),("browser",browser.one)]:
                            for series,cases in items.items():
                                for index,(model,path,expected) in enumerate(cases):
                                    r,timing=fn(board,model,path)
                                    scores=r.get("final_scores",r["scores"])
                                    selection=r["switch"]
                                    cycles=r["cycles" if model=="kws" else "image_cycles"]
                                    if (selection["model"]!=model or selection["program"]!="resident"
                                        or selection["firmware_bytes"]!=0 or r["core_request_id"]!=last+1
                                        or board.connection is not last_connection):
                                        raise ValueError(f"{variant} lost resident state at {model}/{last}")
                                    last+=1
                                    if expected is not None and scores!=expected:
                                        raise ValueError(f"{path.name}: unexpected classification")
                                    if series=="images" and index==0 and cycles!=dict(row=27838,final=11081)[variant]:
                                        raise ValueError("incorrect version or input resolution")
                                    rows.append(dict(variant=variant,pair=pair,order=order[0],channel=channel,
                                                     series=series,index=index,model=model,file=path.name,
                                                     request=last,written=selection["firmware_bytes"],arm_select_ms=selection["load_ms"],
                                                     prediction=r["prediction"],passes=r.get("inference_count",1),
                                                     first_scores=r["scores"],result=scores,cycles=cycles,
                                                     core_ms=cycles/(1000*boot["clock"]),**timing))
                                print(pair,variant,channel,series,len(rows),flush=True)
                                pd.DataFrame(rows).to_csv(dest/"requests.csv",index=False,float_format="%.6f")
                        pd.DataFrame(loads).to_csv(dest/"loading.csv",index=False,float_format="%.6f")
                if jpeg:
                    board.adapt=False
                    examples=[]
                    for path in sorted(jpeg.glob("*.jpg")):
                        from PIL import Image
                        with Image.open(path) as img:
                            kind="landscape" if img.width>img.height else "portrait" if img.width<img.height else "square"
                            if kind not in [entry[0] for entry in examples]:
                                examples.append((kind,path))
                        if len(examples)==3:break
                    examples.append(("PNG",s.STATIC/"samples/00.png"))
                    records=[]
                    for kind,path in examples:
                        r,timing=browser.one(board,"image10",path)
                        records.append(dict(kind=kind,file=path.name,cycles=r["image_cycles"],**timing))
                    pd.DataFrame(records).to_csv(dest/"uploads12.csv",index=False,encoding="utf-8-sig")
            finally:
                browser.close()
        summaries(pd.DataFrame(rows),dest)
    finally:
        board.close()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=out/"experience/session")
    parser.add_argument("--pairs",type=int,default=2)
    parser.add_argument("--jpeg",type=Path)
    args=parser.parse_args()
    measure(args.out,args.pairs,args.jpeg)
