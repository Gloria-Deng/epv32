"""Compare only the strong yes trigger on validation speakers, then replay held-out speakers."""
# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from finals_check import out, bench, s
from kws_data import CLASSES, collect_split, features_from_wav
import kws_stream_eval as stream
from kws_model import forward_int8

bundle=bench/"kws/continuous_noise_20261204"
profile=json.loads((bundle/"trigger_profile.json").read_text(encoding="utf-8"))


def single(path, output, live):
    samples=collect_split(path,"test",path)
    model=s.OfflineReplayBoard._kws_weights()
    board=None
    if live:
        board=s.Board(os.getenv("EPV32_DEMO_HOST","192.168.2.99"),os.environ["EPV32_DEMO_USER"],
                      os.environ["EPV32_DEMO_PASSWORD"],clock=30,folder="epv32-finals-speech",
                      overlay_dir=s.QUADRANT_OVERLAY,prefer_resident=True)
        board.resident_binary=s.FINAL_RESIDENT
    try:
        if board:
            print("speech MHz", board.run()["clock_mhz"],flush=True)
        rows=[]
        for pos in range(0,len(samples),128):
            clips=samples[pos:pos+128]
            features=np.stack([features_from_wav(p) for p,_ in clips])
            expected=forward_int8(features,model)[0]
            replies=board.run_keywords([x.tobytes() for x in features]) if live else None
            for i,(p,y) in enumerate(clips):
                result=replies[i][0] if live else {}
                scores=expected[i].astype(int).tolist()
                prediction=int(expected[i].argmax())
                if live and (result["scores"]!=scores or result["prediction"]!=prediction):
                    raise RuntimeError(f"unexpected result for {p.name}")
                rows.append(dict(recording=p.relative_to(path).as_posix(),label=CLASSES[y],predicted=CLASSES[prediction],
                                 ok=y==prediction,live=live,cycles=result.get("cycles"),
                                 **dict(zip(CLASSES,scores))))
        table=pd.DataFrame(rows)
        table.to_csv(output/("test-4890-board.csv" if live else "test-4890-host.csv"),index=False)
        print("single",len(table),table.ok.sum(),flush=True)
    finally:
        if board:
            board.close()


def evaluate(threshold, manifest, ends, scores):
    setting=deepcopy(profile)
    setting["trigger"]["strong_margin"]=threshold
    result=stream.evaluate_profile(manifest,ends,scores,profile["hop_ms"],setting)
    groups=result["target_groups"]
    by_noise={name:sum(v["hits"] for k,v in groups.items() if k.startswith(name+"/")) for name in ("clean","mixed")}
    return dict(split=manifest["split"],strong=threshold,windows=len(ends),targets=result["target_clips"],
                hits=result["target_hits"],misses=result["target_clips"]-result["target_hits"],**by_noise,
                false=result["negative_triggers"],extra=result["mixed_unmatched_triggers"],
                negative_seconds=result["negative_seconds"],p50_ms=result["median_detection_from_clip_start_ms"],
                p95_ms=result["p95_detection_from_clip_start_ms"])


def replay(data,noise,workspace,output):
    groups={name:{Path(line).name.split("_nohash_")[0] for line in
                  (data/(name+"_list.txt")).read_text().splitlines()} for name in ("validation","testing")}
    print("speaker counts",len(groups["validation"]),len(groups["testing"]),
          "overlap",len(groups["validation"]&groups["testing"]),flush=True)
    settings=profile["trigger"]
    original=settings["strong_margin"]
    rows=[]
    for mode in ("validation","test"):
        dest=workspace/mode
        validation=mode=="validation"
        sounds=[data/"_background_noise_/running_tap.wav"] if validation else [
            noise/f for f in ("1-100210-A-36.wav","2-106072-A-36.wav","2-106073-A-36.wav")]
        stream.prepare_events(data,dest,validation,sounds)
        manifest=json.loads((dest/"continuous_manifest.json").read_text())
        ends,scores=stream.replay_scores(bundle,dest/"continuous.wav",manifest,profile["hop_ms"],
                                        profile["input_ms"],noise_reduction=profile["noise_reduction"])
        if validation:
            base=evaluate(original,manifest,ends,scores)
            rows.append(base)


            candidates=[evaluate(v,manifest,ends,scores) for v in range(original-8,original+9,4) if v!=original]
            rows.extend(candidates)
            def rank(r):
                return (r["false"]<=base["false"] and r["extra"]<=base["extra"],r["hits"],
                        -r["false"],-abs(r["strong"]-original))
            selected=max(candidates,key=rank)
            print("validation",base,"challenger",selected,flush=True)
            pd.DataFrame(rows).to_csv(output/"validation.csv",index=False)
        else:
            old=stream.captured_windows((bench/"speech_noise_20261204/board.txt").read_text(encoding="utf-8-sig"))
            count=sum(a!=[int(x) for x in b[6].split()] or end!=int(b[1])
                      for end,a,b in zip(ends,scores,old,strict=True))
            print("different from recorded board windows",count)
            if count:
                raise RuntimeError("Continuous input differs from the reference capture")
            rows.extend(evaluate(x,manifest,ends,scores) for x in (original,selected["strong"]))
    df=pd.DataFrame(rows)
    df.to_csv(output/"events.csv",index=False)
    print(df.to_string(index=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stream-root",type=Path,help="Unpacked Speech Commands v0.02")
    parser.add_argument("--noise",type=Path,help="Directory with the three ESC-50 vacuum recordings")
    parser.add_argument("--work",type=Path,help="Temporary WAV destination")
    parser.add_argument("--test",type=Path,help="Official 4890-recording test folder")
    parser.add_argument("--live",action="store_true",help="Run the single-word model on the board")
    parser.add_argument("--output",type=Path,default=out/"experience/speech")
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    if args.test:
        single(args.test,args.output,args.live)
    if args.stream_root:
        replay(args.stream_root,args.noise,args.work,args.output)
