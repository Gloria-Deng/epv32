"""finals_road.py -- 道路场景串行与流水线推理的板载基准对比。"""
# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
from finals_check import *
import pipelined_road_runner as pipe
import time, argparse, psutil
def benchmark(dest):
    dest.mkdir(parents=True, exist_ok=True)
    frames=pipe.default_night_frames()
    start=time.perf_counter()
    b,_,_=pipe.build_backend(True,s.QUADRANT_OVERLAY)
    print("connect_ms",1000*(time.perf_counter()-start),flush=True)
    rows=[]
    try:
        for i in range(4):
            pair={}
            for mode in (['serial','pipelined'] if i%2==0 else ['pipelined','serial']):
                psutil.cpu_percent()
                d=getattr(pipe,'run_'+mode)(frames,b,True)
                cpu=psutil.cpu_percent()
                pair[mode]=d['records']
                df=pd.DataFrame(d['records'])
                df.to_csv(dest/f'road{i}_{mode}.csv',index=False)
                wall=df.completed_ms.iloc[-1]-df.started_ms.iloc[0]
                rows.append(dict(pair=i,mode=mode,cpu=cpu,wall=wall,including_thread_ms=d["wall_ms"],
                    fps=len(df)*1e3/wall,first=df.e2e_frame_ms.iloc[0],slowest=df.e2e_frame_ms.idxmax(),
                    p50=df.e2e_frame_ms.median(),p95=df.e2e_frame_ms.quantile(.95),wait=df.wait_ms.median()))
            equal=pipe.compare_parity(pair["serial"],pair["pipelined"])
            print(i,equal,flush=True)
            if not equal["bit_exact"]:
                raise RuntimeError(str(equal["mismatches"]))
        pd.DataFrame(rows).to_csv(dest/'pipeline.csv',index=False)
    finally:b.close()
if __name__=='__main__':
    parser=argparse.ArgumentParser(description="Alternate serial and pipelined execution on the same board")
    parser.add_argument("--out",type=Path,default=out/"experience"/"pipeline")
    benchmark(parser.parse_args().out)
