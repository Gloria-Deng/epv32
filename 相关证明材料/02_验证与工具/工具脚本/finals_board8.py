"""finals_board8.py -- 在 PYNQ-Z2 上批量跑 8 类快速/均衡档并输出 board8 CSV。"""
# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
from finals_check import *
import argparse
import os,csv,shutil,time

def measure(folder,name,data,balanced,output=out,limit=10000):
    board=s.Board(os.environ.get('EPV32_DEMO_HOST','192.168.2.99'),os.environ['EPV32_DEMO_USER'],os.environ['EPV32_DEMO_PASSWORD'],False,30,'epv32-final-'+name,folder,prefer_resident=True)
    try:
        state=board.run()
        print(name,state.get('clock_mhz'),state.get('resident_firmware'),state.get('image_sizes'),flush=True)
        suffix = '_balanced' if balanced else ''
        with (output/f'board8_{name}{suffix}.csv').open('w',newline='') as f:
            w=csv.writer(f)
            w.writerow(['index','label','passes','cycles','first','mirror','prediction',*[f's{i}' for i in range(10)],*[f'f{i}' for i in range(10)]])
            i=0
            for x,y in image_batches(data,limit,8):
                replies=board.run_images([im.tobytes() for im in x],adaptive='balanced' if balanced else True,model='image')
                for (r,_),label in zip(replies,y,strict=True):
                    if i==0: print(r,flush=True)
                    w.writerow([i,label,r['inference_count'],r['image_cycles'],r['autotile_cycles'],r['mirror_cycles'],r['prediction'],*r['scores'],*r['final_scores']])
                    i+=1
                f.flush()
                if i % 2048 == 0: print(name,i,flush=True)
        print(name,i,flush=True)
    finally: board.close()
if __name__=='__main__':
    parser=argparse.ArgumentParser(description="Measure 8x8 resident firmware on PYNQ-Z2")
    parser.add_argument('work', type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument('names', nargs='*', default=['row','fixed'])
    parser.add_argument('--balanced', action='store_true')
    parser.add_argument('--limit', type=int, default=10000)
    parser.add_argument('--out', type=Path, default=out)
    args=parser.parse_args()
    work=args.work
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.names:
        folder=work/name/'overlay'
        folder.mkdir(exist_ok=True)
        for file in (*s.OVERLAY_FILES,'image.bin','image10.bin','kws.bin','cifar_input10.txt'):
            shutil.copy2(s.QUADRANT_OVERLAY/file,folder/file)
        shutil.copy2(work/name/'shared/resident.bin',folder/'resident.bin')
        measure(folder,name,args.data,args.balanced,args.out,args.limit)
