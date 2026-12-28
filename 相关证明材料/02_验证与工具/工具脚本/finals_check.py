"""finals_check.py -- finals 系列脚本共用的路径、模型与板卡加载辅助。"""
# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import sys
from pathlib import Path
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'demo/pynq_z2'))
import server as s
from eval_cifar_flip import classify,image_batches
bench=ROOT/'03_实验与结果/results/bench'
out=ROOT/'03_实验与结果/results/finals'
out.mkdir(exist_ok=True)
configs={8:None,10:ROOT/'03_实验与结果/results/pynq_z2/image10_wbuf36_resident_30mhz',12:s.QUADRANT_OVERLAY}
def full(path):
 for size,file,n in [(8,'completion_20261204/image8_fast.csv',10000),(10,'image_conv1_4x4_20261206/board_batch_4x4.csv',21469),(12,'night_road_next10/day15_release/timing/results/full_new_resident.csv',23645)]:
    d=pd.read_csv(bench/file,nrows=n)
    model=s.load_release_config(configs[size])['reference_model']
    _,ref=s.OfflineReplayBoard._cifar_params(str(model))
    rows=[]
    for x,y in image_batches(path,n,size):
        a,g,sel,flip,b=classify(x,np.arange(len(x)),lambda p,*args:ref(p),10 if size==10 else -1)
        rows.append(np.column_stack([y,a,b,g<=10]))
    v=np.vstack(rows)
    print(size,model.name,len(v),'index/label errors',sum(d['index']!=np.arange(n)),sum(d.label!=v[:,0]))
    for prefix,z in [('score_' if size==12 else 'original_',v[:,1:11])]+([('final_',v[:,11:21])] if size==10 else []):
        expected=d.filter(regex='^'+prefix+'(?!prediction)').values
        diff=z!=expected
        print(prefix,'score errors',diff.sum(),'top1 errors',sum(z.argmax(1)!=expected.argmax(1)),'correct',sum(z.argmax(1)==v[:,0]),'first',np.argwhere(diff)[:1])
    if size==10: print('mirrored',sum(v[:,-1]),'decision errors',sum(d.flipped!=v[:,-1]))
if __name__=='__main__': full(Path(sys.argv[1]))
