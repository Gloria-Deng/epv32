"""Count static custom instruction sites per linked function."""
# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
from collections import Counter
import re,sys,subprocess
from pathlib import Path
from autotile.verify_tflm_compat import run_on_golden_iss
from autotile.search import rank_image8_tiles
import csv
root=Path(__file__).resolve().parents[2]
work=Path(sys.argv[1])
out=root/'03_实验与结果/results/finals'
with (out/'registers.csv').open('w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(['build','function','operation','vector_source','sites'])
    for tile in ['row','4x2','fixed']:
        code=subprocess.check_output([sys.argv[2],'-d',work/tile/'shared/resident.elf'],text=True)
        counts=Counter()
        for line in code.splitlines():
            symbol=re.match(r'^\w+ <(.+)>:',line)
            if symbol:fn=symbol[1]+'@'+line.split()[0]
            m=re.match(r'^\w+:\s+([0-9a-f]{8})\s',line)
            if not m:continue
            op=int(m[1],16)
            if op&127==0x2b and op>>25 in (4,13,14):
                counts[fn,{4:'VREQ4',13:'VMAC4S',14:'VREQ4.RELU'}[op>>25],(op>>20)&31]+=1
        for group,count in counts.items():writer.writerow([tile,*group,count])
print('VREQ4.RELU',run_on_golden_iss([-8,0,12,512],[1<<30]*4,0x30001,True))
for buffered in [True,False]:
    print(buffered,rank_image8_tiles(buffer=buffered))
