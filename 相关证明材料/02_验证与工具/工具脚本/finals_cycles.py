"""finals_cycles.py -- 汇总并核对 PYNQ-Z2 归档里的卷积周期与逐图分数。"""
# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
from finals_check import *
sim=bench/'night_road_next10/day12_conv2_weight_buffer/sim/candidate'
e=pd.read_csv(sim/'weight_lvb_events.csv')
o=pd.read_csv(sim/'weight_lvb_outcomes.csv')
print('address and sequence',e.address.equals(o.address),e.event.equals(o.event+1))
print(len(e),e.address.nunique(),e.address.value_counts().value_counts().to_dict(),e.cycles.value_counts().to_dict(),o.hit.sum(),6*len(e)-e.cycles.sum())
old=pd.read_csv(bench/'conv2_4x4_bias_reuse_20261206/board_23645.csv')
timing=bench/'night_road_next10/day15_release/timing/results'
new=pd.read_csv(timing/'full_new_resident.csv')
pair=pd.read_csv(timing/'paired.csv')
for a,b,prefix in [(old,new,'original_'),(pair.query("config=='old_independent'"),pair.query("config=='new_independent'"),'score_')]:
    a,b=[v.set_index(['index','label']).sort_index() for v in (a,b)]
    print(len(a),a.index.equals(b.index),'errors',np.sum(a.filter(regex='^'+prefix+'(?!prediction)').values!=b.filter(regex='^score_').values))
    for col in ['conv1_cycles','conv2_cycles','pool_fc_cycles','image_cycles']:
        print(col,(a[col]-b[col]).value_counts().head().to_dict())
    print('other',((a.image_cycles-b.image_cycles)-(a.conv2_cycles-b.conv2_cycles)).describe().to_dict())
