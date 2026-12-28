"""finals_evaluation.py -- 对照新旧板载结果，统计标签、通过数与分数差异。"""
# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
from finals_check import *
from pathlib import Path
import json
for name in ('row','fixed'):
    for mode in ['','_balanced']:
        x=pd.read_csv(out/f'board8_{name}{mode}.csv')
        y=pd.read_csv(bench/('completion_20261204/image8_'+('balanced' if mode else 'fast')+'.csv'),nrows=10000)
        print(name,mode,len(x), 'label,flip,first,final differences',
            sum(x.label!=y.label),sum(x.passes!=y.inference_count),
            (x.filter(regex='^s[0-9]').values!=y.filter(regex='^original_(?!prediction)').values).sum(),
            (x.filter(regex='^f[0-9]').values!=y.filter(regex='^final_(?!prediction)').values).sum())
for name in ('switch','switch_fixed'):
    df=pd.read_csv(out/f'{name}.csv')
    print(name,len(df),df.firmware_written.sum(),df.core_request_id.diff().dropna().unique(),df.file_to_result_ms.quantile([.5,.95]).tolist())
d=pd.read_csv(out/'pipeline.csv')
print(d.groupby('mode')[['fps','first','p50','p95','wait']].median())
d=pd.read_csv(bench/'speech_noise_20261204/events.csv')
print(d.groupby('background').candidate_ms.agg(['size','count']))
print((d.candidate_ms-d.start_ms).quantile([.5,.95]))
night=bench/'night_road_next10/day18_same_segment_night_closure'
t=pd.read_csv(night/'same_segment_trucks.csv')
print(t.filter(regex='^l[1234]_').sum())
print(pd.read_csv(night/'same_segment_gt_replay.csv').replay_pred.value_counts())
print(pd.crosstab(pd.read_csv(out/'requests.csv')['标注'],pd.read_csv(out/'requests.csv')['状态']).tail())
