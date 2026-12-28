"""Compare resident image8 schedules on the same RTL and two CIFAR inputs."""
# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
from finals_check import *
import os,json
sys.path.insert(0,str(bench/'night_road_next10/day14_resident_weight_buffer'))
import run_resident_sim as sim
work=Path(sys.argv[1]).resolve()
os.environ.update(sim.tc_env.build_subprocess_env(
    {"VERILATOR_ROOT":sim.tc_env.find_verilator_root(sim.VERILATOR) or str(sim.VERILATOR.parent.parent/"share/verilator")},include_verilator=True))
pixels,_=next(image_batches(Path(sys.argv[2]),2,8))
for tile in sys.argv[3:] or ['row','4x2','4x4']:
    sim.SOURCE=work/tile/'shared'
    sim.WORK=work/tile/'sim'
    sim.WORK.mkdir(exist_ok=True)
    cases=sim.make_cases()[6:8]
    for i,case in enumerate(cases):
        case.update(mode=31,adaptive=True,name=f'input{i}')
        data=pixels[i].tobytes().ljust(512,b'\0')
        Path(case['input']).write_text(''.join(f'{int.from_bytes(data[j:j+4],"little"):08x}\n' for j in range(0,512,4)))
    for enabled in (True,False):
        tag='on' if enabled else 'off'
        res=sim.run(tag,enabled,cases)
        print(tile,tag,res['counters'],flush=True)
        (out/f'{tile}_{tag}.json').write_text(json.dumps({k:res[k] for k in ('rows','counters')},indent=2))
