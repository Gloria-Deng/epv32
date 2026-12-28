"""Run at the project root. Inspect the first two fused production writes."""
import csv, sys
from pathlib import Path
sys.path.insert(0, '02_验证与工具/tb/golden')
from epv_iss import ISS, v_lane_w

root = Path('03_实验与结果/results/bench')
cpu = ISS(enable_epv=True, tmac_enable=True, requant_relu_enable=True)
cpu.reset(0x80000000)
cpu.load_image(0x80000000, (root/'conv2_4x4_bias_reuse_20261206/candidate_firmware.bin').read_bytes())
with (root/'night_road_next10/day14_resident_weight_buffer/encoding_vreq4_relu_records.csv').open() as stream:
    rows = list(csv.DictReader(stream))
for row in rows[:2]:
    pc = int(row['pc'],16)
    while cpu.pc != pc:
        cpu.step()
    word = cpu.ram[(pc - 0x80000000) >> 2]
    a, b, d = [(word >> k) & 31 for k in (15,20,7)]
    data = [[v_lane_w(cpu.vregs[v],i) for i in range(4)] for v in (a,b)]
    hi = [(x*y+(1<<30))>>31 for x,y in zip(*data)]
    shift = cpu.vcfg & 31
    bias = (1<<(shift-1)) if shift and cpu.vcfg & (1<<16) else 0
    zp = (((cpu.vcfg>>8)&255)^128)-128
    before = [((x+bias)>>shift)+zp for x in hi]
    out = [min(127,max(0,x)) for x in before]
    cpu.step()
    print(hex(pc),hex(word),a,b,d,data,hi,shift,bias,zp,before,out,format(cpu.vregs[d],'08x'),row['v31_0'],flush=True)
