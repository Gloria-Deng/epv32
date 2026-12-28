"""vcd_probe2.py -- 读取 .vcd/.vcd.gz 波形并输出第二组时序探针摘要到 results/wave/probe2.txt。"""
# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import io,re,json,os,sys,gzip


def resolve(p):
    if os.path.isfile(p):
        return p, False
    if os.path.isfile(p + '.gz') and os.path.isfile(p + '.gz.json'):
        return p + '.gz', True
    sys.exit("VCD_MISSING: neither %s nor %s.gz(+sidecar) exists; probe2.txt would be stale"
             % (p, p))
path=os.path.abspath(sys.argv[1]) if len(sys.argv)>1 else '03_实验与结果/results/wave/bisect.vcd'
path, isgz = resolve(path)
open_txt = (lambda p: gzip.open(p, 'rt', encoding='utf-8', errors='replace')) if isgz \
    else (lambda p: io.open(p, encoding='utf-8', errors='replace'))
OUT=open('03_实验与结果/文本与日志/wave__probe2.txt','w',encoding='utf-8')
def w(*a): print(*a,file=OUT)
names={}; stack=[]; inhead=True
with open_txt(path) as fh:
    for raw in fh:
        line=raw.strip()
        if inhead:
            if line.startswith('$scope'):
                m=re.match(r'\$scope\s+\S+\s+(\S+)',line)
                if m: stack.append(m.group(1))
            elif line.startswith('$upscope'):
                if stack: stack.pop()
            elif line.startswith('$var'):
                m=re.match(r'\$var\s+(\S+)\s+(\d+)\s+(\S+)\s+(\S+)',line)
                if m: names[m.group(3)]='.'.join(stack+[m.group(4)])
            elif line.startswith('$enddefinitions'): inhead=False
keys=['idex_inst','i_valid','c0_lvb','c0_svb','mem_ph','active','wc','base','o_mem_addr','o_mem_wdata','o_mem_req',
      'o_mem_we','macc','o_illegal','o_done','o_busy','i_mem_rdata','i_mem_grant','vrf','o_vcfg']
want={}
for i,n in names.items():
    tail=n.split('.')[-1]
    if any(n.endswith('.'.join(suf)) for suf in [[k] for k in keys]): want[i]=n
w("watching:");
for i,n in sorted(want.items(),key=lambda x:x[1]): w("   ",n)
cur={}; t=0; shown=0; prev_epv=False
with open_txt(path) as fh:
    started=False
    for raw in fh:
        if not started:
            if '$enddefinitions' in raw: started=True
            continue
        line=raw.strip()
        if not line: continue
        if line[0]=='#':
            t=int(line[1:])
            e=cur.get('c0_lvb','0')=='1' or cur.get('c0_svb','0')=='1'
            if (e or prev_epv) and shown<80:
                shown+=1
                w("t=%-6d %s"%(t,json.dumps(cur,ensure_ascii=False)))
            prev_epv=e
            continue
        ident=None;val=None
        m=re.match(r'(\S+)\s+(\S+)$',line)
        if m and m.group(2) in want: ident,val=m.group(2),m.group(1)
        elif line[0] in '01xzXZ' and line[1:] in want: ident,val=line[1:],line[0]
        if ident: cur[want[ident].split('.')[-1]]=val
w("shown",shown)
w("source", path, "gz=%d" % int(isgz))
OUT.close(); print("WROTE probe2 gz=%d" % int(isgz))
