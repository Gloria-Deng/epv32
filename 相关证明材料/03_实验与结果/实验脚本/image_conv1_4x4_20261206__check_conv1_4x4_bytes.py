#!/usr/bin/env python3
"""Native byte-lane execution of the generated candidate against Python integers.

This is independent of the generated schedule: the Python reference below is a
naive (oy, ox, oc, ky, kx, ic) loop using the logical model weights.  The C EPV
model implements each vector instruction byte-lane; it does not call AutoTile's
reference or generated code to compute expected values.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from conv1_4x4_candidate import compact_graph, generate
from tools.autotile.parser import load_model
from tools.autotile.reference import evaluate_layer, requant

MOCK = r'''
#ifndef MOCK_EPV_H
#define MOCK_EPV_H
#include <stdint.h>
#include <string.h>
#define EPV_SVB_TAIL 16
#define EPV_SVB_HAS_TAIL(name,n) _Static_assert(sizeof(name)>=(n)+16,"tail");
#define EPV_SVB_BUF(name,n) int8_t name[(n)+16]; EPV_SVB_HAS_TAIL(name,n)
#define VCFG_S(s) (s)
#define VCFG_RND 0x10000
#define VCFG_RB(rb) (((rb)&255)<<8)
static uint8_t mock_v[20][16];
static int mock_shift, mock_rb;
static inline void epv_cfg(int c) { mock_shift=c&31; mock_rb=(c>>8)&255; if(mock_rb>=128) mock_rb-=256; }
static inline void epv_lvb(int vd,uint32_t off,uintptr_t addr) { memcpy(mock_v[vd],(const void *)(addr+off),16); }
static inline void epv_svb(int vs,uint32_t off,uintptr_t addr) { memcpy((void *)(uintptr_t)(addr+off),mock_v[vs],16); }
static inline void epv_mvx(int vd,uint32_t v) { for(int j=0;j<4;++j) memcpy(mock_v[vd]+4*j,&v,4); }
#define epv_xmv(rd,vs) memcpy(&(rd),mock_v[vs],4)
static inline int32_t mock_i32(const uint8_t *p) { int32_t v; memcpy(&v,p,4); return v; }
static inline void mock_put_i32(uint8_t *p,int32_t v) { memcpy(p,&v,4); }
static inline void epv_vmac4(int d,int a,int b) { for(int j=0;j<4;++j) { int32_t v=mock_i32(mock_v[d]+4*j); for(int m=0;m<4;++m) v+=(int32_t)(int8_t)mock_v[a][4*j+m]*(int8_t)mock_v[b][4*j+m]; mock_put_i32(mock_v[d]+4*j,v); } }
static inline void epv_vmac4s(int d,uint32_t a,int b) { uint8_t av[16]; for(int j=0;j<4;++j) memcpy(av+4*j,&a,4); epv_vmac4(d,-1,b); for(int j=0;j<4;++j){int32_t v=mock_i32(mock_v[d]+4*j);for(int m=0;m<4;++m)v+=(int32_t)(int8_t)av[4*j+m]*(int8_t)mock_v[b][4*j+m];mock_put_i32(mock_v[d]+4*j,v);} }
static inline void epv_vreq4(int d,int a,int b) { for(int j=0;j<4;++j) { int64_t t=((int64_t)mock_i32(mock_v[a]+4*j)*(int64_t)mock_i32(mock_v[b]+4*j)+(1LL<<30))>>31; if(mock_shift) t+=1LL<<(mock_shift-1); t>>=mock_shift; t+=mock_rb; mock_v[d][j]=(uint8_t)(int8_t)(t>127?127:(t< -128?-128:t)); } }
static inline void epv_vreq4_relu(int d,int a,int b) { epv_vreq4(d,a,b);for(int j=0;j<16;++j)if((int8_t)mock_v[d][j]<0)mock_v[d][j]=0; }
static inline void epv_vrelu8(int d,int a) { for(int j=0;j<16;++j) { int v=(int8_t)mock_v[a][j]; mock_v[d][j]=(uint8_t)(v>0?v:0); } }
static inline void epv_vmax8(int d,int a,int b) { for(int j=0;j<16;++j) { int x=(int8_t)mock_v[a][j],y=(int8_t)mock_v[b][j]; mock_v[d][j]=(uint8_t)(x>y?x:y); } }
#endif
'''
# The mock VMAC4S above must not also apply a stale destination contribution.
MOCK = MOCK.replace(
    "epv_vmac4(d,-1,b); for(int j=0;j<4;++j){int32_t v=mock_i32(mock_v[d]+4*j);",
    "for(int j=0;j<4;++j){int32_t v=mock_i32(mock_v[d]+4*j);")


def naive_conv1(layer, src):
    """Independent logical-weight implementation, including fused ReLU."""
    ih, iw, cin = layer.input_shape
    oh, ow, cout = layer.output_shape
    kh, kw = layer.kernel
    result = []
    for oy in range(oh):
        for ox in range(ow):
            for oc in range(cout):
                acc = layer.bias[oc]
                for ky in range(kh):
                    for kx in range(kw):
                        iy, ix = oy + ky, ox + kx
                        for ic in range(cin):
                            w = layer.weights[(oc * kh * kw + ky * kw + kx) * cin + ic]
                            acc += src[(iy * iw + ix) * cin + ic] * w
                result.append(max(0, requant(acc, layer.multiplier[oc], layer.shift, layer.zero_point)))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-src", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    model = load_model(str(ROOT / "03_实验与结果/results/bench/cifar10x10_20261204/cifar_int8.h"), ROOT)
    graph, _, _, code, selections = generate(model, (4, 4))
    layer = graph.layers[0]
    if (args.candidate_src / "autotile_cifar10_int8.c").read_text(encoding="utf-8") != code:
        raise AssertionError("candidate source does not match the current generator")
    rng = random.Random(0xC0FFEE)
    samples = [[v for start in range(0, len(sample), 16) for v in sample[start:start + 3]]
               for sample in model.test_inputs]
    samples += [[rng.randrange(-128, 128) for _ in range(300)] for _ in range(32)]
    samples += [[v] * 300 for v in (-128, -1, 0, 1, 127)]
    samples += [[(-128 if i % 2 else 127) for i in range(300)],
                [(127 if (i // 3 + i) % 2 else -128) for i in range(300)]]
    expected = [naive_conv1(layer, sample) for sample in samples]
    # Cross-check the naive helper against AutoTile's separately maintained reference.
    for sample, want in zip(samples, expected):
        assert want == [max(0, v) for v in evaluate_layer(layer, sample)]
    (out / "epv32_hw.h").write_text(MOCK, encoding="utf-8")
    native = code.replace("(uint32_t)(uintptr_t)", "(uintptr_t)")
    (out / "candidate.c").write_text(native, encoding="utf-8")
    (out / "autotile_cifar10_int8_weights.h").write_text((args.candidate_src / "autotile_cifar10_int8_weights.h").read_text(encoding="utf-8"), encoding="utf-8")
    arrays = ["static const int8_t probe_input[%d] = {%s};" % (len(samples) * 300, ",".join(map(str, sum(samples, [])))),
              "static const int8_t probe_expected[%d] = {%s};" % (len(samples) * 1024, ",".join(map(str, sum(expected, []))))]
    harness = '#include <stdio.h>\n#include "candidate.c"\n' + "\n".join(arrays) + r'''
int main(void) {
  int bad = 0;
  for (int s = 0; s < SAMPLES; ++s) {
    int8_t output[1024];
    at_cifar10_int8_op_conv1(probe_input + s * 300, output);
    for (int i = 0; i < 1024; ++i) {
      if (output[i] != probe_expected[s * 1024 + i]) {
        if (bad < 8) printf("mismatch sample=%d index=%d got=%d want=%d\n", s, i, output[i], probe_expected[s * 1024 + i]);
        ++bad;
      }
    }
  }
  printf("CONV1_BYTE_CHECK samples=%d bytes=%d mismatches=%d\n", SAMPLES, SAMPLES * 1024, bad);
  return bad != 0;
}
'''.replace("SAMPLES", str(len(samples)))
    (out / "check.c").write_text(harness, encoding="utf-8")
    gcc = Path(r"E:\msys64\ucrt64\bin\gcc.exe")
    env = dict(os.environ)
    env["PATH"] = str(gcc.parent) + os.pathsep + env.get("PATH", "")
    subprocess.run([str(gcc), "-std=gnu11", "-O0", "-no-pie", "-Wl,--image-base=0x400000",
                    "-I", str(out), str(out / "check.c"), "-o", str(out / "check.exe")], env=env, check=True)
    proc = subprocess.run([str(out / "check.exe")], capture_output=True, text=True, check=False)
    print(proc.stdout, end="")
    if proc.stderr:
        print(proc.stderr, file=sys.stderr)
    report = {"samples": len(samples), "bytes_per_sample": 1024, "compared_bytes": len(samples) * 1024,
              "mismatches": int(proc.stdout.split("mismatches=")[1].splitlines()[0]),
              "exit_code": proc.returncode, "selections": selections, "tile_name": "4x4",
              "register_model": {"accumulators": "v0..v15", "weight": "v18", "multiplier": "v19", "words": 20},
              "method": "naive Python logical convolution -> independent native byte-lane EPV instruction model"}
    (out / "byte_check.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
