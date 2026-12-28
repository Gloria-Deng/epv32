#!/usr/bin/env python3
"""Independent naive-Python/native byte-lane check of the 4x4 bias-reuse candidate.

Expected bytes come from a direct (oy, ox, oc, ky, kx, ic) convolution over the
logical model weights, not AutoTile's reference or generated schedule.  The
candidate C runs against a native nineteen-register byte-lane EPV model.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
STUDY = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from tools import autotile
autotile.__path__.insert(0, str(STUDY / "research_source/tools/autotile"))
from conv2_bias_reuse_candidate import generate
from tools.autotile.parser import load_model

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
static inline void epv_lvb(int vd,uint32_t off,uintptr_t addr) { if(vd<0||vd>=20) __builtin_trap(); memcpy(mock_v[vd],(const void *)(addr+off),16); }
static inline void epv_svb(int vs,uint32_t off,uintptr_t addr) { if(vs<0||vs>=20) __builtin_trap(); memcpy((void *)(uintptr_t)(addr+off),mock_v[vs],16); }
static inline void epv_mvx(int vd,uint32_t v) { for(int j=0;j<4;++j) memcpy(mock_v[vd]+4*j,&v,4); }
#define epv_xmv(rd,vs) memcpy(&(rd),mock_v[vs],4)
static inline int32_t mock_i32(const uint8_t *p) { int32_t v; memcpy(&v,p,4); return v; }
static inline void mock_put_i32(uint8_t *p,int32_t v) { memcpy(p,&v,4); }
static inline void epv_vmac4(int d,int a,int b) { for(int j=0;j<4;++j) { int32_t v=mock_i32(mock_v[d]+4*j); for(int m=0;m<4;++m) v+=(int32_t)(int8_t)mock_v[a][4*j+m]*(int8_t)mock_v[b][4*j+m]; mock_put_i32(mock_v[d]+4*j,v); } }
static inline void epv_vmac4s(int d,uint32_t a,int b) { uint8_t av[16]; for(int j=0;j<4;++j) memcpy(av+4*j,&a,4); for(int j=0;j<4;++j){int32_t v=mock_i32(mock_v[d]+4*j);for(int m=0;m<4;++m)v+=(int32_t)(int8_t)av[4*j+m]*(int8_t)mock_v[b][4*j+m];mock_put_i32(mock_v[d]+4*j,v);} }
static inline void epv_vreq4(int d,int a,int b) { for(int j=0;j<4;++j) { int64_t t=((int64_t)mock_i32(mock_v[a]+4*j)*(int64_t)mock_i32(mock_v[b]+4*j)+(1LL<<30))>>31; if(mock_shift) t+=1LL<<(mock_shift-1); t>>=mock_shift; t+=mock_rb; mock_v[d][j]=(uint8_t)(int8_t)(t>127?127:(t< -128?-128:t)); } }
static inline void epv_vreq4_relu(int d,int a,int b) { epv_vreq4(d,a,b);for(int j=0;j<16;++j)if((int8_t)mock_v[d][j]<0)mock_v[d][j]=0; }
static inline void epv_vrelu8(int d,int a) { for(int j=0;j<16;++j) { int v=(int8_t)mock_v[a][j]; mock_v[d][j]=(uint8_t)(v>0?v:0); } }
static inline void epv_vmax8(int d,int a,int b) { for(int j=0;j<16;++j) { int x=(int8_t)mock_v[a][j],y=(int8_t)mock_v[b][j]; mock_v[d][j]=(uint8_t)(x>y?x:y); } }
#endif
'''


def requant(acc, multiplier, shift, zero_point):
    value = (acc * multiplier + (1 << 30)) >> 31
    if shift > 0:
        value += 1 << (shift - 1)
    value >>= shift
    value += zero_point
    return max(-128, min(127, value))


def naive_conv(layer, source, relu=False):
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
                            weight = layer.weights[(oc * kh * kw + ky * kw + kx) * cin + ic]
                            acc += source[(iy * iw + ix) * cin + ic] * weight
                value = requant(acc, layer.multiplier[oc], layer.shift, layer.zero_point)
                result.append(max(0, value) if relu else value)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-src", type=Path, required=True)
    parser.add_argument("--candidate-src", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    baseline = args.baseline_src.resolve()
    if baseline.name == "src":
        baseline = baseline.parent
    baseline = baseline / "src" if (baseline / "src").is_dir() else baseline
    model = load_model(str(baseline / "cifar_int8.h"), ROOT)
    graph, _, _, code, selections = generate(model, True)
    candidate = args.candidate_src.resolve()
    if candidate.name == "src":
        candidate = candidate.parent
    candidate = candidate / "src" if (candidate / "src").is_dir() else candidate
    assert (candidate / "autotile_cifar10_int8.c").read_text(encoding="utf-8") == code
    conv2 = code[code.index("static void at_cifar10_int8_op_conv2"):]
    assert "at_spill" not in conv2 and "epv_svb(" not in conv2
    assert "epv_vmac4s(15," in conv2 and ", 16);" in conv2 and ", 17);" in conv2
    assert "epv_vmax8(0, 18, 18)" in conv2
    conv1, conv2_layer = graph.layers[0], graph.layers[2]
    samples = []
    for sample in model.test_inputs:
        rgb = [value for start in range(0, len(sample), 16) for value in sample[start:start + 3]]
        samples.append(naive_conv(conv1, rgb, relu=True))
    rng = random.Random(0x4A4C0FFEE)
    samples += [[rng.randrange(-128, 128) for _ in range(10 * 10 * 16)] for _ in range(32)]
    samples += [[value] * (10 * 10 * 16) for value in (-128, -1, 0, 1, 127)]
    samples += [[(-128 if index % 2 else 127) for index in range(10 * 10 * 16)],
                [(127 if (index // 3 + index) % 2 else -128) for index in range(10 * 10 * 16)]]
    expected = [naive_conv(conv2_layer, sample, relu=True) for sample in samples]
    out_elems = 8 * 8 * 16
    assert all(len(row) == out_elems for row in expected)
    (out / "epv32_hw.h").write_text(MOCK, encoding="utf-8")
    (out / "candidate.c").write_text(code.replace("(uint32_t)(uintptr_t)", "(uintptr_t)"), encoding="utf-8")
    (out / "autotile_cifar10_int8_weights.h").write_bytes(
        (candidate / "autotile_cifar10_int8_weights.h").read_bytes())
    arrays = [
        "static const int8_t probe_input[%d] = {%s};" %
        (len(samples) * 1600, ",".join(map(str, sum(samples, [])))),
        "static const int8_t probe_expected[%d] = {%s};" %
        (len(samples) * out_elems, ",".join(map(str, sum(expected, [])))),
    ]
    harness = '#include <stdio.h>\n#include "candidate.c"\n' + "\n".join(arrays) + r'''
int main(void) {
  int bad = 0;
  for (int s = 0; s < SAMPLES; ++s) {
    int8_t output[OUT_BYTES];
    at_cifar10_int8_op_conv2(probe_input + s * 1600, output);
    for (int i = 0; i < OUT_BYTES; ++i) {
      if (output[i] != probe_expected[s * OUT_BYTES + i]) {
        if (bad < 8) printf("mismatch sample=%d index=%d got=%d want=%d\n", s, i, output[i], probe_expected[s * OUT_BYTES + i]);
        ++bad;
      }
    }
  }
  printf("CONV2_BYTE_CHECK samples=%d bytes=%d mismatches=%d\n", SAMPLES, SAMPLES * OUT_BYTES, bad);
  return bad != 0;
}
'''.replace("SAMPLES", str(len(samples))).replace("OUT_BYTES", str(out_elems))
    (out / "check.c").write_text(harness, encoding="utf-8")
    gcc = Path(r"E:\msys64\ucrt64\bin\gcc.exe")
    env = dict(os.environ)
    env["PATH"] = str(gcc.parent) + os.pathsep + env.get("PATH", "")
    subprocess.run([str(gcc), "-std=gnu11", "-O0", "-no-pie", "-Wl,--image-base=0x400000",
                    "-I.", "check.c", "-o", "check.exe"], cwd=out, env=env, check=True)
    proc = subprocess.run([str(out / "check.exe")], capture_output=True, text=True, check=False)
    print(proc.stdout, end="")
    if proc.stderr:
        print(proc.stderr, file=sys.stderr)
    mismatches = int(proc.stdout.split("mismatches=")[1].splitlines()[0])
    report = {
        "samples": len(samples), "model_samples": len(model.test_inputs),
        "random_samples": 32, "constant_samples": 5, "alternating_extreme_samples": 2,
        "bytes_per_sample": out_elems, "compared_bytes": len(samples) * out_elems,
        "mismatches": mismatches, "exit_code": proc.returncode,
        "tile_name": "4x4", "bias_reuse": True, "selections": selections,
        "register_model": {"accumulators": "v0..v15", "weights": "v16",
                           "multiplier": "v17", "bias": "v18", "configured_words": 19},
        "method": "independent naive Python logical conv2 -> native 19-register byte-lane EPV instruction model",
        "model_sample_inputs": "independent naive Python conv1+ReLU from compact RGB model inputs",
    }
    (out / "byte_check.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    raise SystemExit(proc.returncode)


if __name__ == "__main__":
    main()
