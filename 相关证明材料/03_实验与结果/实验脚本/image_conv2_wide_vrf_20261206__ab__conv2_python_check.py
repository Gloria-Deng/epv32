#!/usr/bin/env python3
"""Compare: naive packed-layout reference vs tools/autotile reference.py, plus a
full transcription of the old 3x2-tile kernel schedule. Pinpoints the inexactness."""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

def parse_array(name: str) -> list[int]:
    header = (ROOT / "03_实验与结果/results/bench/image_conv2_weight_trace_20261205/firmware/current_bundle"
              "/image10/src/autotile_cifar10_int8_weights.h").read_text(encoding="utf-8")
    pattern = r"static const \w+ " + name + r"\[\d+\][^=]*=\s*\{(.*?)\};"
    body = re.search(pattern, header, re.S).group(1)
    return [int(v.strip()) for v in body.replace("\n", " ").split(",") if v.strip()]

w = parse_array("at_cifar10_int8_w_conv2")
b = parse_array("at_cifar10_int8_b_conv2")
m = parse_array("at_cifar10_int8_m_conv2")
inp = [((i * 37 + 13) % 251) - 125 for i in range(8 * 8 * 16)]

def requant(acc, mult):
    v = (acc * mult + (1 << 30)) >> 31
    v += 1 << 5
    v >>= 6
    v = max(-128, min(127, v))
    return max(0, v)

# 1) naive packed-layout reference (the formula used in the C bench)
naive = []
for oy in range(6):
    for ox in range(6):
        for oc in range(16):
            acc = b[oc]
            for tap in range(9):
                ky, kx = tap // 3, tap % 3
                for ic in range(16):
                    wv = w[(((oc // 4) * 9 + tap) * 4 + ic // 4) * 16 + (oc % 4) * 4 + ic % 4]
                    acc += inp[((oy + ky) * 8 + ox) * 16 + ic] * wv
            naive.append(requant(acc, m[oc]))

# 2) reference.py
from tools.autotile.parser import load_model
from tools.autotile.reference import evaluate_layer
model = load_model(str(ROOT / "03_实验与结果/results/bench/cifar10x10_20261204/cifar_int8.h"), str(ROOT))
layer = next(item for item in model.graph.layers if item.name == "conv2")
ref = evaluate_layer(layer, list(inp))

agree = sum(a == r for a, r in zip(naive, ref))
print("naive vs reference.py:", agree, "/", len(ref))
print("naive[:12]:", naive[:12])
print("ref  [:12]:", ref[:12])

# 3) transcribe the OLD kernel schedule exactly (wide_vmac16 tiled 2x3, stagger loads,
#    taps in (ky,kx) order, chunks q inner with per-tap first-use loads)
def transcribe_old():
    out = {}
    for ocg in range(4):
        oc_base = ocg * 4
        for ty in (0, 3):          # tile y origin, height 3
            for tx in (0, 2, 4):   # tile x origin, width 2
                # 6 accumulator vectors, one per pixel; lane g = oc (oc_base + g)
                accs = [[b[oc_base + g] for g in range(4)] for _ in range(6)]
                for q in range(4):
                    for ky in range(3):
                        for kx in range(2):
                            vector = (ocg * 9 + ky * 3 + kx) * 4 + q
                            wv = w[vector * 16: vector * 16 + 16]
                            for pixel in range(6):
                                dy, dx = divmod(pixel, 2)
                                for g in range(4):
                                    for i in range(4):
                                        ic = q * 4 + i
                                        act = inp[((ty + ky + dy) * 8 + tx + kx + dx) * 16 + ic]
                                        accs[pixel][g] += act * wv[g * 4 + i]
                for pixel in range(6):
                    dy, dx = divmod(pixel, 2)
                    for g in range(4):
                        out[((ty + dy) * 6 + tx + dx) * 16 + oc_base + g] = \
                            requant(accs[pixel][g], m[oc_base + g])
    return [out[i] for i in range(6 * 6 * 16)]

old_sched = transcribe_old()
agree2 = sum(a == r for a, r in zip(old_sched, ref))
print("old-schedule transcription vs reference.py:", agree2, "/", len(ref))
