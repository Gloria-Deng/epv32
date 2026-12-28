#!/usr/bin/env python3
"""Validate the KWS AutoTile JSON, binary offsets, and firmware ABI."""
from __future__ import annotations

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
import hashlib
import json
from math import prod
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "02_验证与工具/流程脚本"))
from atomic_json import write_json_atomic
OUT = ROOT / "03_实验与结果/results" / "bench" / "kws"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate(auto, quant, header, runtime, blob_size, sample_size):
    p = []
    bin_macro = re.search(r"(?m)^#define KWS_POOL_BINS (\d+)$", header)
    bins = int(bin_macro[1]) if bin_macro else 1
    if bins not in (1, 2):
        p.append("unsupported KWS_POOL_BINS")
    fc_inputs = 16 * bins
    if auto.get("schema") != "epv32.autotile.kws.v1":
        p.append("schema mismatch")
    layers = auto.get("layers", [])
    if [x.get("name") for x in layers] != ["conv1", "dw1", "pw1", "dw2", "pw2", "pool", "logits"]:
        p.append("layer order mismatch")
    if auto.get("input_shape") != [32, 16] or auto.get("output_shape") != [12]:
        p.append("model shape mismatch")
    for layer in layers:
        if layer.get("op") in ("conv1d", "fc") and layer.get("tile", {}).get("channel", layer.get("tile", {}).get("input_channel")) != 16:
            p.append("%s is not a 16-lane tile" % layer.get("name"))
        for field in ("weights", "bias", "scale", "weight_scale", "shift", "multiplier"):
            if field in layer and layer[field] not in quant:
                p.append("%s references missing quant field %s" % (layer.get("name"), field))
    shapes = {"conv1_w": [16, 3, 16], "dw1_w": [3, 16], "pw1_w": [16, 16],
              "dw2_w": [3, 16], "pw2_w": [16, 16], "fc_w": [12, fc_inputs]}
    pool_layer = next((layer for layer in layers if layer.get("name") == "pool"), {})
    logits_layer = next((layer for layer in layers if layer.get("name") == "logits"), {})
    if pool_layer.get("output_shape") != [fc_inputs] or logits_layer.get("input_shape") != [fc_inputs]:
        p.append("pool and classifier shapes do not match the firmware")
    for name, shape in shapes.items():
        value = quant.get(name)
        got = []
        while isinstance(value, list):
            got.append(len(value))
            value = value[0] if value else None
        if got != shape:
            p.append("%s shape mismatch: %s" % (name, got))
    for name in ("conv1", "dw1", "pw1", "dw2", "pw2", "fc"):
        shift = quant.get(name + "_shift")
        mult = quant.get(name + "_multiplier")
        if not isinstance(shift, int) or not (0 <= shift <= 31):
            p.append("%s shift out of range" % name)
        if not isinstance(mult, list) or not mult or any((not isinstance(v, int)) or v <= 0 or v > 2**31 - 1 for v in mult):
            p.append("%s multiplier is not positive int32" % name)
        if float(quant.get(name + "_scale", 0)) <= 0:
            p.append("%s scale is not positive" % name)
    offsets = auto.get("artifacts", {}).get("weights_offsets", {})
    for name, row in offsets.items():
        if row.get("offset", -1) < 0 or row.get("offset", 0) + row.get("nbytes", 0) > blob_size:
            p.append("%s weight range exceeds weights.bin" % name)
    if blob_size != sum(prod(shape) for shape in shapes.values()):
        p.append("weights.bin size does not match the layer shapes")
    if sample_size != 16 * 32 * 16:
        p.append("samples.bin size mismatch")
    for name, value in {"KWS_T": 32, "KWS_C": 16, "KWS_NCLS": 12, "KWS_NSIM": 16}.items():
        m = re.search(r"(?m)^#define %s (\d+)$" % name, header)
        if not m or int(m.group(1)) != value:
            p.append("header macro %s mismatch" % name)
    for name in ("conv1", "dw1", "pw1", "dw2", "pw2", "fc"):
        m = re.search(r"(?m)^#define KWS_S_%s (\d+)$" % name.upper(), header)
        if not m or int(m.group(1)) != quant.get(name + "_shift"):
            p.append("header shift %s mismatch" % name)
    for fn in ("kws_conv1d_ref", "kws_conv1d_epv", "kws_depthwise_ref", "kws_depthwise_epv",
               "kws_avgpool_ref", "kws_avgpool_epv", "kws_fc_ref", "kws_fc_epv"):
        if fn + "(" not in runtime:
            p.append("missing ABI function " + fn)
    return p


def load(bundle=None):
    folder = bundle or OUT
    auto = json.loads((folder / "autotile.json").read_text(encoding="utf-8"))
    quant = json.loads((folder / "quant.json").read_text(encoding="utf-8"))
    header_path = (bundle or ROOT / "01_设计源码/sw" / "kws") / "kws_int8.h"
    header = header_path.read_text(encoding="utf-8")
    runtime = (ROOT / "01_设计源码/sw" / "kws" / "kws_runtime.c").read_text(encoding="utf-8")
    return auto, quant, header, runtime, (folder / "weights.bin").stat().st_size, (folder / "samples.bin").stat().st_size


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--bundle", type=Path, help="check a portable firmware export")
    a = ap.parse_args()
    folder = a.bundle or OUT
    auto, quant, header, runtime, bs, ss = load(a.bundle)
    if a.selftest:
        cases = [("clean", {}, [], []),
                 ("bad shift", {"quant": {"conv1_shift": 32}}, ["shift"], None),
                 ("missing ABI", {"runtime": "/*empty*/"}, ["ABI"], None),
                 ("bad offset", {"auto": {"artifacts": {"weights_offsets": {"conv1_w": {"offset": 999999, "nbytes": 768}}}}}, ["range"], None)]
        bad = 0
        for tag, patch, want, _ in cases:
            au, qu, he, ru, b, s = auto, quant, header, runtime, bs, ss
            if "quant" in patch:
                qu = dict(qu); qu.update(patch["quant"])
            if "runtime" in patch:
                ru = patch["runtime"]
            if "auto" in patch:
                au = dict(au); au.update(patch["auto"])
            pr = validate(au, qu, he, ru, b, s)
            ok = (not pr) if tag == "clean" else any(any(w in x for w in want) for x in pr)
            print("KWS_AUTOTILE_SELFTEST_%s %s" % ("OK" if ok else "FAIL", tag))
            bad += not ok
        print("KWS_AUTOTILE_SELFTEST_%s cases=%d injections=%d bad=%d" %
              ("OK" if not bad else "FAIL", len(cases), len(cases) - 1, bad))
        return 1 if bad else 0
    pr = validate(auto, quant, header, runtime, bs, ss)
    out = {"schema": "epv32.kws.autotile_check.v1", "gate": "PASS" if not pr else "FAIL",
           "problems": pr, "layers": len(auto["layers"]), "weights_bytes": bs,
           "samples_bytes": ss, "autotile_sha256": sha256(folder / "autotile.json"),
           "quant_sha256": sha256(folder / "quant.json"),
           "header_sha256": sha256((a.bundle or ROOT / "01_设计源码/sw" / "kws") / "kws_int8.h"),
           "runtime_sha256": sha256(ROOT / "01_设计源码/sw" / "kws" / "kws_runtime.c")}
    write_json_atomic(str(folder / "autotile_check.json"), out)
    print("KWS_AUTOTILE_%s layers=%d weights_bytes=%d problems=%d" %
          (out["gate"], out["layers"], bs, len(pr)))
    for x in pr:
        print("  PROBLEM:", x)
    return 0 if not pr else 1


if __name__ == "__main__":
    sys.exit(main())
