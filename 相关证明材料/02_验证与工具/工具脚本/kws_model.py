#!/usr/bin/env python3
"""Deterministic 1D DS-CNN, exact EPV32 INT8 arithmetic, and export artifacts."""
from __future__ import annotations

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import hashlib
import json
from pathlib import Path
import sys
from typing import Dict

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "02_验证与工具/流程脚本"))
from atomic_json import write_json_atomic
from kws_data import (ATTRIBUTION, CLASSES, DATASET_NAME, DATASET_URL, INPUT_SCALE,
                      LICENSE_NAME, LICENSE_URL, MINI_URL, PAPER_URL, SEED,
                      SPLIT_REFERENCE_URL, TARGET_CLASS, TEST_SET_URL, TUTORIAL_URL,
                      round_half_away, sha256_file, utc_now)
T = 32
C = 16
NCLS = 12
ACT = T * C
NLAYERS = 7
LAYER_NAMES = ["conv1", "dw1", "pw1", "dw2", "pw2", "pool", "logits"]
WEIGHT_NAMES = ["conv1_w", "dw1_w", "pw1_w", "dw2_w", "pw2_w", "fc_w"]
BIAS_NAMES = ["conv1_b", "dw1_b", "pw1_b", "dw2_b", "pw2_b", "fc_b"]
MULT_NAMES = ["conv1_m", "dw1_m", "pw1_m", "dw2_m", "pw2_m", "fc_m"]
SHIFT_NAMES = ["conv1_shift", "dw1_shift", "pw1_shift", "dw2_shift", "pw2_shift", "fc_shift"]
SCALE_NAMES = ["input", "conv1", "dw1", "pw1", "dw2", "pw2", "fc"]


def _xorshift_values(shape, limit: float, seed: int = SEED) -> np.ndarray:
    state = np.uint32(seed)
    out = np.empty(shape, dtype=np.float64)
    flat = out.reshape(-1)
    for i in range(flat.size):
        state ^= np.uint32(state << np.uint32(13))
        state ^= np.uint32(state >> np.uint32(17))
        state ^= np.uint32(state << np.uint32(5))
        u = float(state >> np.uint32(8)) / 16777216.0
        flat[i] = (2.0 * u - 1.0) * limit
    return out


def deterministic_state(ncls: int = NCLS) -> Dict[str, np.ndarray]:
    return {
        "conv1_w": _xorshift_values((C, 3, C), 0.20),
        "conv1_b": _xorshift_values((C,), 0.04, SEED + 1),
        "dw1_w": _xorshift_values((C, 3), 0.20, SEED + 2),
        "dw1_b": _xorshift_values((C,), 0.04, SEED + 3),
        "pw1_w": _xorshift_values((C, C), 0.10, SEED + 4),
        "pw1_b": _xorshift_values((C,), 0.04, SEED + 5),
        "dw2_w": _xorshift_values((C, 3), 0.20, SEED + 6),
        "dw2_b": _xorshift_values((C,), 0.04, SEED + 7),
        "pw2_w": _xorshift_values((C, C), 0.10, SEED + 8),
        "pw2_b": _xorshift_values((C,), 0.04, SEED + 9),
        "fc_w": _xorshift_values((ncls, C), 0.20, SEED + 10),
        "fc_b": _xorshift_values((ncls,), 0.04, SEED + 11),
    }


def build_torch_model(ncls: int = NCLS, pool_bins: int = 1):
    import torch
    import torch.nn as nn

    class DWBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.dw = nn.Conv1d(C, C, 3, padding=1, groups=C, bias=True)
            self.pw = nn.Conv1d(C, C, 1, bias=True)

        def forward(self, x):
            return torch.relu(self.pw(torch.relu(self.dw(x))))

    class KwsDSCnn(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv1d(C, C, 3, padding=1, bias=True)
            self.block1 = DWBlock()
            self.block2 = DWBlock()
            self.fc = nn.Linear(C * pool_bins, ncls)

        def pool_features(self, x):
            if pool_bins == 1:
                return x.mean(dim=2)
            segments = x.reshape(x.shape[0], C, pool_bins, T // pool_bins)
            return segments.mean(dim=3).transpose(1, 2).flatten(1)

        def forward(self, x):
            x = torch.relu(self.conv1(x))
            x = self.block1(x)
            x = self.block2(x)
            return self.fc(self.pool_features(x))

    return KwsDSCnn()


def state_from_torch(model) -> Dict[str, np.ndarray]:
    sd = model.state_dict()

    return {
        "conv1_w": sd["conv1.weight"].detach().cpu().numpy().astype(np.float64).transpose(0, 2, 1),
        "conv1_b": sd["conv1.bias"].detach().cpu().numpy().astype(np.float64),
        "dw1_w": sd["block1.dw.weight"].detach().cpu().numpy().astype(np.float64)[:, 0, :],
        "dw1_b": sd["block1.dw.bias"].detach().cpu().numpy().astype(np.float64),
        "pw1_w": sd["block1.pw.weight"].detach().cpu().numpy().astype(np.float64)[:, :, 0],
        "pw1_b": sd["block1.pw.bias"].detach().cpu().numpy().astype(np.float64),
        "dw2_w": sd["block2.dw.weight"].detach().cpu().numpy().astype(np.float64)[:, 0, :],
        "dw2_b": sd["block2.dw.bias"].detach().cpu().numpy().astype(np.float64),
        "pw2_w": sd["block2.pw.weight"].detach().cpu().numpy().astype(np.float64)[:, :, 0],
        "pw2_b": sd["block2.pw.bias"].detach().cpu().numpy().astype(np.float64),
        "fc_w": sd["fc.weight"].detach().cpu().numpy().astype(np.float64),
        "fc_b": sd["fc.bias"].detach().cpu().numpy().astype(np.float64),
    }


def torch_state_from_numpy(state: Dict[str, np.ndarray], ncls: int):
    import torch
    model = build_torch_model(ncls, state["fc_w"].shape[1] // C)
    mapping = {
        "conv1_w": "conv1.weight", "conv1_b": "conv1.bias",
        "dw1_w": "block1.dw.weight", "dw1_b": "block1.dw.bias",
        "pw1_w": "block1.pw.weight", "pw1_b": "block1.pw.bias",
        "dw2_w": "block2.dw.weight", "dw2_b": "block2.dw.bias",
        "pw2_w": "block2.pw.weight", "pw2_b": "block2.pw.bias",
        "fc_w": "fc.weight", "fc_b": "fc.bias",
    }
    with torch.no_grad():
        for src, dst in mapping.items():
            arr = np.asarray(state[src], dtype=np.float32)
            if src == "conv1_w":
                arr = arr.transpose(0, 2, 1)
            elif src in ("dw1_w", "dw2_w"):
                arr = arr[:, None, :]
            elif src in ("pw1_w", "pw2_w"):
                arr = arr[:, :, None]
            model.state_dict()[dst].copy_(torch.from_numpy(arr))
    return model


def load_float_model(path: str | Path, ncls: int = NCLS):
    import torch
    obj = torch.load(str(path), map_location="cpu", weights_only=True)
    model = build_torch_model(ncls, obj["fc.weight"].shape[1] // C)
    model.load_state_dict(obj)
    model.eval()
    return model


def load_float_state(path: str | Path, ncls: int = NCLS):
    return state_from_torch(load_float_model(path, ncls))


def requant_int8(acc, mult, shift: int, relu: bool = True) -> np.ndarray:
    a = np.asarray(acc, dtype=np.int64)
    m = np.asarray(mult, dtype=np.int64)
    t = (a * m + (np.int64(1) << 30)) >> 31
    if shift > 0:
        t = t + (np.int64(1) << (shift - 1))
        t = t >> shift
    if relu:
        t = np.maximum(t, 0)
    return np.clip(t, -128, 127).astype(np.int8)


def pick_multiplier(ratio: np.ndarray):
    ratio = np.asarray(ratio, dtype=np.float64)
    if np.any(ratio <= 0) or not np.all(np.isfinite(ratio)):
        raise ValueError("requant ratio must be finite and positive")
    for shift in range(31, -1, -1):
        mult = round_half_away(ratio * (2.0 ** (31 + shift)))
        if np.max(np.abs(mult)) <= 2**31 - 1:
            return shift, mult.astype(np.int64)
    raise ValueError("no Q31 multiplier fits")


def _quant_weight(w, scale=None):
    w = np.asarray(w, dtype=np.float64)
    if scale is None:
        axes = tuple(range(1, w.ndim))
        maxabs = np.max(np.abs(w), axis=axes)
        scale = np.where(maxabs > 0, maxabs / 127.0, 1.0 / 127.0)
    else:
        scale = np.asarray(scale, dtype=np.float64)
    q = np.clip(round_half_away(w / scale.reshape((-1,) + (1,) * (w.ndim - 1))), -127, 127)
    return q.astype(np.int8), scale


def _standard_acc(a, wq, kernel):
    n, t, cin = a.shape
    cout = wq.shape[0]
    out = np.zeros((n, t, cout), dtype=np.int64)
    pad = kernel // 2
    padded = np.pad(a, ((0, 0), (pad, pad), (0, 0)))
    for k in range(kernel):
        src = padded[:, k:k + t, :]
        out += np.einsum("ntc,oc->nto", src.astype(np.int64), wq[:, k, :].astype(np.int64))
    return out


def _depthwise_acc(a, wq):
    out = np.zeros_like(a, dtype=np.int64)
    padded = np.pad(a, ((0, 0), (1, 1), (0, 0)))
    for k in range(3):
        out += padded[:, k:k + a.shape[1], :].astype(np.int64) * wq[k, :][None, None, :].astype(np.int64)
    return out


def pool_int8(activations, fc_inputs):
    batch, frames, channels = activations.shape
    bins = fc_inputs // channels
    width = frames // bins
    grouped = activations.reshape(batch, bins, width, channels)
    sums = grouped.sum(axis=2, dtype=np.int64)
    return ((sums + width // 2) // width).reshape(batch, fc_inputs).astype(np.int8)


def quantize_state(state: Dict[str, np.ndarray], features: np.ndarray, *,
                   input_scale: float = INPUT_SCALE, scale_reference=None):
    if scale_reference is not None:
        input_scale = scale_reference["input_scale"]
    x = np.asarray(features, dtype=np.int8)
    if x.ndim != 3 or x.shape[1:] != (T, C):
        raise ValueError("features must be [N,32,16] int8")
    q = {"input": x, "classes": list(CLASSES), "target_class": TARGET_CLASS,
         "calibration_samples": int(x.shape[0]), "input_scale": input_scale}
    scales = {"input": input_scale}
    shifts, mults = {}, {}
    sin = input_scale
    a = x
    for name, wname, bname, kind, relu in [
        ("conv1", "conv1_w", "conv1_b", "standard", True),
        ("dw1", "dw1_w", "dw1_b", "depthwise", True),
        ("pw1", "pw1_w", "pw1_b", "pointwise", True),
        ("dw2", "dw2_w", "dw2_b", "depthwise", True),
        ("pw2", "pw2_w", "pw2_b", "pointwise", True),
    ]:
        weight_scale = None if scale_reference is None else scale_reference[name + "_weight_scale"]
        wq, sw = _quant_weight(state[wname], weight_scale)
        wq_store = wq.transpose(1, 0) if kind == "depthwise" else wq
        if kind == "depthwise":
            acc = _depthwise_acc(a, wq_store)
        elif kind == "pointwise":
            acc = _standard_acc(a, wq[:, None, :], 1)
        else:
            acc = _standard_acc(a, wq, 3)
        bq = round_half_away(np.asarray(state[bname]) / (sin * sw)).astype(np.int64)
        acc += bq.reshape((1, 1, -1))
        if scale_reference is None:
            real = acc.astype(np.float64) * sin * sw.reshape((1, 1, -1))
            sout = max(float(np.max(np.abs(real))) / 127.0, 1e-12)
        else:
            sout = scale_reference[name + "_scale"]
        shift, mult = pick_multiplier(sin * sw / sout)
        out = requant_int8(acc, mult.reshape((1, 1, -1)), shift, relu=relu)
        q[wname], q[bname], q[name + "_weight_scale"] = wq_store, bq.astype(np.int32), sw
        q[name + "_shift"], q[name + "_multiplier"] = int(shift), mult.astype(np.int32)
        q[name + "_m"] = mult.astype(np.int32)
        q[name + "_scale"], q[name] = sout, out
        scales[name], shifts[name], mults[name] = sout, int(shift), mult
        sin, a = sout, out

    pool = pool_int8(a, state["fc_w"].shape[1])
    weight_scale = None if scale_reference is None else scale_reference["fc_weight_scale"]
    wq, sw = _quant_weight(state["fc_w"], weight_scale)
    acc = pool.astype(np.int64) @ wq.astype(np.int64).T
    bq = round_half_away(np.asarray(state["fc_b"]) / (sin * sw)).astype(np.int64)
    acc += bq[None, :]
    if scale_reference is None:
        real = acc.astype(np.float64) * sin * sw[None, :]
        sout = max(float(np.max(np.abs(real))) / 127.0, 1e-12)
    else:
        sout = scale_reference["fc_scale"]
    shift, mult = pick_multiplier(sin * sw / sout)
    logits = requant_int8(acc, mult[None, :], shift, relu=False)
    q["fc_w"], q["fc_b"], q["fc_weight_scale"] = wq, bq.astype(np.int32), sw
    q["fc_shift"], q["fc_multiplier"] = int(shift), mult.astype(np.int32)
    q["fc_m"] = mult.astype(np.int32)
    q["fc_scale"], q["pool"], q["logits"] = sout, pool, logits
    scales["fc"], shifts["fc"], mults["fc"] = sout, int(shift), mult
    q["scales"], q["shifts"] = scales, shifts
    q["layer_names"] = list(LAYER_NAMES)
    q["weight_names"], q["bias_names"], q["multiplier_names"] = WEIGHT_NAMES, BIAS_NAMES, MULT_NAMES
    return q


def forward_int8(features: np.ndarray, q, want_layers: bool = True):
    a = np.asarray(features, dtype=np.int8)
    layers = {}
    for name, kind, relu in [("conv1", "standard", True), ("dw1", "depthwise", True),
                             ("pw1", "pointwise", True), ("dw2", "depthwise", True),
                             ("pw2", "pointwise", True)]:
        if kind == "depthwise":
            acc = _depthwise_acc(a, q[name + "_w"])
        elif kind == "pointwise":
            acc = _standard_acc(a, q[name + "_w"][:, None, :], 1)
        else:
            acc = _standard_acc(a, q[name + "_w"], 3)
        acc += q[name + "_b"].reshape(1, 1, -1)
        a = requant_int8(acc, q[name + "_multiplier"].reshape(1, 1, -1),
                         int(q[name + "_shift"]), relu=relu)
        layers[name] = a
    pool = pool_int8(a, q["fc_w"].shape[1])
    acc = pool.astype(np.int64) @ q["fc_w"].astype(np.int64).T + q["fc_b"][None, :]
    logits = requant_int8(acc, q["fc_multiplier"][None, :], int(q["fc_shift"]), relu=False)
    if q.get("temporal_yes") is not None:
        from kws_temporal import apply_temporal_yes

        branch = q["temporal_yes"]
        local = "phase_taps" in branch or branch.get("phone_order")
        layer = branch.get("source", "pw1") if local else "pw2"
        activation = layers[layer]
        logits = apply_temporal_yes(logits, activation, branch, TARGET_CLASS)
    layers["pool"], layers["logits"] = pool, logits
    return logits, layers


def smoke_metrics(labels: np.ndarray, logits: np.ndarray):
    labels = np.asarray(labels, dtype=np.int64)
    pred = np.asarray(logits, dtype=np.int8).argmax(axis=1)
    n = int(labels.size)
    hits = int((pred == labels).sum())
    target = labels == TARGET_CLASS
    non_target = ~target
    target_n, non_n = int(target.sum()), int(non_target.sum())
    target_hits = int((pred[target] == TARGET_CLASS).sum()) if target_n else 0
    false_triggers = int((pred[non_target] == TARGET_CLASS).sum()) if non_n else 0
    return {
        "scope": "16-clip deterministic-model functional smoke only; not trained; not a quality benchmark",
        "samples": n, "top1_hits": hits,
        "top1_small_sample": hits / n if n else None,
        "target_class": CLASSES[TARGET_CLASS], "target_samples": target_n,
        "target_hits": target_hits, "misses": target_n - target_hits,
        "miss_rate": (target_n - target_hits) / target_n if target_n else None,
        "non_target_command_samples": non_n,
        "non_target_command_false_triggers": false_triggers,
        "non_target_command_false_trigger_rate": false_triggers / non_n if non_n else None,
        "false_alarm_rate": None,
        "false_alarm_rate_reason": "no silence/background/unknown clips in the 16-WAV mini subset",
        "full_test_top1": None, "full_training_done": False, "full_evaluation_done": False,
        "predictions": pred.astype(int).tolist(),
    }


def _jsonable_quant(q):
    out = {}
    for name in WEIGHT_NAMES + BIAS_NAMES + MULT_NAMES:
        out[name] = np.asarray(q[name]).tolist()
    for name in MULT_NAMES:
        out[name.replace("_m", "_multiplier")] = np.asarray(q[name]).tolist()
    for name in SHIFT_NAMES:
        out[name] = int(q[name])
    for name in SCALE_NAMES:
        key = "input_scale" if name == "input" else name + "_scale"
        out[key] = float(q[key])
    for name in WEIGHT_NAMES:
        out[name.replace("_w", "_weight_scale")] = np.asarray(q[name.replace("_w", "_weight_scale")]).tolist()
    out.update({"classes": CLASSES, "target_class": TARGET_CLASS, "layer_names": LAYER_NAMES,
                "activation_zero_point": 0, "weight_symmetry": "symmetric [-127,127]",
                "requant": "(acc*multiplier+2^30)>>>31; add 1<<(shift-1); arithmetic >>>shift; sat8; ReLU except FC",
                "calibration_samples": int(q["calibration_samples"]),
                "input_shape": [T, C], "feature_shape": [T, C], "output_classes": NCLS})
    if "calibration" in q:
        out["calibration"] = q["calibration"]
    return out


def _c_array(name: str, values, ctype: str, per_line: int = 16) -> str:
    flat = np.asarray(values).reshape(-1)
    if ctype == "int8_t":
        vals = [str(int(v)) for v in flat]
    elif ctype == "uint8_t":
        vals = [str(int(v)) for v in flat]
    else:
        vals = [str(int(v)) for v in flat]
    lines = []
    for i in range(0, len(vals), per_line):
        lines.append("  " + ", ".join(vals[i:i + per_line]) + ",")
    return "const %s %s[%d] = {\n%s\n};\n" % (ctype, name, flat.size, "\n".join(lines))


def export_artifacts(q, features, labels, sample_manifest_path: str | Path,
                     out_dir: str | Path, weight_kind: str, *, portable: bool = False):
    fc_inputs = q["fc_w"].shape[1]
    pool_bins = fc_inputs // C
    frames_per_bin = T // pool_bins
    out = Path(out_dir)
    src_dir = out if portable else ROOT / "01_设计源码/sw" / "kws"
    artifact_root = out if portable else ROOT
    out.mkdir(parents=True, exist_ok=True)
    src_dir.mkdir(parents=True, exist_ok=True)
    features = np.asarray(features, dtype=np.int8)
    labels = np.asarray(labels, dtype=np.int64)
    logits, layers = forward_int8(features, q)
    metrics = smoke_metrics(labels, logits)
    if weight_kind == "remote-hpc-trained":
        metrics["scope"] = "16-clip functional check of the exported checkpoint"
        metrics["full_training_done"] = True
    manifest = json.loads(Path(sample_manifest_path).read_text(encoding="utf-8"))

    quant = _jsonable_quant(q)
    quant["provenance"] = {
        "dataset": DATASET_NAME, "dataset_url": DATASET_URL, "test_set_url": TEST_SET_URL,
        "mini_source_url": MINI_URL, "paper_url": PAPER_URL, "tutorial_url": TUTORIAL_URL,
        "license": LICENSE_NAME, "license_url": LICENSE_URL, "attribution": ATTRIBUTION,
        "weights": weight_kind, "seed": SEED,
        "sample_manifest": "03_实验与结果/结构化记录/kws__samples__manifest.json",
        "sample_manifest_sha256": sha256_file(sample_manifest_path),
        "split_caveat": manifest["split"],
    }
    write_json_atomic(str(out / "quant.json"), quant)

    offsets, blob = {}, bytearray()
    for name in WEIGHT_NAMES:
        data = np.asarray(q[name], dtype=np.int8).tobytes(order="C")
        offsets[name] = {"offset": len(blob), "nbytes": len(data),
                         "shape": list(np.asarray(q[name]).shape), "dtype": "int8"}
        blob.extend(data)
    (out / "weights.bin").write_bytes(blob)
    (out / "samples.bin").write_bytes(features.tobytes(order="C"))
    np.savez_compressed(out / "quantized.npz", features=features, labels=labels,
                        **{k: np.asarray(q[k]) for k in WEIGHT_NAMES + BIAS_NAMES + MULT_NAMES})
    np.savez_compressed(out / "layer_outputs.npz", labels=labels,
                        **{k: np.asarray(v, dtype=np.int8) for k, v in layers.items()})

    header = """/* Generated by tools/train_kws.py export; do not hand-edit. */
#ifndef KWS_INT8_H
#define KWS_INT8_H
#include <stdint.h>
#define KWS_T %d
#define KWS_C %d
#define KWS_ACT (KWS_T * KWS_C)
#define KWS_NCLS %d
#define KWS_NSIM %d
#define KWS_NLAYERS %d
#define KWS_TARGET_CLASS %d
#define KWS_S_CONV1 %d
#define KWS_S_DW1 %d
#define KWS_S_PW1 %d
#define KWS_S_DW2 %d
#define KWS_S_PW2 %d
#define KWS_S_FC %d
extern const int8_t kws_input[KWS_NSIM * KWS_ACT];
extern const uint8_t kws_labels[KWS_NSIM];
extern const int8_t kws_expected_logits[KWS_NSIM * KWS_NCLS];
extern const int32_t kws_expected_lsum[KWS_NSIM * KWS_NLAYERS];
extern const uint8_t kws_expected_pred[KWS_NSIM];
""" % (T, C, NCLS, len(features), NLAYERS, TARGET_CLASS,
       q["conv1_shift"], q["dw1_shift"], q["pw1_shift"], q["dw2_shift"],
       q["pw2_shift"], q["fc_shift"])
    if pool_bins != 1:
        header += "#define KWS_POOL_BINS %d\n" % pool_bins
    for n in WEIGHT_NAMES:
        header += "extern const int8_t kws_w_%s[%d];\n" % (n[:-2], np.asarray(q[n]).size)
    for n in BIAS_NAMES:
        header += "extern const int32_t kws_b_%s[%d];\n" % (n[:-2], np.asarray(q[n]).size)
    for n in MULT_NAMES:
        header += "extern const int32_t kws_m_%s[%d];\n" % (n[:-2], np.asarray(q[n]).size)
    header += "#endif\n"
    (src_dir / "kws_int8.h").write_text(header, encoding="utf-8")

    c = ["/* Generated by tools/train_kws.py export; do not hand-edit. */\n#include \"kws_int8.h\"\n"]
    c.append(_c_array("kws_input", features, "int8_t"))
    c.append(_c_array("kws_labels", labels, "uint8_t"))
    c.append(_c_array("kws_expected_logits", logits, "int8_t"))
    lsums = np.stack([layers[n].astype(np.int64).sum(axis=(1, 2)) if layers[n].ndim == 3
                      else layers[n].astype(np.int64).sum(axis=1) for n in LAYER_NAMES], axis=1)
    c.append(_c_array("kws_expected_lsum", lsums, "int32_t"))
    c.append(_c_array("kws_expected_pred", logits.argmax(axis=1), "uint8_t"))
    for n in WEIGHT_NAMES:
        c.append(_c_array("kws_w_" + n[:-2], q[n], "int8_t"))
    for n in BIAS_NAMES:
        c.append(_c_array("kws_b_" + n[:-2], q[n], "int32_t"))
    for n in MULT_NAMES:
        c.append(_c_array("kws_m_" + n[:-2], q[n], "int32_t"))
    (src_dir / "kws_int8.c").write_text("\n".join(c), encoding="utf-8")

    def layer_json(name, op, **kw):
        return dict({"name": name, "op": op}, **kw)

    layers_json = [
        layer_json("conv1", "conv1d", kind="standard", input_shape=[T, C], output_shape=[T, C],
                   kernel=3, stride=1, padding=1, input_channels=C, output_channels=C,
                   tile={"time": 1, "channel": 16, "kernel": 3},
                   weights="conv1_w", bias="conv1_b", scale="conv1_scale",
                   weight_scale="conv1_weight_scale", shift="conv1_shift",
                   multiplier="conv1_multiplier", activation="relu",
                   epv=["LVB", "VDOT8", "VREQ4", "VRELU8", "SVB"]),
        layer_json("dw1", "conv1d", kind="depthwise", input_shape=[T, C], output_shape=[T, C],
                   kernel=3, stride=1, padding=1, groups=C,
                   tile={"time": 1, "channel": 16, "kernel": 3},
                   weights="dw1_w", bias="dw1_b", scale="dw1_scale",
                   weight_scale="dw1_weight_scale", shift="dw1_shift",
                   multiplier="dw1_multiplier", activation="relu",
                   packing="stride-4 bytes; 4 independent channels per VMAC4; one-shot partial + scalar int32 add",
                   epv=["LVB", "VMAC4", "VREQ4", "VRELU8", "SVB"]),
        layer_json("pw1", "conv1d", kind="pointwise", input_shape=[T, C], output_shape=[T, C],
                   kernel=1, stride=1, padding=0,
                   tile={"time": 1, "channel": 16, "kernel": 1},
                   weights="pw1_w", bias="pw1_b", scale="pw1_scale",
                   weight_scale="pw1_weight_scale", shift="pw1_shift",
                   multiplier="pw1_multiplier", activation="relu",
                   epv=["LVB", "VDOT8", "VREQ4", "VRELU8", "SVB"]),
        layer_json("dw2", "conv1d", kind="depthwise", input_shape=[T, C], output_shape=[T, C],
                   kernel=3, stride=1, padding=1, groups=C,
                   tile={"time": 1, "channel": 16, "kernel": 3},
                   weights="dw2_w", bias="dw2_b", scale="dw2_scale",
                   weight_scale="dw2_weight_scale", shift="dw2_shift",
                   multiplier="dw2_multiplier", activation="relu",
                   packing="stride-4 bytes; 4 independent channels per VMAC4; one-shot partial + scalar int32 add",
                   epv=["LVB", "VMAC4", "VREQ4", "VRELU8", "SVB"]),
        layer_json("pw2", "conv1d", kind="pointwise", input_shape=[T, C], output_shape=[T, C],
                   kernel=1, stride=1, padding=0,
                   tile={"time": 1, "channel": 16, "kernel": 1},
                   weights="pw2_w", bias="pw2_b", scale="pw2_scale",
                   weight_scale="pw2_weight_scale", shift="pw2_shift",
                   multiplier="pw2_multiplier", activation="relu",
                   epv=["LVB", "VDOT8", "VREQ4", "VRELU8", "SVB"]),
        layer_json("pool", "global_avg_pool1d" if pool_bins == 1 else "segmented_avg_pool1d",
                   input_shape=[T, C], output_shape=[fc_inputs],
                   rounding=f"(sum+{frames_per_bin // 2})>>>{frames_per_bin.bit_length() - 1}",
                   tile={"time": frames_per_bin, "channel": C},
                   packing="stride-4 bytes; 4 independent channel sums per VMAC4",
                   epv=["LVB", "VMAC4", "SVB"]),
        layer_json("logits", "fc", input_shape=[fc_inputs], output_shape=[NCLS],
                   tile={"output_channel": 4, "input_channel": 16},
                   weights="fc_w", bias="fc_b", scale="fc_scale",
                   weight_scale="fc_weight_scale", shift="fc_shift",
                   multiplier="fc_multiplier", activation="none",
                   epv=["LVB", "VDOT8", "VREQ4", "SVB"]),
    ]
    autotile = {
        "schema": "epv32.autotile.kws.v1", "model": "deterministic/trained 1D DS-CNN",
        "layout": "time-major [T,C], C=16 signed int8 lanes", "classes": CLASSES,
        "target_class": TARGET_CLASS, "input_shape": [T, C], "output_shape": [NCLS],
        "quantization": {"activation": "per-tensor symmetric int8", "weight": "per-output-channel symmetric int8",
                         "zero_point": 0, "requant": quant["requant"]},
        "layers": layers_json,
        "abi": {"header": "01_设计源码/语音程序/kws_autotile.h", "source": "01_设计源码/语音程序/kws_runtime.c",
                "alignment_bytes": 4, "svb_tail_bytes": 16,
                "functions": ["kws_conv1d_ref", "kws_conv1d_epv", "kws_depthwise_ref",
                              "kws_depthwise_epv", "kws_avgpool_ref", "kws_avgpool_epv",
                              "kws_fc_ref", "kws_fc_epv"],
                "note": "Firmware consumes the generated static plan; external AutoTile validates this JSON and uses the same tile/ABI contract."},
        "artifacts": {"weights_bin": (out / "weights.bin").relative_to(artifact_root).as_posix(),
                      "weights_offsets": offsets,
                      "quant_json": (out / "quant.json").relative_to(artifact_root).as_posix(),
                      "samples_bin": (out / "samples.bin").relative_to(artifact_root).as_posix()},
    }
    write_json_atomic(str(out / "autotile.json"), autotile)
    write_json_atomic(str(out / "smoke_metrics.json"), metrics)

    param_count = sum(np.asarray(q[n]).size for n in WEIGHT_NAMES + BIAS_NAMES)
    model_card = {
        "schema": "epv32.kws.model_card.v1", "created_utc": utc_now(),
        "name": "EPV32 KWS 1D DS-CNN INT8", "weights": weight_kind,
        "intended_use": "offline prerecorded-command functional demonstration on EPV32 simulation",
        "out_of_scope": ["real-time microphone", "speaker verification", "full Speech Commands accuracy claim"],
        "training_done": weight_kind == "remote-hpc-trained",
        "full_evaluation_done": False,
        "dataset": {"name": DATASET_NAME, "url": DATASET_URL, "test_set_url": TEST_SET_URL,
                    "mini_sample_url": MINI_URL, "paper": PAPER_URL, "license": LICENSE_NAME,
                    "license_url": LICENSE_URL, "attribution": ATTRIBUTION,
                    "split_reference_url": SPLIT_REFERENCE_URL,
                    "canonical_split": "validation_list.txt / testing_list.txt; train is the remainder",
                    "smoke_split": manifest["split"]},
        "preprocessing": manifest["preprocessing"],
        "prerecorded_frontend": {
            "microphone": False, "host": "02_验证与工具/工具脚本/kws_replay.py", "firmware": "01_设计源码/语音程序/kws_replay.c",
            "protocol": "KWS1|u16le length|u8 label|512 int8|CRC16-CCITT",
            "feedback": "UART class/target event; optional external USB-UART DTR/RTS LED adapter",
            "on_chip_gpio_led": False,
        },
        "architecture": "Conv1d(16->16,k3) + DW/PW(16,k3/1) + DW/PW(16,k3/1) + global avg + FC(16->12)",
        "input_shape": [T, C], "classes": CLASSES, "target_class": CLASSES[TARGET_CLASS],
        "parameters": param_count, "int8_weight_bytes": len(blob),
        "quantization": {"input_scale": q["input_scale"], "activation_scales": q["scales"],
                         "shifts": {k: int(q[k]) for k in SHIFT_NAMES},
                         "weight_layout": "conv/pw/fc [OC,(K),C]; depthwise [K,C]",
                         "multiplier_location": "quant.json and " +
                         (src_dir / "kws_int8.c").relative_to(artifact_root).as_posix()},
        "smoke_metrics": metrics,
        "limitations": [
            ("Weights are deterministic and untrained."
             if weight_kind == "deterministic-xorshift32-untrained"
             else "Evaluation here uses the selected export clips."),
            "The 16 mini WAVs are not the official v0.02 split and were not used for remote training.",
            "No silence/background/unknown smoke audio: acoustic false-alarm rate is null.",
            ("Use the separate official-set evaluation for this trained checkpoint."
             if weight_kind == "remote-hpc-trained"
             else "Use the 16 clips to compare numerical outputs. Official-set accuracy requires a trained checkpoint."),
        ],
        "artifacts": {},
    }
    for p in [out / "weights.bin", out / "quant.json", out / "samples.bin",
              out / "layer_outputs.npz", out / "autotile.json",
              src_dir / "kws_int8.h", src_dir / "kws_int8.c"]:
        model_card["artifacts"][p.relative_to(artifact_root).as_posix()] = {
            "bytes": p.stat().st_size, "sha256": sha256_file(p)}
    write_json_atomic(str(out / "model_card.json"), model_card)
    return metrics, model_card


def main():
    print("kws_model is a library; use tools/train_kws.py")


if __name__ == "__main__":
    main()
