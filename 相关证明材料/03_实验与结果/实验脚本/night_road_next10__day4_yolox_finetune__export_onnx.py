#!/usr/bin/env python3
"""Export the selected fine-tuned YOLOX checkpoint and compare it with ONNX Runtime."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(HERE))
import train_yolox as train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=HERE / "best.pt")
    parser.add_argument("--out", type=Path, default=HERE / "yolox_nano_night_finetune.onnx")
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = train.fuse_model(train.build_model())
    model.load_state_dict(checkpoint["state_dict"], assign=True)
    model.eval()
    model.head.decode_in_inference = False
    dummy = torch.zeros(1, 3, 416, 416, dtype=torch.float32)
    torch.onnx.export(
        model, dummy, str(args.out), input_names=["images"], output_names=["output"],
        opset_version=17, dynamic_axes=None, dynamo=False,
        do_constant_folding=True)
    graph = onnx.load(args.out)
    onnx.checker.check_model(graph)

    session = ort.InferenceSession(str(args.out), providers=["CPUExecutionProvider"])
    rows = [row for row in train.read_csv(train.DATA / "manifest.csv") if row["split"] == "dev"]
    rows = [row for row in rows if row["source"] == "traffic"][:5] + [row for row in rows if row["source"] == "mio"][:5]
    checks = []
    for row in rows:
        blob, _ = train.make_sample(row)
        with torch.no_grad():
            actual = model(torch.from_numpy(blob[None])).numpy()[0]
        expected = session.run(None, {"images": blob[None]})[0][0]
        actual_kind = actual[:, 5:].argmax(axis=1)
        expected_kind = expected[:, 5:].argmax(axis=1)
        actual_conf = actual[:, 4] * actual[np.arange(len(actual)), 5 + actual_kind]
        expected_conf = expected[:, 4] * expected[np.arange(len(expected)), 5 + expected_kind]
        checks.append(dict(
            source=row["source"], photo=row["photo"], max_abs_difference=float(np.max(np.abs(actual - expected))),
            class_argmax_mismatches=int(np.sum(actual_kind != expected_kind)),
            confidence_max_abs_difference=float(np.max(np.abs(actual_conf - expected_conf)))))
    result = dict(
        status="pass" if all(item["max_abs_difference"] < 1e-3 and item["class_argmax_mismatches"] == 0 for item in checks) else "fail",
        checkpoint=str(args.checkpoint), checkpoint_epoch=checkpoint.get("epoch"), output=str(args.out),
        output_sha256=hashlib.sha256(args.out.read_bytes()).hexdigest(), output_bytes=args.out.stat().st_size,
        input_shape=[1, 3, 416, 416],
        output_shape=[dim.dim_value if dim.dim_value else dim.dim_param for dim in graph.graph.output[0].type.tensor_type.shape.dim],
        checks=checks)
    (HERE / "export_verification.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["status"] != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
