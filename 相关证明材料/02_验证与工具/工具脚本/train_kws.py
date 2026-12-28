#!/usr/bin/env python3
"""Train, quantize, export and evaluate the keyword model."""
from __future__ import annotations

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "02_验证与工具/流程脚本"))
from atomic_json import write_json_atomic
from kws_data import (CLASSES, CLIP_SAMPLES, DATASET_URL, LICENSE_NAME, LICENSE_URL, SEED, VALIDATION_BACKGROUND,
                      TARGET_CLASS, TEST_SET_URL, collect_split, fetch_samples,
                      load_samples, mix_background, read_wav_pcm16, sha256_file, utc_now,
                      features_from_pcm, features_from_wav)
from kws_model import (ACT, C, NCLS, T, build_torch_model, deterministic_state,
                       export_artifacts, forward_int8, load_float_model, load_float_state,
                       quantize_state, smoke_metrics)

DEFAULT_OUT = ROOT / "03_实验与结果/results" / "bench" / "kws"
DEFAULT_SAMPLES = DEFAULT_OUT / "samples" / "manifest.json"
MODEL_INPUT_DIVISOR = 127.0


def require_remote_hpc(args, action: str):
    if getattr(args, "local", False):
        return
    if not getattr(args, "remote_hpc", False) or not getattr(args, "hpc_job_id", "").strip():
        raise SystemExit("REMOTE-HPC-ONLY: %s requires explicit --remote-hpc --hpc-job-id; "
                         "local training/full evaluation is forbidden" % action)
    if os.environ.get("KWS_LOCAL_MACHINE") == "1":
        raise SystemExit("REMOTE-HPC-ONLY: KWS_LOCAL_MACHINE=1 refuses %s" % action)


def load_quant_bundle(out_dir: str | Path):
    out = Path(out_dir)
    quant = json.loads((out / "quant.json").read_text(encoding="utf-8"))
    with np.load(out / "quantized.npz", allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    q = dict(arrays)
    from kws_temporal import load_branch
    from kws_suffix import load_suffix

    q["temporal_yes"] = load_branch(out)
    q["suffix"] = load_suffix(out)
    q["classes"] = quant["classes"]
    q["target_class"] = quant["target_class"]
    q["calibration_samples"] = quant["calibration_samples"]
    if "calibration" in quant:
        q["calibration"] = quant["calibration"]
    for name in ["conv1", "dw1", "pw1", "dw2", "pw2", "fc"]:
        q[name + "_shift"] = quant[name + "_shift"]
        q[name + "_multiplier"] = np.asarray(quant.get(name + "_multiplier", quant[name + "_m"]), dtype=np.int32)
        q[name + "_m"] = q[name + "_multiplier"]
        q[name + "_scale"] = quant[name + "_scale"]
        q[name + "_weight_scale"] = np.asarray(quant[name + "_weight_scale"], dtype=np.float64)
    q["input_scale"] = quant["input_scale"]
    q["scales"] = {"input": quant["input_scale"]}
    q["scales"].update({n: quant[n + "_scale"] for n in ["conv1", "dw1", "pw1", "dw2", "pw2", "fc"]})
    return q, arrays["features"], arrays["labels"]


def cmd_fetch(args):
    fetch_samples(args.out)


def _calibration_features(args):
    if args.full_calibration:
        require_remote_hpc(args, "full calibration")
        rows = collect_split(args.data_root, "train")
        if len(rows) < args.max_calibration:
            raise SystemExit("not enough calibration rows")
        idx = np.linspace(0, len(rows) - 1, args.max_calibration, dtype=np.int64)
        feats = []
        for i in idx:
            item = rows[int(i)]
            if isinstance(item[0], tuple):
                p, start = item[0]
                pcm = read_wav_pcm16(p)[start:start + 16000]
                feats.append(features_from_pcm(pcm))
            else:
                feats.append(features_from_wav(item[0]))
        return np.stack(feats)
    x, _, _, _ = load_samples(args.samples)
    if len(x) > 32:
        raise SystemExit("local calibration is limited to 32 clips")
    return x


def cmd_quantize(args):
    if args.deterministic == bool(args.state):
        raise SystemExit("choose exactly one of --deterministic or --state")
    x = _calibration_features(args)
    state = deterministic_state() if args.deterministic else load_float_state(args.state)
    q = (quantize_state(state, x) if args.deterministic else
         quantize_state(state, x, input_scale=1.0 / MODEL_INPUT_DIVISOR))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)


    xs, labels, _, _ = load_samples(args.samples)
    x_export = xs if args.full_calibration else x
    weights = "deterministic-xorshift32-untrained" if args.deterministic else "checkpoint"
    if args.full_calibration and not (args.deterministic or args.local):
        weights = "remote-hpc-trained"
    write_quant_bundle(out, q, x_export, labels, weights)
    print("KWS_QUANTIZE_OK calibration=%d weights=%s" % (len(x), weights))


def write_quant_bundle(out, q, features, labels, weights):
    out.mkdir(parents=True, exist_ok=True)
    array_names = ["conv1_w", "dw1_w", "pw1_w", "dw2_w", "pw2_w", "fc_w",
                   "conv1_b", "dw1_b", "pw1_b", "dw2_b", "pw2_b", "fc_b",
                   "conv1_m", "dw1_m", "pw1_m", "dw2_m", "pw2_m", "fc_m"]
    np.savez_compressed(out / "quantized.npz", features=features, labels=labels,
                        **{k: np.asarray(q[k]) for k in array_names})
    quant = {
        "classes": CLASSES, "target_class": TARGET_CLASS, "input_scale": q["input_scale"],
        "calibration_samples": int(q["calibration_samples"]), "layer_names": q["layer_names"],
        "requant": "(acc*multiplier+2^30)>>>31; add 1<<(shift-1); arithmetic >>>shift; sat8; ReLU except FC",
        "weights": weights,
        "created_utc": utc_now(),
    }
    for name in ["conv1", "dw1", "pw1", "dw2", "pw2", "fc"]:
        quant[name + "_shift"] = int(q[name + "_shift"])
        quant[name + "_scale"] = float(q[name + "_scale"])
        quant[name + "_weight_scale"] = np.asarray(q[name + "_weight_scale"]).tolist()
        for suffix in ["w", "b", "m"]:
            quant[name + "_" + suffix] = np.asarray(q[name + "_" + suffix]).tolist()
    write_json_atomic(str(out / "quant.json"), quant)


def cmd_export(args):
    q, x, labels = load_quant_bundle(args.bundle)
    metadata = json.loads((Path(args.bundle) / "quant.json").read_text(encoding="utf-8"))
    out = Path(args.out).resolve() if args.out else DEFAULT_OUT
    metrics, card = export_artifacts(q, x, labels, args.samples, out, metadata["weights"],
                                    portable=args.out is not None)
    header = out / "kws_temporal_model.h"
    if q["temporal_yes"] is not None:
        from kws_temporal import export_branch

        export_branch(q["temporal_yes"], header)
    else:
        header.unlink(missing_ok=True)
    header = out / "kws_suffix_model.h"
    if q["suffix"] is not None:
        from kws_suffix import export_suffix

        export_suffix(q["suffix"], header)
    else:
        header.unlink(missing_ok=True)
    print("KWS_EXPORT_OK top1_small=%s/%s weights=%d" %
          (metrics["top1_hits"], metrics["samples"], card["int8_weight_bytes"]))


def cmd_demo(args):
    fetch_samples(DEFAULT_OUT / "samples")
    state = deterministic_state()
    x, labels, _, _ = load_samples(DEFAULT_SAMPLES)
    q = quantize_state(state, x)
    metrics, card = export_artifacts(q, x, labels, DEFAULT_SAMPLES, DEFAULT_OUT,
                                    "deterministic-xorshift32-untrained")
    print("KWS_DEMO_EXPORT_OK samples=%d top1=%d/%d miss=%d/%d command_false=%d/%d" %
          (metrics["samples"], metrics["top1_hits"], metrics["samples"],
           metrics["misses"], metrics["target_samples"],
           metrics["non_target_command_false_triggers"], metrics["non_target_command_samples"]))


class SpeechCommandsDataset:
    def __init__(self, rows, backgrounds=(), seed=SEED):
        self.rows = rows
        self.backgrounds = backgrounds
        self.seed = seed

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        import torch
        item, label = self.rows[i]
        if isinstance(item, tuple):
            p, start = item
            feat = features_from_pcm(read_wav_pcm16(p)[start:start + CLIP_SAMPLES])
        elif self.backgrounds:
            pcm = read_wav_pcm16(item)
            rng = np.random.default_rng(self.seed + i)
            if rng.random() < 0.5:
                noise = self.backgrounds[rng.integers(len(self.backgrounds))]
                start = rng.integers(len(noise) - CLIP_SAMPLES + 1)
                pcm = mix_background(pcm, noise, start, rng.uniform(8, 20))
            feat = features_from_pcm(pcm)
        else:
            feat = features_from_wav(item)
        return torch.from_numpy(feat.T.astype(np.float32) / MODEL_INPUT_DIVISOR), int(label)


def cmd_train(args):
    require_remote_hpc(args, "training")
    import torch
    import torch.nn.functional as F
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.threads:
        torch.set_num_threads(args.threads)
    train_rows = collect_split(args.data_root, "train")
    val_rows = collect_split(args.data_root, "valid")
    if not train_rows or not val_rows:
        raise SystemExit("official train/validation split is empty")
    backgrounds = []
    if args.mix_background:
        noise_dir = Path(args.data_root) / "_background_noise_"
        backgrounds = [read_wav_pcm16(path) for path in sorted(noise_dir.glob("*.wav"))
                       if path.name != VALIDATION_BACKGROUND]
    train_ds = SpeechCommandsDataset(train_rows, backgrounds, args.seed)
    val_ds = SpeechCommandsDataset(val_rows)
    if args.cache_features:
        def load_features(dataset):
            loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size,
                                                 shuffle=False, num_workers=args.workers)
            features = torch.empty((len(dataset), C, T), dtype=torch.float32)
            labels = torch.empty(len(dataset), dtype=torch.long)
            start = 0
            for x, y in loader:
                end = start + len(y)
                features[start:end] = x
                labels[start:end] = y
                start = end
            return torch.utils.data.TensorDataset(features, labels)

        train_ds = load_features(train_ds)
        val_ds = load_features(val_ds)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    workers = 0 if args.cache_features else args.workers
    order = torch.Generator().manual_seed(args.seed) if args.initialize else None
    train_dl = torch.utils.data.DataLoader(train_ds, batch_size=args.batch_size,
                                           shuffle=True, num_workers=workers, generator=order)
    val_dl = torch.utils.data.DataLoader(val_ds, batch_size=args.batch_size,
                                         shuffle=False, num_workers=workers)
    model = build_torch_model(pool_bins=args.pool_bins)
    if args.initialize:
        initial = load_float_model(args.initialize).state_dict()
        if args.pool_bins == 2 and initial["fc.weight"].shape[1] == C:
            initial["fc.weight"] = initial["fc.weight"].repeat(1, 2) / 2
        model.load_state_dict(initial)
    model = model.to(device)
    train_counts = np.bincount([label for _, label in train_rows], minlength=NCLS)
    val_counts = np.bincount([label for _, label in val_rows], minlength=NCLS)
    class_weights = (torch.as_tensor(1.0 / train_counts.clip(min=1), dtype=torch.float32, device=device)
                     if args.balance_classes else None)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    best, history = -1.0, []
    best_epoch = None
    for ep in range(args.epochs):
        model.train()
        total = 0.0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x), y, weight=class_weights)
            loss.backward()
            opt.step()
            total += float(loss) * len(y)
        sch.step()
        model.eval()
        good = np.zeros(NCLS, dtype=np.int64)
        with torch.no_grad():
            for x, y in val_dl:
                correct = model(x.to(device)).argmax(1).cpu() == y
                good += np.bincount(y[correct].numpy(), minlength=NCLS)
        val_acc = float(good.sum() / len(val_ds))
        present = val_counts > 0
        macro = float((good[present] / val_counts[present]).mean())
        mean_loss = total / len(train_ds)
        history.append({"epoch": ep + 1, "train_loss": mean_loss, "val_top1": val_acc,
                        "val_macro_recall": macro})
        print("HPC_EPOCH %d loss=%.5f val_top1=%.6f val_macro_recall=%.6f"
              % (ep + 1, mean_loss, val_acc, macro), flush=True)
        score = macro if args.balance_classes else val_acc
        if score > best:
            best, best_epoch = score, history[-1]
            torch.save(model.state_dict(), args.state_out)
    metrics = {
        "created_utc": utc_now(), "hpc_job_id": args.hpc_job_id, "seed": args.seed,
        "dataset_url": DATASET_URL, "test_set_url": TEST_SET_URL,
        "license": LICENSE_NAME, "license_url": LICENSE_URL,
        "train_samples": len(train_ds), "validation_samples": len(val_ds),
        "epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr,
        "pool_bins": args.pool_bins, "initialized_from_checkpoint": bool(args.initialize),
        "device": device.type, "cached_features": args.cache_features, "mixed_background": args.mix_background,
        "best_validation_top1": best_epoch["val_top1"],
        "validation_macro_recall": best_epoch["val_macro_recall"],
        "selection_metric": "macro_recall" if args.balance_classes else "top1",
        "class_balanced_loss": args.balance_classes, "train_by_class": train_counts.tolist(),
        "history": history,
        "state_path": str(Path(args.state_out).resolve()),
        "state_sha256": sha256_file(args.state_out),
        "test_top1": None, "note": "testing_list/test archive not used for training or model selection",
    }
    write_json_atomic(args.metrics_out, metrics)
    print("KWS_HPC_TRAIN_OK best_val_top1=%.6f val_macro_recall=%.6f"
          % (best_epoch["val_top1"], best_epoch["val_macro_recall"]))


def confusion_counts(labels, predictions):
    counts = np.zeros((len(CLASSES), len(CLASSES)), dtype=np.int64)
    np.add.at(counts, (labels, predictions), 1)
    return counts.tolist()


def cmd_eval(args):
    if not args.smoke:
        require_remote_hpc(args, "full official-test evaluation")
    import torch
    if args.smoke:
        x, labels, _, _ = load_samples(args.samples)
        model = load_float_model(args.state)
        with torch.no_grad():
            model_input = x.transpose(0, 2, 1).astype(np.float32) / MODEL_INPUT_DIVISOR
            logits = model(torch.from_numpy(model_input)).numpy()
        metrics = smoke_metrics(labels, logits)
        metrics["evaluation"] = "float smoke only"
    else:
        rows = collect_split(args.data_root, "test", args.test_root)
        if not rows:
            raise SystemExit("official test split is empty")
        ds = SpeechCommandsDataset(rows)
        dl = torch.utils.data.DataLoader(ds, batch_size=args.batch_size, shuffle=False)
        model = load_float_model(args.state)
        good = n = 0
        preds, labs = [], []
        with torch.no_grad():
            for x, y in dl:
                p = model(x).argmax(1)
                good += int((p == y).sum())
                n += len(y)
                preds.extend(p.tolist())
                labs.extend(y.tolist())
        preds, labs = np.asarray(preds), np.asarray(labs)
        target = labs == TARGET_CLASS
        neg = ~target
        metrics = {
            "created_utc": utc_now(), "hpc_job_id": args.hpc_job_id,
            "evaluation": ("official Speech Commands test archive" if args.test_root
                           else "official Speech Commands testing_list.txt") + ", float model",
            "samples": n, "top1_hits": good, "top1": good / n,
            "target_samples": int(target.sum()),
            "misses": int((preds[target] != TARGET_CLASS).sum()),
            "miss_rate": float((preds[target] != TARGET_CLASS).mean()) if target.any() else None,
            "non_target_samples": int(neg.sum()),
            "false_alarms": int((preds[neg] == TARGET_CLASS).sum()),
            "false_alarm_rate": float((preds[neg] == TARGET_CLASS).mean()) if neg.any() else None,
            "full_training_done": True, "full_evaluation_done": True,
            "predictions": preds.tolist(), "labels": labs.tolist(),
            "classes": CLASSES, "confusion_rows_true_columns_pred": confusion_counts(labs, preds),
        }
        if args.bundle:
            q, _, _ = load_quant_bundle(args.bundle)
            ipreds = []
            for start in range(0, len(rows), args.batch_size):
                feats = []
                for item, _ in rows[start:start + args.batch_size]:
                    if isinstance(item, tuple):
                        p, off = item
                        feats.append(features_from_pcm(read_wav_pcm16(p)[off:off + 16000]))
                    else:
                        feats.append(features_from_wav(item))
                ilogits, _ = forward_int8(np.stack(feats), q)
                ipreds.extend(ilogits.argmax(axis=1).tolist())
            ipreds = np.asarray(ipreds, dtype=np.int64)
            igood = int((ipreds == labs).sum())
            imiss = int((ipreds[target] != TARGET_CLASS).sum())
            ifalse = int((ipreds[neg] == TARGET_CLASS).sum())
            metrics["int8"] = {
                "top1_hits": igood, "top1": igood / n,
                "misses": imiss, "miss_rate": float(imiss / target.sum()) if target.any() else None,
                "false_alarms": ifalse,
                "false_alarm_rate": float(ifalse / neg.sum()) if neg.any() else None,
                "predictions": ipreds.tolist(),
                "confusion_rows_true_columns_pred": confusion_counts(labs, ipreds),
            }
            metrics["top1_int8"] = metrics["int8"]["top1"]
            metrics["quantization_loss_pt"] = (metrics["int8"]["top1"] - metrics["top1"]) * 100.0
    write_json_atomic(args.out, metrics)
    print("KWS_EVAL_OK samples=%d top1=%s" % (metrics["samples"], metrics.get("top1_small_sample", metrics.get("top1"))))


def cmd_selftest(args):
    x = np.zeros((2, T, C), dtype=np.int8)
    x[0, :, 0] = np.arange(T) - 16
    q = quantize_state(deterministic_state(), x)
    logits, layers = forward_int8(x, q)
    assert logits.shape == (2, NCLS)
    assert set(layers) == {"conv1", "dw1", "pw1", "dw2", "pw2", "pool", "logits"}
    m = smoke_metrics(np.asarray([TARGET_CLASS, 0]), logits)
    assert m["samples"] == 2 and m["target_samples"] == 1
    print("KWS_MODEL_SELFTEST_OK checks=3")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("fetch-samples")
    p.add_argument("--out", default=str(DEFAULT_OUT / "samples"))
    p.set_defaults(fn=cmd_fetch)
    p = sub.add_parser("demo")
    p.set_defaults(fn=cmd_demo)
    p = sub.add_parser("quantize")
    p.add_argument("--deterministic", action="store_true")
    p.add_argument("--state")
    p.add_argument("--samples", default=str(DEFAULT_SAMPLES))
    p.add_argument("--out", default=str(DEFAULT_OUT))
    p.add_argument("--full-calibration", action="store_true")
    p.add_argument("--data-root")
    p.add_argument("--max-calibration", type=int, default=2048)
    p.add_argument("--remote-hpc", action="store_true")
    p.add_argument("--hpc-job-id", default="")
    p.add_argument("--local", action="store_true", help="calibrate using the local training split")
    p.set_defaults(fn=cmd_quantize)
    p = sub.add_parser("export")
    p.add_argument("--bundle", default=str(DEFAULT_OUT))
    p.add_argument("--samples", default=str(DEFAULT_SAMPLES))
    p.add_argument("--out", help="export weights and firmware source files into this directory")
    p.set_defaults(fn=cmd_export)
    p = sub.add_parser("train")
    p.add_argument("--data-root", required=True)
    p.add_argument("--state-out", default=str(DEFAULT_OUT / "kws_float_state.pt"))
    p.add_argument("--metrics-out", default=str(DEFAULT_OUT / "train_metrics.json"))
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--pool-bins", type=int, choices=(1, 2), default=1,
                   help="split the final temporal average into this many segments")
    p.add_argument("--initialize", type=Path, help="start from an existing floating-point checkpoint")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--threads", type=int, help="CPU threads used by PyTorch")
    p.add_argument("--cache-features", action="store_true", help="Compute audio features once for all epochs")
    p.add_argument("--mix-background", action="store_true", help="mix training-only noise into half the speech clips")
    p.add_argument("--balance-classes", action="store_true",
                   help="Weight loss by class frequency and select on validation macro recall")
    p.add_argument("--remote-hpc", action="store_true")
    p.add_argument("--hpc-job-id", default="")
    p.add_argument("--local", action="store_true", help="train on this computer")
    p.set_defaults(fn=cmd_train)
    p = sub.add_parser("eval")
    p.add_argument("--state", required=True)
    p.add_argument("--samples", default=str(DEFAULT_SAMPLES))
    p.add_argument("--data-root")
    p.add_argument("--test-root")
    p.add_argument("--bundle", help="optional exported INT8 bundle for full int8 evaluation")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--out", default=str(DEFAULT_OUT / "eval_metrics.json"))
    p.add_argument("--remote-hpc", action="store_true")
    p.add_argument("--hpc-job-id", default="")
    p.add_argument("--local", action="store_true", help="evaluate the official test split on this computer")
    p.set_defaults(fn=cmd_eval)
    p = sub.add_parser("selftest")
    p.set_defaults(fn=cmd_selftest)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
