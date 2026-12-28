"""Compare keyword models on clean speech, mixed backgrounds and continuous audio."""

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

from kws_data import (CLASSES, CLIP_SAMPLES, SAMPLE_RATE, VALIDATION_BACKGROUND,
                      collect_split, features_from_pcm, mix_background, read_wav_pcm16)
from kws_model import forward_int8
from kws_stream_eval import score_triggers
from train_kws import confusion_counts, load_quant_bundle

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "02_验证与工具/板卡构建"))
from kws_stream import KeywordTrigger, pcm_windows


def validation_inputs(root, backgrounds):
    rows = collect_split(root, "valid")
    labels = np.array([label for _, label in rows])
    noise = {path.stem: read_wav_pcm16(path) for path in backgrounds}
    features = {name: [] for name in ("unmixed", *noise)}
    rng = {name: np.random.default_rng(20261204) for name in noise}
    for item, _ in rows:
        if isinstance(item, tuple):
            path, start = item
            waveform = noise[path.stem] if path.stem in noise else read_wav_pcm16(path)
            pcm = waveform[start:start + CLIP_SAMPLES]
        else:
            pcm = read_wav_pcm16(item)
        clean = features_from_pcm(pcm)
        features["unmixed"].append(clean)
        for name, waveform in noise.items():
            if isinstance(item, tuple):
                features[name].append(clean)
                continue
            start = rng[name].integers(len(waveform) - CLIP_SAMPLES + 1)
            features[name].append(features_from_pcm(mix_background(pcm, waveform, start, 12)))
    return {name: np.stack(samples) for name, samples in features.items()}, labels


def infer(features, weights):
    blocks = (features[start:start + 128] for start in range(0, len(features), 128))
    return np.concatenate([forward_int8(block, weights)[0] for block in blocks])


def continuous_inputs(directory, hop=None, input_ms=1000):
    manifest = json.loads((directory / "continuous_manifest.json").read_text(encoding="utf-8"))
    ends, features = zip(*((end, features_from_pcm(pcm))
                           for end, pcm in pcm_windows(directory / "continuous.wav",
                                                       hop or manifest["hop_ms"], input_ms)))
    return manifest, np.array(ends) * 1000 // SAMPLE_RATE, np.stack(features)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("speech_root", type=Path, help="Speech Commands v0.02 training archive extracted")
    parser.add_argument("--bundle", action="append", nargs=2, required=True, metavar=("NAME", "DIRECTORY"))
    parser.add_argument("--background", action="append", type=Path, help="background WAV; defaults to held-out running water")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--continuous-dir", type=Path, help="directory produced by kws_stream_eval.py prepare")
    parser.add_argument("--trigger-profile", type=Path, help="continuous keyword rules produced by kws_stream_eval.py tune")
    args = parser.parse_args()
    backgrounds = args.background or [args.speech_root / "_background_noise_" / VALIDATION_BACKGROUND]
    features, labels = validation_inputs(args.speech_root, backgrounds)
    profile = json.loads(args.trigger_profile.read_text(encoding="utf-8")) if args.trigger_profile else {}
    stream = (continuous_inputs(args.continuous_dir, profile.get("hop_ms"), profile.get("input_ms", 1000))
              if args.continuous_dir else None)
    with args.output.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(["model", "background", "actual", "correct", "total", *CLASSES])
        for name, bundle in args.bundle:
            weights, _, _ = load_quant_bundle(bundle)
            for background, samples in features.items():
                prediction = infer(samples, weights).argmax(axis=1)
                confusion = np.asarray(confusion_counts(labels, prediction))
                for word, row, correct in zip(CLASSES, confusion, confusion.diagonal(), strict=True):
                    writer.writerow([name, background, word, correct, row.sum(), *row])
                print(f"{name}, {background}: {confusion.trace()}/{len(labels)}", flush=True)
            if stream is not None:
                manifest, end_ms, windows = stream
                trigger = KeywordTrigger(**profile.get("trigger", {}))
                events = [int(end) for end, scores in zip(end_ms, infer(windows, weights).tolist(), strict=True)
                          if trigger.update(scores)]
                print(json.dumps({"model": name, **score_triggers(manifest, events)}), flush=True)


if __name__ == "__main__":
    main()
