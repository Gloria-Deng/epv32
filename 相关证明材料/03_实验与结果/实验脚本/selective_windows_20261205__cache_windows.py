"""Cache 50 ms candidate-window scores and 15 ms spectral features."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from pathlib import Path
import sys

import numpy as np

REPORT = Path(__file__).resolve().parent
ROOT = REPORT.parents[2]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "02_验证与工具/flow/pynq_z2")]

from kws_data import SAMPLE_RATE, StreamingLogMel
from kws_model import forward_int8
from kws_stream import pcm_windows
from kws_suffix import FRICATION_FAST, StreamingSuffix
from train_kws import load_quant_bundle
from train_kws_acoustic import groups, recordings

STEP_MS = 50


def measure(item):
    bundle, output, wav, name = item
    destination = output / (name + ".npz")
    if destination.is_file():
        return
    model, _, _ = load_quant_bundle(bundle)
    step = SAMPLE_RATE * STEP_MS // 1000
    features = StreamingLogMel(step, True)
    suffix = StreamingSuffix(step, FRICATION_FAST)
    output_scores, output_tails, ends = [], [], []
    windows = pcm_windows(wav, STEP_MS)
    while batch := list(islice(windows, 320)):
        x = np.stack([features.features(end, pcm) for end, pcm in batch])
        logits, _ = forward_int8(x, model, want_layers=False)
        output_scores.append(logits)
        output_tails.extend(suffix.batch_features(batch))
        ends.extend(end * 1000 // SAMPLE_RATE for end, _ in batch)
    np.savez_compressed(destination, ends=np.asarray(ends), raw=np.concatenate(output_scores),
                        suffix=np.asarray(output_tails))
    print(name, len(ends), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ami","icsi","meeting-plan","bundle","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    for name in ("audio","command-train","command-dev","command-test"):
        parser.add_argument("--"+name,type=Path,nargs="+",default=[])
    parser.add_argument("--split", choices=("development","test"), required=True)
    parser.add_argument("--workers",type=int,default=5)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    tasks=[(args.bundle,args.out,wav,name) for _,wav,name in recordings(args,args.split,groups(args))]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(measure,tasks))


if __name__=="__main__":
    main()

