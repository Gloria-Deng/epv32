"""Have EPV32 score only the extra windows requested by the selected policy."""

import argparse
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np

REPORT = Path(__file__).resolve().parent
ROOT = REPORT.parents[2]
sys.path[:0] = [str(ROOT/"tools"), str(ROOT/"02_验证与工具/flow/pynq_z2")]

from eval_cifar_board import Board
from kws_data import SAMPLE_RATE, TARGET_CLASS, read_wav_pcm16
from kws_stream_eval import captured_windows
from kws_suffix import apply_suffix, load_suffix, timed_levels
from train_kws_acoustic import feature_crops, groups, recordings
from train_kws_phases import current_score
from select_windows import PHASES, prepare, proposed, summarize
from train_kws_temporal import write_data


def requests(coarse_ends, coarse, triggers, profile, config):
    score = current_score(coarse,profile)
    margin = coarse[:,TARGET_CLASS] - np.delete(coarse,TARGET_CLASS,axis=1).max(axis=1)
    evidence = np.maximum(score,np.r_[score[0],score[:-1]])
    class_margin = np.maximum(margin,np.r_[margin[0],margin[:-1]])
    elapsed = coarse_ends - np.r_[-100000,triggers][np.searchsorted(triggers,coarse_ends,side="right")]
    wait = profile["hop_ms"]*profile["trigger"]["holdoff_windows"]
    selected = ((evidence >= config["coarse_score"]) & (class_margin >= config["coarse_margin"])
                & (elapsed >= wait))
    if config["verify_weak"]:
        fired = np.searchsorted(coarse_ends,triggers)
        selected[fired] |= score[fired] < profile["trigger"]["strong_margin"]
    selected[0] = False
    current = np.flatnonzero(selected)[:,None]*PHASES - np.arange(PHASES-1,0,-1)
    history = np.maximum(current[:,:,None] % PHASES,
                         current[:,:,None] - PHASES*np.arange(5))
    return np.unique(history), int(selected.sum())


def classify(board, pcm, ends, expect, suffix, out):
    cycles = 0
    results = []
    for batch in np.array_split(np.arange(len(ends)), (len(ends)+63)//64):
        positions = ends[batch]
        frames = feature_crops(pcm, positions * SAMPLE_RATE//1000, "original")
        spectral = timed_levels(pcm,positions,suffix["layout"])
        signals = [x.tobytes()+y.tobytes() for x,y in zip(frames,spectral,strict=True)]
        replies = board.run_keywords(signals)
        for i, (item, _) in enumerate(replies):
            if item.get("error"):
                raise RuntimeError(item["error"])
            observed = item["scores"]
            reference = expect[batch[i]].tolist()
            if observed != reference:
                raise ValueError(f"Additional window {positions[i]} ms: {observed} differs from {reference}")
            cycles += item["cycles"]
            results.append(observed)
            out.writerow([int(positions[i]),item["cycles"],item["keyword_id"]," ".join(map(str,observed))])
    return np.asarray(results,dtype=np.int16),cycles


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("ami","icsi","meeting-plan","work","bundle","selection","overlay","out"):
        parser.add_argument("--"+name, type=Path, required=True)
    for name in ("audio","command-train","command-dev","command-test"):
        parser.add_argument("--"+name, nargs="+", type=Path, default=[])
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    bundle,suffix=args.bundle,load_suffix(args.bundle)
    profile=json.loads((bundle/"trigger_profile.json").read_text(encoding="utf-8"))
    settings=json.loads(args.selection.read_text(encoding="utf-8-sig"))["settings"]
    cases=list(recordings(args,"test",groups(args)))
    board=Board(os.environ.get("EPV32_DEMO_HOST","192.168.2.99"),
                os.environ.get("EPV32_DEMO_USER","xilinx"),os.environ.pop("EPV32_DEMO_PASSWORD"),
                live_image_clock=30,live_image_folder="epv32-shared",overlay_dir=args.overlay,
                shared=True,event_firmware=args.overlay/"kws_events.bin")
    records, work = [], []
    try:
        ready=board.run()
        selected=board.select_model("kws_events")
        if selected.get("event_profile") != profile:
            raise ValueError("The loaded firmware uses another continuous speech profile")
        print("EPV32 clock MHz",ready["clock_mhz"],flush=True)
        for fileno,(row,wav,name) in enumerate(cases,1):
            actual=captured_windows((args.work/f"coarse_windows_{fileno}.txt").read_text(encoding="utf-8-sig"))
            coarse_ends=np.asarray([int(v[1]) for v in actual])
            prior=np.asarray([int(v[1]) for v in actual if v[5]=="1"],dtype=np.int64)
            coarse=np.asarray([v[6].split() for v in actual],dtype=np.int16)
            with np.load(args.work/"cache"/(name+".npz")) as saved:
                ends,raw,aux=saved["ends"],saved["raw"],saved["suffix"]
            expected=apply_suffix(raw,aux,suffix)
            if not np.array_equal(ends[::PHASES],coarse_ends) or not np.array_equal(expected[::PHASES],coarse):
                raise ValueError(f"{name}: board coarse results differ from uninterrupted CPU replay")
            index,checks=requests(coarse_ends,coarse,prior,profile,settings)
            sparse=np.zeros_like(expected)
            sparse[::PHASES]=coarse
            cycles=0
            if len(index):
                pcm=read_wav_pcm16(wav)
                with (args.out/f"{name}_extra.csv").open("w",encoding="utf-8",newline="") as file:
                    table=csv.writer(file)
                    table.writerow(("end_ms","cycles","word_request","scores"))
                    sparse[index],cycles=classify(board,pcm,ends[index],expected[index],suffix,table)
            record=prepare(row,ends,raw,aux,suffix,profile,classified=sparse)
            observed,_=proposed(record,settings)
            comparison,_=proposed(prepare(row,ends,raw,aux,suffix,profile),settings)
            if not np.array_equal(observed,comparison) or not np.array_equal(prior,record["reference"]):
                raise ValueError(f"{name}: sparse and complete comparisons differ")
            records.append(record)
            work.append(dict(recording=name,coarse_windows=len(coarse_ends),extra_windows=len(index),
                             extra_cycles=int(cycles),coarse_cycles=sum(int(line[2]) for line in actual),
                             selected_intervals=checks,trigger_times=observed.tolist()))
            print(work[-1],flush=True)
    finally:
        board.close()
    write_data(args.out/"board_work.json",work)
    write_data(args.out/"board_selective.json",summarize(records,settings))


if __name__=="__main__":
    main()

