"""Re-evaluate short-word timing with five offsets of the same 250 ms history."""

import argparse
import csv
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

REPORT = Path(__file__).resolve().parent
ROOT = REPORT.parents[2]
sys.path[:0] = [str(ROOT/"tools"),str(ROOT/"02_验证与工具/flow/pynq_z2")]

from kws_data import SAMPLE_RATE, TARGET_CLASS, read_wav_pcm16
from kws_stream_eval import captured_windows
from kws_suffix import apply_suffix, timed_levels
from train_kws import load_quant_bundle
from train_kws_acoustic import SHORT_MS, feature_crops, groups, integer_logits
from train_kws_phases import current_score


def scan(pcm, words, weights, profile, board):
    rule = profile["trigger"]
    weak, strong = rule["weak_margin"], rule["strong_margin"]
    lines = captured_windows(board.read_text(encoding="utf-8-sig"))
    on_board = {int(row[1]):tuple(map(int,row[6].split())) for row in lines}
    last_end = int(lines[-1][1])
    for i, word in enumerate(words):
        start, finish = word["start_ms"], word["end_ms"]
        if finish - start > SHORT_MS:
            continue
        limit = min(last_end, finish + 500)
        if i+1 < len(words):
            limit = min(limit, words[i+1]["start_ms"] + 99)
        first = max(1000, ((start+100+49)//50)*50)
        ends = np.arange(first, limit+1, 50, dtype=np.int64)
        if not len(ends):
            continue
        grid = ends % 250 == 0
        history = np.maximum(1000, ends[:, None] - np.arange(4, -1, -1) * 250)
        unique, indices = np.unique(history, return_inverse=True)
        features = feature_crops(pcm, unique * (SAMPLE_RATE//1000), "original")
        raw = integer_logits(features, weights)
        if weights.get("suffix") is not None:
            suffix = weights["suffix"]
            raw = apply_suffix(raw, timed_levels(pcm, unique, suffix["layout"]), suffix)
        for tick, index in zip(ends[grid], indices.reshape(history.shape)[grid,-1], strict=True):
            if tuple(raw[index]) != on_board[tick]:
                raise ValueError(f"{board.name} differs at {tick} ms")
        local = raw[indices].reshape(*history.shape, 12)
        last = local[:,-1].astype(np.int16)
        margin = last[:,TARGET_CLASS] - np.delete(last,TARGET_CLASS,axis=1).max(axis=1)
        score = np.stack([current_score(x,profile)[-3:] for x in local])
        confirmed = (score[:,-1]>=weak) & (score[:,-2]>=weak)
        if rule.get("confirmation_span") == 3:
            confirmed |= (score[:,-1]>=weak) & (score[:,-3]>=weak)
        ready = (score[:,-1]>=strong) | confirmed
        result = dict(word, duration_ms=finish-start, grid_windows=int(grid.sum()), fine_windows=len(ends),
                      yes_first_250=int((margin[grid]>0).any()), yes_first_50=int((margin>0).any()),
                      best_trigger_250=int(score[grid,-1].max()) if grid.any() else "",
                      best_trigger_50=int(score[:,-1].max()), trigger_candidate_250=int(ready[grid].any()),
                      trigger_candidate_50=int(ready.any()))
        yield result


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("work","out","ami","icsi","bundle"):
        cli.add_argument("--"+name,type=Path,required=True)
    cli.add_argument("--capture-tag",default="control")
    args=cli.parse_args()
    recordings=groups(SimpleNamespace(ami=args.ami,icsi=args.icsi,meeting_plan=REPORT/"meeting_plan.json"))["test"]
    weights,_,_=load_quant_bundle(args.bundle)
    profile=json.loads((args.bundle/"trigger_profile.json").read_text(encoding="utf-8"))
    records=[]
    for sequence,row in enumerate(recordings,1):
        name, mic = row["meeting"],row["microphones"][0]
        pcm=read_wav_pcm16(args.work/"audio"/f"{name}.{mic}.wav")
        cap=args.work/f"{args.capture_tag}_windows_{sequence}.txt"
        records.extend(dict(meeting=name,**x) for x in scan(pcm,row["targets"],weights,profile,cap))
    with args.out.open("w",encoding="utf-8-sig",newline="") as stream:
        table=csv.DictWriter(stream,fieldnames=list(records[0]))
        table.writeheader()
        table.writerows(records)
    keys=("grid_windows","fine_windows","yes_first_250","yes_first_50","trigger_candidate_250","trigger_candidate_50")
    print(len(records),dict(overlap=sum(x["overlaps"] for x in records),**{k:sum(x[k] for x in records) for k in keys}))


if __name__=="__main__":
    main()

