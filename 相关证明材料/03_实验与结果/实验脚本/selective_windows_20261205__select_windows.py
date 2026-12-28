"""Select when to check nearby 50 ms endpoints while keeping 250 ms confirmation."""

import argparse
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

REPORT = Path(__file__).resolve().parent
ROOT = REPORT.parents[2]
sys.path[:0] = [str(ROOT/"tools"), str(ROOT/"02_验证与工具/flow/pynq_z2")]

from kws_conversation import score_recording
from kws_data import TARGET_CLASS
from kws_stream_eval import score_triggers
from kws_suffix import apply_suffix, load_suffix, suffix_score
from train_kws_acoustic import SHORT_MS, groups, mixed_hits, recordings
from train_kws_crossroom import counts, intervals
from train_kws_phases import current_score
from train_kws_temporal import write_data
from train_kws_trigger import events_at

PHASES = 5


def phase_scores(logits, profile):
    score = np.empty(len(logits), dtype=np.int32)
    for phase in range(PHASES):
        score[phase::PHASES] = current_score(logits[phase::PHASES], profile)
    return score


def prepare(row, ends, raw, suffix, suffix_model, profile, *, classified=None):
    logits = classified
    if logits is None:
        logits = apply_suffix(raw, suffix, suffix_model) if suffix_model is not None else raw
    yes = logits[:, TARGET_CLASS].astype(np.int16)
    margin = yes - np.delete(logits, TARGET_CLASS, axis=1).max(axis=1)
    score = phase_scores(logits, profile)
    rule = profile["trigger"]
    coarse_ends = ends[::PHASES]
    coarse_ct = len(coarse_ends)
    coarse_score = score[::PHASES]
    coarse_margin = margin[::PHASES]
    spans = intervals(row, ends)
    first, last = spans[:2]
    mask = np.asarray([word["end_ms"]-word["start_ms"] <= SHORT_MS for word in row.get("targets", [])])
    short_spans = (first[mask], last[mask]) if "targets" in row else (np.array([],dtype=int),)*2
    reference = np.asarray(events_at(coarse_ends, coarse_score, rule), dtype=np.int64)
    fired = np.searchsorted(coarse_ends, reference)

    # Each additional check uses the same offset in previous 250 ms intervals.
    weak = score >= rule["weak_margin"]
    confirmed = np.zeros(len(score),dtype=bool)
    confirmed[PHASES:] = weak[PHASES:] & weak[:-PHASES]
    if rule.get("confirmation_span") == 3:
        confirmed[2*PHASES:] |= weak[2*PHASES:] & weak[:-2*PHASES]
    ready = (score >= rule["strong_margin"]) | confirmed
    index = np.arange(len(ends))
    epoch = (index + PHASES-1) // PHASES
    eligible = ready & (index % PHASES != 0) & (epoch < coarse_ct)
    fine = index[eligible]

    # At the coarse time only the four off-grid windows since the previous
    # result are available. Later windows cannot validate the current event.
    adjacent_score = np.full(coarse_ct, -1024, dtype=np.int32)
    other = (index % PHASES != 0) & (epoch < coarse_ct) & (margin >= 0)
    np.maximum.at(adjacent_score, epoch[other], score[other])
    coarse_evidence = np.maximum(coarse_score, np.r_[coarse_score[0], coarse_score[:-1]])
    coarse_class = np.maximum(coarse_margin, np.r_[coarse_margin[0], coarse_margin[:-1]])
    earlier = np.searchsorted(reference, coarse_ends, side="right") - 1
    age = coarse_ends - np.r_[-100000, reference][earlier+1]
    allowed = age >= profile["hop_ms"] * rule["holdoff_windows"]
    peaks = suffix_score(suffix, suffix_model["weights"], suffix_model["bias"], suffix_model["shift"])
    looks_like_yes = (margin >= 0) & (score >= rule["weak_margin"] - 12)
    support = (looks_like_yes.astype(np.int8)
               + np.r_[False, looks_like_yes[:-1] & (epoch[:-1] == epoch[1:])]
               + np.r_[looks_like_yes[1:] & (epoch[1:] == epoch[:-1]), False])
    next_fired = np.r_[False, np.isin(np.arange(1, coarse_ct), fired), True]
    return dict(row=row, ends=ends, coarse=coarse_ends, fired=fired, reference=reference,
                coarse_score=coarse_score, coarse_evidence=coarse_evidence, coarse_class=coarse_class,
                adjacent_score=adjacent_score, fine=fine, fine_epoch=epoch[fine], fine_margin=margin[fine],
                fine_score=score[fine], fine_support=support[fine], tail_strength=peaks[fine],
                confirmed=confirmed[fine], spans=spans,
                short_spans=short_spans, allowed=allowed, next_fired=next_fired[1:],
                wait=profile["hop_ms"] * rule["holdoff_windows"], weak=rule["weak_margin"], strong=rule["strong_margin"])


def candidate_epochs(record, config):
    select = ((record["coarse_evidence"] >= config["coarse_score"])
              & (record["coarse_class"] >= config["coarse_margin"]))
    epochs = record["fine_epoch"]
    fine = (select[epochs] & (record["fine_margin"] >= config["fine_margin"])
            & (record["fine_score"] >= config["fine_score"])
            & (record["tail_strength"] >= config["tail_floor"])
            & (record["fine_support"] >= config["fine_support"])
            & record["allowed"][epochs])
    if config.get("require_confirmation"):
        fine &= record["confirmed"]
    return np.unique(epochs[fine]), select


def proposed(record, config, *, work=False):
    if config is None:
        return record["reference"], 0
    if "agreement" in config:
        one, one_select = candidate_epochs(record,config["agreement"][0])
        two, two_select = candidate_epochs(record,config["agreement"][1])
        chosen = np.intersect1d(one,two,assume_unique=True)
        select = one_select & two_select
    else:
        chosen, select = candidate_epochs(record,config)
    if config["check_next"]:
        chosen = chosen[~record["next_fired"][chosen]] + 1
    supplemental = record["coarse"][chosen]
    indices = record["fired"]
    if config["verify_weak"]:
        select[indices] |= record["coarse_score"][indices] < record["strong"]
        keep = ((record["coarse_score"][indices] >= record["strong"])
                | (record["adjacent_score"][indices] >= record["weak"]))
        indices = indices[keep]
    ordered = np.sort(np.r_[record["coarse"][indices], supplemental])
    next_allowed = 0
    actual = []
    for time in ordered:
        if time >= next_allowed:
            actual.append(time)
            next_allowed = time + record["wait"]
    return np.asarray(actual,dtype=np.int64), int(select.sum()) if work else 0


def short_count(events, spans):
    first, last = spans
    return int((np.r_[events,np.inf][np.searchsorted(events,first)] <= last).sum())


def run_stats(records, config):
    by_room = {}
    commands = []
    details = []
    checks = 0
    for record in records:
        row = record["row"]
        events, cost = proposed(record,config,work=True)
        checks += cost
        values = counts(events, record["spans"])
        if "room" in row:
            totals = by_room.setdefault(row["room"], np.zeros(3,dtype=int))
            totals[:] += [values[0], short_count(events,record["short_spans"]), values[1]]
        else:
            commands.append(values)
        details.append((record,events,cost))
    return by_room, np.asarray(commands,dtype=int), checks, details


def search(records,high_confidence=False,confirmed_only=False):
    base_room, base_command, _, _ = run_stats(records,None)
    if confirmed_only:
        points = product((8,20,32,44),(-6,-2,0),(0,3,6,9),(56,64,72,80),(0,2,4,6),(2,3),
                         (False,True),(False,))
    elif high_confidence:
        points = product((20,44),(-6,0,2),(4,7,10),(72,80,88,96),(0,2,4,6),(1,2),
                         (False,True),(False,))
    else:
        points = product((8,20,32,44),(-6,-2,0,2),(0,2,4,6),(56,64,72),(-128,-2,0,2),(1,2),
                         (False,True),(False,True))
    profiles = [dict(coarse_score=coarse,coarse_margin=coarse_margin,fine_margin=fine_margin,
                     fine_score=fine_score,tail_floor=tail_floor,fine_support=support,
                     verify_weak=veto,check_next=delay,require_confirmation=confirmed_only)
                for coarse,coarse_margin,fine_margin,fine_score,tail_floor,support,veto,delay in points]
    best = None
    for config in profiles:
        room, commands, checks, _ = run_stats(records,config)
        room_delta = np.asarray([room[name]-base_room[name] for name in sorted(room)])
        command_delta = commands-base_command
        penalty = (2*command_delta[:,1].clip(0).sum()+5*command_delta[:,2].clip(0).sum()
                   +(-command_delta[:,(0,3)]).clip(0).sum())
        false_extra = room_delta[:,2].clip(0).sum()
        rank = (-int(penalty),-int(false_extra),int(room_delta[:,1].sum()),int(room_delta[:,0].sum()),
                int(command_delta[:,0].sum()),-int(room_delta[:,2].sum()),-checks)
        if best is None or rank > best[0]:
            best = rank, config
            print(config, rank, "room changes", room_delta.tolist(), "command changes", command_delta.tolist(),flush=True)
    return best


def summarize(records, config):
    _, _, checks, details = run_stats(records,config)
    meeting, command = [], []
    for record, events, cost in details:
        row = record["row"]
        if "targets" in row:
            scored = score_recording(row,record["ends"],events.tolist())
            short = [word for word in scored["words"] if word["end_ms"]-word["start_ms"]<=SHORT_MS]
            meeting.append({**scored,"room":row["room"],"short_targets":len(short),
                            "short_hits":sum(word["trigger_ms"] is not None for word in short),
                            "checks":cost,"coarse_windows":len(record["coarse"]),"trigger_times":events.tolist()})
        else:
            score = score_triggers(row,events.tolist())
            command.append({**score,"replay":row["replay"],"mixed_hits":mixed_hits(score),
                            "checks":cost,"coarse_windows":len(record["coarse"]),"trigger_times":events.tolist()})
    return {"meeting":meeting,"command":command,"checks":checks}


def take(args, split):
    data=groups(args)
    profile=json.loads((args.bundle/"trigger_profile.json").read_text(encoding="utf-8"))
    suffix = load_suffix(args.bundle)
    result=[]
    for row,_,name in recordings(args,split,data):
        with np.load(args.cache/(name+".npz")) as values:
            result.append(prepare(row,values["ends"],values["raw"],values["suffix"],suffix,profile))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("fit","evaluate"))
    for name in ("ami","icsi","meeting-plan","bundle","cache","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--selection", type=Path)
    search_mode = parser.add_mutually_exclusive_group()
    search_mode.add_argument("--high-confidence", action="store_true")
    search_mode.add_argument("--confirmed-only", action="store_true")
    for name in ("audio","command-train","command-dev","command-test"):
        parser.add_argument("--"+name,nargs="+",type=Path,default=[])
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    records=take(args,"development" if args.stage=="fit" else "test")
    if args.stage=="fit":
        rank, choice=search(records,args.high_confidence,args.confirmed_only)
        write_data(args.out/"selection.json",{"rank":rank,"settings":choice})
    else:
        choice=json.loads(args.selection.read_text(encoding="utf-8"))["settings"]
    write_data(args.out/"coarse.json",summarize(records,None))
    write_data(args.out/"selective.json",summarize(records,choice))


if __name__=="__main__":
    main()

