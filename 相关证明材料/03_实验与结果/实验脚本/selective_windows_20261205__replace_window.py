"""Compare local endpoint replacement with a single continuous trigger history."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np

from select_windows import PHASES, groups, recordings, prepare, load_suffix, proposed
from kws_data import TARGET_CLASS
from kws_suffix import apply_suffix, suffix_score
from kws_stream import network_score
from train_kws_trigger import events_at
from train_kws_temporal import write_data


def values(scores):
    rival = np.partition(np.delete(scores,TARGET_CLASS,axis=1),-2,axis=1)[:,-2:]
    yes = scores[:,TARGET_CLASS]
    return np.column_stack((scores, yes-rival[:,1], yes-rival[:,0]))


def candidates(args, split):
    profile=json.loads((args.bundle/"trigger_profile.json").read_text(encoding="utf-8"))
    suffix=load_suffix(args.bundle)
    result=[]
    for row,_,name in recordings(args,split,groups(args)):
        with np.load(args.cache/(name+".npz")) as buf:
            ends,raw,aux=buf["ends"],buf["raw"],buf["suffix"]
        logits=apply_suffix(raw,aux,suffix)
        item=prepare(row,ends,raw,aux,suffix,profile,classified=logits)
        strength=suffix_score(aux,suffix["weights"],suffix["bias"],suffix["shift"])
        acoustic=values(logits.astype(np.int32))
        i=np.arange(1,len(item["coarse"]))*PHASES
        previous=i[:,None]-np.arange(PHASES-1,0,-1)
        # Choose one endpoint from the preceding interval using a separate
        # frication criterion. Its classifier output then replaces one row.
        by_tail=previous[np.arange(len(i)),strength[previous].argmax(axis=1)]
        score=strength[previous]+acoustic[previous,12]
        by_both=previous[np.arange(len(i)),score.argmax(axis=1)]
        item.update(values=acoustic[::PHASES], coarse_tail=strength[::PHASES],
                    alternative=(by_tail,by_both), all_values=acoustic, all_tail=strength)
        result.append(item)
    return result,profile


def decide(item, profile, settings):
    if settings is None:
        return item["reference"],0
    rule=profile["trigger"]
    other=item["alternative"][settings["rank"]]
    current=np.arange(1,len(item["coarse"]))
    select=((item["coarse_evidence"][1:]>=settings["gate"])
            & (item["coarse_class"][1:]>=settings["coarse_margin"])
            & (item["coarse_score"][1:]<rule["strong_margin"])
            & (item["all_tail"][other]>=settings["tail_min"])
            & (item["all_tail"][other]>=item["coarse_tail"][1:]+settings["tail_gain"])
            & (item["all_values"][other,12]>=settings["alternate_margin"]))
    chosen=current[select]
    if not len(chosen):
        return item["reference"],0
    new=item["values"].copy()
    new[chosen]=item["all_values"][other[select]]
    model=rule["score_network"]
    history=model["history"]
    touched=np.unique(np.minimum(len(new)-1,chosen[:,None]+np.arange(history)))
    inputs=new[np.maximum(0,touched[:,None]-np.arange(history-1,-1,-1))].reshape(len(touched),-1)
    w,b,o,offset=(np.asarray(model[k],dtype=np.int32) for k in ("weights","bias","output","output_bias"))
    scores=item["coarse_score"].copy()
    scores[touched]=network_score(inputs,w,b,o,offset)
    observed=events_at(item["coarse"],scores,rule)
    return np.asarray(observed,dtype=np.int64),len(chosen)


def summary(records, profile, settings):
    from select_windows import counts,short_count
    room={}
    command=[]
    check=0
    detail=[]
    for item in records:
        events,change=decide(item,profile,settings)
        check+=change
        r=item["row"]
        result=tuple(map(int,counts(events,item["spans"])))
        if "room" in r:
            row=room.setdefault(r["room"],np.zeros(3,dtype=int))
            row+=np.array([result[0],short_count(events,item["short_spans"]),result[1]])
        else:
            command.append(result)
        detail.append({"recording":r.get("meeting",r.get("replay")), "room":r.get("room","mixed"),
                       "hits":result[0],"short_hits":short_count(events,item["short_spans"]) if "room" in r else None,
                       "false":result[1],"extra":result[2],"mixed_hits":result[3],"replaced":change,
                       "events":events.tolist()})
    return room,np.array(command,dtype=int),check,detail


def search(records,profile):
    original,commands,_,_=summary(records,profile,None)
    best=None
    for gate,coarse,tail,gain,margin,kind in product((8,20,32,44),(-4,0,2),(-2,0,2),(0,2),(0,2,4),(0,1)):
        config=dict(gate=gate,coarse_margin=coarse,tail_min=tail,tail_gain=gain,alternate_margin=margin,rank=kind)
        room,noise,work,_=summary(records,profile,config)
        by_room=np.stack([room[name]-original[name] for name in sorted(room)])
        delta=noise-commands
        penalty=2*delta[:,1].clip(0).sum()+5*delta[:,2].clip(0).sum()+(-delta[:,(0,3)]).clip(0).sum()
        result=(-int(penalty),-int(by_room[:,2].clip(0).sum()),int(by_room[:,1].sum()),
                int(by_room[:,0].sum()),int(delta[:,0].sum()),-int(by_room[:,2].sum()),-work)
        if best is None or result>best[0]:
            best=(result,config)
            print(config,result,by_room.tolist(),delta.tolist(),flush=True)
    return best


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("fit","evaluate"))
    for name in ("ami","icsi","meeting-plan","bundle","cache","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    for name in ("audio","command-train","command-dev","command-test"):
        parser.add_argument("--"+name,type=Path,nargs="+",default=[])
    parser.add_argument("--selection",type=Path)
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    records,profile=candidates(args,"development" if args.stage=="fit" else "test")
    if args.stage=="fit":
        rank,settings=search(records,profile)
        write_data(args.out/"selection.json",dict(rank=rank,settings=settings))
    else:
        settings=json.loads(args.selection.read_text(encoding="utf-8"))["settings"]
    for tag,config in (("coarse",None),("replacement",settings)):
        rooms,mixed,change,detail=summary(records,profile,config)
        write_data(args.out/(tag+".json"),dict(rooms={k:v.tolist() for k,v in rooms.items()},
                                              command=mixed.tolist(),replaced=change,details=detail))


if __name__=="__main__":
    main()

