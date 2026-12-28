"""Measure independent errors and cycles for each road-photo preparation path."""

import argparse
import csv
from pathlib import Path

import numpy as np

from fit_resolution_choice import MODES, save_table


def read(path):
    with path.open(encoding="utf8",newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--capture",type=Path,required=True)
    args=parser.parse_args()
    records=read(args.capture)
    choices=read(args.folder/"photo_choices.csv")
    ranges=read(args.folder/"board_ranges.csv")
    outputs=[]
    per_photo=[]
    for cohort in dict.fromkeys(row["cohort"] for row in ranges):
        photos=[dict(row) for row in choices if row["cohort"]==cohort]
        expected=np.array([int(row["label"]) for row in photos])
        variants={row["name"]:records[int(row["start"]):int(row["stop"])]
                  for row in ranges if row["cohort"]==cohort}
        all_predictions={}
        for name,inputs in variants.items():
            np.testing.assert_array_equal(expected,[int(row["label"]) for row in inputs])
            assert {int(row["inference_count"]) for row in inputs}=={1}
            assert {int(row["conv2_cycles"]) for row in inputs}=={29579}
            all_predictions[name]=np.array([int(row["final_prediction"]) for row in inputs])
            for row,pred in zip(photos,all_predictions[name],strict=True):
                row[name+"_prediction"]=int(pred)
        base=all_predictions["full"]==expected
        for name,inputs in variants.items():
            prediction=all_predictions[name]
            correct=prediction==expected
            time=np.asarray([float(row.get(name+"_ms",0.)) for row in photos])
            cycles=np.asarray([int(row["image_cycles"]) for row in inputs])
            default_resolution="416" if name=="full" else "ordinary"
            used=[row.get(name+"_resolution",default_resolution) for row in photos]
            outputs.append(dict(cohort=cohort,mode=name,photos=len(photos),correct=int(sum(correct)),
                                cars=int(sum(correct & (expected==1))),trucks=int(sum(correct & (expected==9))),
                                gained=int(sum(~base & correct)),lost=int(sum(base & ~correct)),
                                mean_locate_ms=round(float(np.mean(time)),4),
                                p95_locate_ms=round(float(np.percentile(time,95)),4),
                                mean_cycles=round(float(cycles.mean()),3),p95_cycles=round(float(np.percentile(cycles,95)),3),
                                **{f"use_{route}":used.count(route) for route in MODES}))
        per_photo.extend(photos)
    assert len(records)==int(ranges[-1]["stop"])
    save_table(args.folder/"board_by_source.csv",outputs)
    save_table(args.folder/"board_per_photo.csv",per_photo)
    for row in outputs:
        if row["mode"] in ("selected","full"):
            print(row)


if __name__=="__main__":
    main()
