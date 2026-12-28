"""Create the FPGA photo inputs from the fixed and learned resolution choices."""

import argparse
import csv
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from PIL import Image


STUDY = Path(__file__).resolve().parents[1]/"image_vehicle_locator_20261205"
sys.path.insert(0,str(STUDY))
from fit_resolution_choice import MODES, choose, features, predict, save_table
from reference_locator import ReferenceLocator
from vehicle_locator import ORDINARY, decoded_rgb, frame, preview, selected_view, with_context


def load_rows(path):
    with path.open(encoding="utf8",newline="") as stream:
        return list(csv.DictReader(stream))


def resolution_inputs(rows, models, bundle, policy):
    previews=[]
    for row in rows:
        with Image.open(row["local_photo"]) as source:
            previews.append(preview(decoded_rgb(source)))
    x=features(np.stack(previews))
    scores=predict(bundle,x)
    modes=[MODES.index(n) for n in policy["candidates"].split()]
    picked=choose(scores,bundle["median_cost"],float(policy["reward"]),modes)
    shuffled=np.random.default_rng(20261453).permutation(picked)
    outputs,timings=[],[]
    for n,(row,one,other) in enumerate(zip(rows,picked,shuffled,strict=True),start=1):
        with Image.open(row["local_photo"]) as source:
            photo=decoded_rgb(source)
            original=frame(photo,ORDINARY)
            rgb={0:original}
            measured={0:0.}
            for index in dict.fromkeys((len(MODES)-1,int(one),int(other))):
                if index==0:
                    continue
                span=perf_counter()
                view=selected_view(models[index].locate(photo),1.35,.45)
                rgb[index]=with_context(photo,view,original,26)
                measured[index]=(perf_counter()-span)*1000
        outputs.append((rgb[0],rgb[len(MODES)-1],rgb[one],rgb[other]))
        timings.append((measured[len(MODES)-1],measured[one],measured[other]))
        if n%150==0 or n==len(rows):
            print("Prepared",n,len(rows),flush=True)
    return np.stack(outputs).swapaxes(0,1),picked,shuffled,np.asarray(timings)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models",type=Path,required=True)
    parser.add_argument("--policy",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("manifests",nargs="+",type=Path)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    bundle={}
    with np.load(args.policy/"selector.npz") as source:
        bundle.update({name:source[name] for name in source.files})
    selection=load_rows(args.policy/"policy.csv")[0]
    indices={len(MODES)-1,*(MODES.index(name) for name in selection["candidates"].split())}
    models={idx:ReferenceLocator(args.models/f"{MODES[idx]}_fp32.onnx",optimized=True,
                                 threads=6,allow_spinning=False) for idx in indices if idx!=0}
    inputs,labels,ranges,manifest=[],[],[],[]
    offset=0
    for path in args.manifests:
        rows=load_rows(path)
        images,picked,shuffled,times=resolution_inputs(rows,models,bundle,selection)
        truth=np.asarray([int(row["label"]) for row in rows])
        for i,row in enumerate(rows):
            manifest.append(dict(cohort=path.stem,photo=row["photo"],group=row["group"],label=truth[i],
                                 selected_resolution=MODES[picked[i]],shuffled_resolution=MODES[shuffled[i]],
                                 full_ms=times[i,0],selected_ms=times[i,1],shuffled_ms=times[i,2]))
        for name,frames in zip(("ordinary","full","selected","shuffled"),images,strict=True):
            ranges.append(dict(cohort=path.stem,name=name,start=offset,stop=offset+len(rows)))
            offset+=len(rows)
            inputs.append(frames)
            labels.append(truth)
    save_table(args.out/"board_ranges.csv",ranges)
    save_table(args.out/"photo_choices.csv",manifest)
    np.savez_compressed(args.out/"board_inputs.npz",images=np.concatenate(inputs),labels=np.concatenate(labels))


if __name__=="__main__":
    main()
