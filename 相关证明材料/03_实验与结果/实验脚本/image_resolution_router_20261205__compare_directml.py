"""Compare the same hardware classifier after CPU and DirectML framing."""

import argparse
import csv
from pathlib import Path
import sys

import numpy as np


ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/"tools"))
from eval_cifar_flip import array_batches


def read(path):
    with path.open(encoding="utf8",newline="") as stream:
        return list(csv.DictReader(stream))


def arrays(path):
    with np.load(path) as bundle:
        return bundle["images"],bundle["labels"]


def write(path,rows):
    with path.open("w",encoding="utf8",newline="") as stream:
        writer=csv.DictWriter(stream,rows[0]);writer.writeheader();writer.writerows(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    checks=[]
    expected=[]
    for cpu,gpu in (("board","gpu_existing"),("mio_board","gpu_mio")):
        cpu_path,gpu_path=(args.root/x for x in (cpu,gpu))
        prior=read(cpu_path/"selector.csv")
        starts=[row for row in read(cpu_path/"board_ranges.csv") if row["name"]=="full"]
        before,labels_before=arrays(cpu_path/"board_inputs.npz")
        after,truth=arrays(gpu_path/"directml_input.npz")
        shots=read(gpu_path/"directml_photos.csv")
        cursor=0
        for start in starts:
            begin,end=(int(start[x]) for x in ("start","stop"))
            lo,hi=cursor,cursor+end-begin
            np.testing.assert_array_equal(truth[lo:hi],labels_before[begin:end])
            expected.extend(prior[begin:end])
            old,new=before[begin:end],after[lo:hi]
            rgb=np.any(old!=new,axis=(1,2,3))
            pack=lambda x: np.concatenate([data for data,_ in array_batches(x,truth[lo:hi],None,12)])
            inputs=np.any(pack(old)!=pack(new),axis=(1,2,3))
            for shot,a,b in zip(shots[lo:hi],rgb,inputs,strict=True):
                checks.append({**shot,"framing_bytes_differ":int(a),"chip_input_differ":int(b)})
            cursor=hi
        assert cursor==len(truth)==len(shots)

    current=read(args.root/"directml_board.csv")
    for before,after,row in zip(expected,current,checks,strict=True):
        assert before["label"]==after["label"]==row["label"]
        assert after["conv2_cycles"]=="29579" and after["inference_count"]=="1"
        names=[key for key in before if key.startswith("final_") and key!="final_prediction"]
        predicted_cpu,predicted_gpu=(int(a["final_prediction"]) for a in (before,after))
        row.update(cpu_prediction=predicted_cpu,gpu_prediction=predicted_gpu,
                   scores_differ=int(any(before[x]!=after[x] for x in names)),
                   cycles_differ=int(before["image_cycles"]!=after["image_cycles"]),
                   gpu_cycles=after["image_cycles"])
    summary=[]
    for cohort in dict.fromkeys(row["cohort"] for row in checks):
        segment=[x for x in checks if x["cohort"]==cohort]
        truth=np.asarray([int(x["label"]) for x in segment])
        old,new=(np.asarray([x[f"{place}_prediction"] for x in segment])==truth for place in ("cpu","gpu"))
        item=dict(cohort=cohort,photos=len(segment),cpu_hits=int(sum(old)),gpu_hits=int(sum(new)),
                  gpu_car=int(sum(new & (truth==1))),gpu_truck=int(sum(new & (truth==9))),
                  improved=int(sum(~old & new)),regressed=int(sum(old & ~new)),
                  predictions_differ=sum(x["cpu_prediction"]!=x["gpu_prediction"] for x in segment),
                  **{name:sum(x[name] for x in segment) for name in
                     ("framing_bytes_differ","chip_input_differ","scores_differ","cycles_differ")})
        summary.append(item)
        print(item)
    write(args.out/"directml_by_source.csv",summary)
    write(args.out/"directml_per_photo.csv",checks)


if __name__=="__main__":
    main()
