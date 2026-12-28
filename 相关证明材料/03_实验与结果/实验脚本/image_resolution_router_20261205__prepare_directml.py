"""Prepare vehicle crops on a specified Windows GPU for exact FPGA comparison."""

import argparse
import csv
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from PIL import Image


STUDY=Path(__file__).resolve().parents[1]/"image_vehicle_locator_20261205"
sys.path.insert(0,str(STUDY))
from reference_locator import ReferenceLocator
from vehicle_locator import ORDINARY, decoded_rgb, frame, selected_view, with_context


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",type=Path,default=STUDY/"yolox_nano.onnx")
    parser.add_argument("--device",type=int,required=True)
    parser.add_argument("--tight",action="store_true")
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("manifests",nargs="+",type=Path)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    locator=ReferenceLocator(args.model,optimized=True,threads=6,directml_device=args.device)
    interior=32 if args.tight else 26
    images,labels,manifest=[],[],[]
    for path in args.manifests:
        with path.open(encoding="utf8",newline="") as stream:
            rows=list(csv.DictReader(stream))
        for index,row in enumerate(rows,start=1):
            with Image.open(row["local_photo"]) as source:
                photo=decoded_rgb(source)
                image=frame(photo,ORDINARY)
                started=perf_counter()
                position=locator.locate(photo)
                elapsed=(perf_counter()-started)*1000
                crop=selected_view(position,1.35,.45)
                images.append(with_context(photo,crop,image,interior))
            labels.append(int(row["label"]))
            manifest.append(dict(cohort=path.stem,photo=row["photo"],group=row["group"],label=row["label"],
                                 locator_ms=elapsed))
            if index%125==0 or index==len(rows):
                print(path.stem,index,len(rows),flush=True)
    with (args.out/"directml_photos.csv").open("w",encoding="utf8",newline="") as stream:
        writer=csv.DictWriter(stream,manifest[0])
        writer.writeheader()
        writer.writerows(manifest)
    np.savez_compressed(args.out/"directml_input.npz",images=np.stack(images),labels=np.asarray(labels))


if __name__=="__main__":
    main()
