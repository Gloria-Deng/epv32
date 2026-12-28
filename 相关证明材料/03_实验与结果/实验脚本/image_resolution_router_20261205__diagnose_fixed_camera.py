"""Compare automatic framing with the source annotations on the same CCTV photos."""

import argparse
import csv
from pathlib import Path
import sys
from tarfile import open as taropen

import numpy as np
from PIL import Image

from prepare_fixed_camera import annotations, target
from fit_resolution_choice import save_table


STUDY=Path(__file__).resolve().parents[1]/"image_vehicle_locator_20261205"
sys.path.insert(0,str(STUDY))
from reference_locator import ReferenceLocator
from vehicle_locator import ORDINARY, coverage, decoded_rgb, frame, selected_view, square, with_context


def normalized(box,size):
    width,height=size
    span=min(width,height)
    left,top=(width-span)/2,(height-span)/2
    x0,y0,x1,y1=box
    return (x0-left)/span,(y0-top)/span,(x1-x0)/span,(y1-y0)/span


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",type=Path,required=True)
    parser.add_argument("--photos",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    with args.photos.open(encoding="utf8",newline="") as stream:
        chosen=list(csv.DictReader(stream))
    with taropen(args.archive) as source:
        labeled=annotations(source)
    locator=ReferenceLocator(STUDY/"yolox_nano.onnx",optimized=True,threads=6,allow_spinning=False)
    all_frames=[]
    for row in chosen:
        with Image.open(row["local_photo"]) as source:
            image=decoded_rgb(source)
            _,_,box=target(labeled[Path(row["photo"]).stem],image.size)
            x,y,width,height=normalized(box,image.size)
            location=locator.locate(image)
            detected=selected_view(location,1.35,.45)
            oracle=square((x+width/2,y+height/2,max(width,height),1.),1.35)
            ordinary=frame(image,ORDINARY)
            all_frames.append((with_context(image,detected,ordinary,26),with_context(image,detected,ordinary,32),
                               with_context(image,oracle,ordinary,26),with_context(image,oracle,ordinary,32)))
            row.update(auto_coverage=coverage((x,y,width,height),detected),
                       annotated_coverage=coverage((x,y,width,height),oracle),
                       auto_cropped=int(detected!=ORDINARY),locate_confidence=location[-1])
    images=np.stack(all_frames).swapaxes(0,1)
    labels=np.asarray([int(row["label"]) for row in chosen])
    np.savez_compressed(args.out/"diagnostic_input.npz",images=images.reshape(-1,32,32,3),
                        labels=np.tile(labels,len(images)))
    save_table(args.out/"coverage.csv",[{k:v for k,v in row.items() if k!="local_photo"} for row in chosen])


if __name__=="__main__":
    main()
