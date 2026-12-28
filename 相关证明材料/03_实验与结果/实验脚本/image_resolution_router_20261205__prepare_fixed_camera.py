"""Select previously unused MIO-TCD fixed-camera car and truck photographs."""

import argparse
from collections import Counter, defaultdict
import csv
from io import BytesIO, TextIOWrapper
from pathlib import Path
import sys
from tarfile import open as taropen

import numpy as np
from PIL import Image


STUDY=Path(__file__).resolve().parents[1]/"image_vehicle_locator_20261205"
sys.path.insert(0,str(STUDY))
from prepare_locator import remove_similar, save_csv
from vehicle_locator import ORDINARY, decoded_rgb, frame


KINDS={"car":1,"articulated_truck":9,"single_unit_truck":9}
OTHER={"bus","pickup_truck","work_van","motorized_vehicle"}
LIMITS=(.045,.12)


def target(boxes,size):
    width,height=size
    span=min(width,height)
    sx,sy=(width-span)/2,(height-span)/2
    controls=[]
    for kind,x0,y0,x1,y1 in boxes:
        overlap=max(0.,min(x1,sx+span)-max(x0,sx))*max(0.,min(y1,sy+span)-max(y0,sy))
        controls.append((overlap,(x1-x0)*(y1-y0),kind,(x0,y0,x1,y1)))
    controls.sort(reverse=True)
    visible,area,kind,box=controls[0]
    if kind not in KINDS or visible<max(.006*span**2,.8*area):
        return None
    if any(item[2]!=kind and item[0]>.55*visible for item in controls[1:]):
        return None
    return kind,visible/(span*span),box


def annotations(source):
    with TextIOWrapper(source.extractfile("MIO-TCD-Localization/gt_train.csv"),encoding="utf8") as lines:
        boxes=defaultdict(list)
        for row in csv.reader(lines):
            identifier,name,*coordinates=row
            if name in KINDS or name in OTHER:
                boxes[identifier].append((name,*map(int,coordinates)))
    return boxes


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--per-stratum",type=int,default=26)
    args=parser.parse_args()
    photos=args.out/"photos"
    photos.mkdir(parents=True,exist_ok=True)
    rows,known=[],[]
    counts=Counter()
    rng=np.random.default_rng(20261485)
    with taropen(args.archive) as source:
        labeled=annotations(source)
        images={Path(item.name).stem:item for item in source.getmembers()
                if "/train/" in item.name and item.name.endswith(".jpg")}
        for kind_group in (9,1):
            eligible=sorted(key for key,items in labeled.items() if key in images and
                            any(KINDS.get(item[0])==kind_group for item in items))
            for n in rng.permutation(len(eligible)):
                key=eligible[n]
                data=source.extractfile(images[key]).read()
                with Image.open(BytesIO(data)) as raw:
                    rgb=decoded_rgb(raw)
                    match=target(labeled[key],rgb.size)
                    if match is None:
                        continue
                    kind,area,box=match
                    if KINDS[kind]!=kind_group:
                        continue
                    cell=int(np.searchsorted(LIMITS,area))
                    if counts[kind_group,cell]>=args.per_stratum:
                        continue
                    scene=frame(rgb,ORDINARY)
                    subject=np.asarray(rgb.crop(box).resize((32,32),Image.Resampling.LANCZOS))
                    if remove_similar((scene,subject),known):
                        continue
                filename=photos/(key+".jpg")
                filename.write_bytes(data)
                rows.append(dict(photo=filename.name,group=key,label=kind_group,
                                 original_label=kind,area=area,stratum=cell,local_photo=filename.as_posix()))
                counts[kind_group,cell]+=1
                if sum(counts[kind_group,level] for level in range(3))==3*args.per_stratum:
                    break
    save_csv(args.out/"mio_fixed.csv",rows)
    print("Photos",len(rows),"by class and area bin",dict(counts),flush=True)


if __name__=="__main__":
    main()
