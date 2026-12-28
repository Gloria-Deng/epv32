"""Predict a tile order before the run. Score it against profile.csv separately."""
# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
from pathlib import Path
import argparse
import csv
from autotile.search import rank_image8_first, rank_image8_tiles

BASE = Path(__file__).resolve().parents[2]/"03_实验与结果/results/finals/conv1"


def save(path, records):
    with path.open("w", encoding="utf-8", newline="") as f:
        w=csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


def predict(dest):
    rows=[]
    for layer, options in [(1,rank_image8_first()), (2,rank_image8_tiles())]:
        for i,r in enumerate(options):
            hits=r.get("hits",0)
            rows.append(dict(layer=layer,tile=r["tile"],rank=i+1,live=r["live"],
                             addresses=36 if layer==1 else 144,reads=r["reads"],hits=hits,
                             weight_cycles=6*r["reads"]-4*hits,input_words=r["input_words"],
                             estimated_cost_units=r["estimated_cost_units"],
                             horizontal_advances=r.get("row_advances","")))
    save(dest/"tile_order.csv",rows)


def evaluate(dest,profile):
    with (dest/"tile_order.csv").open() as f:
        options=list(csv.DictReader(f))
    with profile.open() as f:
        actual={r["build"]:r for r in csv.DictReader(f) if r["case"]=="img01"}
    summary=[]
    for layer in ("1","2"):
        rows=[r for r in options if r["layer"]==layer]
        prefix="l"+layer
        for r in rows:
            item=actual[r["tile"]]
            for key,col in [("reads","weight_loads"),("addresses","addresses"),
                            ("hits","two_cycles"),("weight_cycles","weight_cycles")]:
                if int(r[key])!=int(item[prefix+"_"+col]):
                    raise ValueError((r["tile"], key, r[key], item[prefix+"_"+col]))
            r["whole_image"]=int(item["total"])
            r["layer_cycles"]=int(item[prefix])
        ordered=sorted(rows, key=lambda r:r["whole_image"])
        best=ordered[0]
        for i,r in enumerate(ordered):
            r["measured_rank"]=i+1
        for metric, key in (("hit fraction", lambda r:-int(r["hits"])/int(r["reads"])),
                            ("fewest reads", lambda r:int(r["reads"])),
                            ("AutoTile", lambda r:int(r["rank"]))):
            low=min(map(key,rows))
            choices=[r for r in rows if key(r)==low]
            waste=[r["whole_image"]-best["whole_image"] for r in choices]
            summary.append(dict(layer=layer,rule=metric,predicted="|".join(r["tile"] for r in choices),
                                fastest=best["tile"],cycles=best["whole_image"],
                                extra_min=min(waste),extra_max=max(waste),
                                excess_pct_max=round(100*max(waste)/best["whole_image"],4)))
    save(dest/"tile_results.csv",options)
    save(dest/"tile_choices.csv",summary)
    for row in summary:
        print(row)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=BASE)
    parser.add_argument("--evaluate",type=Path,metavar="PROFILE")
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    if args.evaluate:
        evaluate(args.out,args.evaluate)
    else:
        predict(args.out)
