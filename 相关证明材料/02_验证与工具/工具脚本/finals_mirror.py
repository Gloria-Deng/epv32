"""Recompute the first and reflected scores, then join them to actual firmware results."""
# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
from pathlib import Path
from argparse import ArgumentParser

import numpy as np
import pandas as pd
from finals_check import s, image_batches, bench, out

release = bench / "night_road_next10/day15_release"
thresholds = {2:"final", 4:"mid", 8:"final_balanced"}


def reference(path):
    size, infer = s.OfflineReplayBoard._cifar_params(str(s.load_release_config(None)["reference_model"]))
    if size != 8:
        raise ValueError("Expected compact 8x8 classifier")
    first, reflected, labels = [], [], []
    for pixels, y in image_batches(path,None,size):
        first.append(infer(pixels).astype(np.int16))
        reflected.append(infer(pixels[:,:,::-1,:]).astype(np.int16))
        labels.extend(y)
    return np.vstack(first), np.vstack(reflected), np.array(labels)


def single12(path, table, measure=False):
    from finals_show import open_board

    size, infer = s.OfflineReplayBoard._cifar_params(
        str(s.load_release_config(s.QUADRANT_OVERLAY)["reference_model"]))
    expected, labels, records = [], [], []
    board = open_board() if measure else None
    try:
        if board is not None:
            board.resident_binary = s.FINAL_RESIDENT
            ready = board.run()
            selected = board.select_model("image10")
            print("12x12", ready["clock_mhz"], selected["firmware_bytes"], flush=True)
        for x, y in image_batches(path, None, size):
            expected.append(infer(x))
            labels.extend(y)
            if board is not None:
                replies = board.run_images([im.tobytes() for im in x], adaptive=False, model="image10")
                for (r, _), label in zip(replies, y, strict=True):
                    records.append([len(records), label, r["inference_count"], r["image_cycles"],
                                    r["prediction"], *r["scores"]])
    finally:
        if board is not None:
            board.close()
    cols = [f"s{i}" for i in range(10)]
    values = np.vstack(expected)
    if measure:
        data = pd.DataFrame(records, columns=["index","label","passes","cycles","prediction",*cols])
    else:
        data = pd.read_csv(table)
    if not (size == 12 and np.array_equal(data["index"], np.arange(len(labels))) and
            np.array_equal(data.label, labels) and (data.passes == 1).all() and
            np.array_equal(data[cols], values) and np.array_equal(data.prediction, values.argmax(axis=1))):
        raise ValueError("12x12 single pass differs from the integer reference")
    if measure:
        table.parent.mkdir(parents=True, exist_ok=True)
        data.to_csv(table, index=False)
    print("12x12", len(data), "correct", (data.prediction == data.label).sum(),
          "cycles mean, median, p95, max", data.cycles.mean(), data.cycles.median(),
          data.cycles.quantile(.95), data.cycles.max())
    return data


def compare(path, area, external, measure_other12=None):
    first, reflected, labels = reference(path)
    order = np.sort(first, axis=1)
    margin = order[:,-1]-order[:,-2]
    frame = pd.DataFrame(dict(index=np.arange(len(labels)), label=labels, gap=margin))
    if external:
        frame["source"]="CINIC-10 另选"
        other12 = single12(path, measure_other12 or area/"board12_single.csv",
                           measure=measure_other12 is not None)
        frame["correct12"] = other12.prediction.to_numpy() == labels
    else:
        sources = pd.read_csv(release/"ordinary_file_timing_20261210/覆盖来源逐请求.csv").sort_values("冻结图片序号")
        existing = pd.read_csv(release/"timing/results/full_new_resident.csv").sort_values("index")
        if not (np.array_equal(sources["冻结图片序号"],frame["index"]) and
                np.array_equal(existing.label, labels) and np.array_equal(existing["index"],frame["index"])):
            raise ValueError("source order differs")
        frame["source"]=sources["来源"].values
        frame["correct12"]=existing.prediction.to_numpy()==labels
    group_rows=[]
    for t in [-1,2,4,8,255]:
        use = margin<=t
        scores = first + reflected * use[:,None]
        predicted = scores.argmax(axis=1)
        key = {-1:"single",255:"both"}.get(t,str(t))
        frame["pred_"+key] = predicted
        frame["ok_"+key] = labels==predicted
        frame["repeat_"+key] = use
        if t in thresholds:
            board=pd.read_csv(area/("board8_"+thresholds[t]+".csv"))
            wrong = {}
            for name,a,b in [("index",board["index"],frame["index"]),("label",board.label,labels),
                             ("passes",board.passes,1+use),("prediction",board.prediction,predicted),
                             ("first",board[[f"s{i}" for i in range(10)]],first),
                             ("last",board[[f"f{i}" for i in range(10)]],scores)]:
                wrong[name]=int(np.sum(np.asarray(a)!=np.asarray(b)))
            if any(wrong.values()):
                raise RuntimeError(f"margin {t}: {wrong}")
            print(area.name, t, len(board), wrong, flush=True)
            frame["cycles_"+key] = board.cycles
    a, b = frame.pred_2, frame.pred_8
    frame["change"] = np.select([a==b, b==labels, a==labels],["不变","改对","改错"],default="换成另一错误类别")
    if not external:
        for i in (0,1,8,17):
            print(i,labels[i],margin[i],first[i],reflected[i],frame.pred_2.iat[i])
        prev=pd.read_csv(out/"board8_fixed.csv")
        extra=pd.read_csv(out/"board8_fixed_balanced.csv")
        estimate=np.where(margin[:len(prev)]<=4,extra.cycles,prev.cycles)
        print("previous firmware estimate only, first 10k, gap 4",estimate.mean())
    transition = frame.groupby(["source","gap","change"]).size().unstack(fill_value=0)
    transition.to_csv(area/"mirror_changes.csv", encoding="utf-8-sig")
    print(frame.groupby(["source","change"]).size().unstack(fill_value=0).to_string())
    groups = [("合计",frame)]
    if not external:
        groups.extend(frame.groupby("source",sort=False))
    for name, g in groups:
        prior = None
        for key in ("single","2","4","8","both"):
            row=dict(source=name,policy=key,images=len(g),reflected=g["repeat_"+key].sum(),
                     correct=g["ok_"+key].sum())
            row["correct12"]=g.correct12.sum()
            if "cycles_"+key in g:
                c=g["cycles_"+key]
                row.update(avg=c.mean(),p50=c.median(),p95=c.quantile(.95),maximum=c.max(),
                           avg_ms=c.mean()/30303.03,p95_ms=c.quantile(.95)/30303.03)
                if prior:
                    delta=row["correct"]-prior[0]
                    row.update(extra_correct=delta,extra_cycles=c.sum()-prior[1])
                    if delta>0:
                        row["cost_per_gain"]=row["extra_cycles"]/delta
                prior=(row["correct"],c.sum())
            group_rows.append(row)
    table = pd.DataFrame(group_rows)
    table.to_csv(area/"mirror_policy.csv",encoding="utf-8-sig",index=False,float_format="%.6f")
    print(table.head(5).to_string(index=False))


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("--other",type=Path)
    parser.add_argument("--measure-other12", type=Path, metavar="FILE",
                        help="run --other on the resident 12x12 single pass and save each image to FILE")
    args=parser.parse_args()
    compare(args.data, out/"conv1", False)
    if args.other:
        compare(args.other, out/"conv1/independent", True, args.measure_other12)
