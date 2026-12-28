"""从正式包的道路入口复核返回坐标、可选多框重放和指定卡车的结果。"""
import argparse
import csv
import itertools
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_rows(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def dataset(args, cases):
    photos = SimpleNamespace(mio=args.mio, traffic=args.traffic, bdd=args.bdd)
    for _, group, image_id, path, truth, targets in itertools.takewhile(
        lambda row: row[0] == "既有开发材料", cases(photos)
    ):
        yield "开发", group, image_id, path, truth, [t["annotation_id"] for _, t in targets], False
    for batch, folder, frames in (("六序列", args.six, args.bdd), ("十序列", args.ten, args.night)):
        annotations = defaultdict(list)
        for row in read_rows(folder / "独立官方车辆标注.csv"):
            annotations[row["image_id"]].append(row)
        for row in read_rows(folder / "独立评估清单.csv"):
            group, image_id = row["序列"], row["图像编号"]
            truth = annotations[image_id]
            targets = [r["annotation_id"] for r in truth if r["truck_evaluable"] == "1"]
            yield batch, group, image_id, frames / group / row["文件名"], truth, targets, row["图像状态"] == "确认无车"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "six", "ten", "mio", "traffic", "bdd", "night", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--study", choices=("geometry", "trucks", "three"), required=True)
    cli.add_argument("--aerial-model", type=Path)
    args = cli.parse_args()
    bench = args.source.resolve() / "03_实验与结果/results/bench"
    sys.path[:0] = [str(args.source.resolve() / "tools"), str(bench / "image_vehicle_locator_20261205"),
                    str(bench / "night_road_next10/day15_release/ordinary_file_timing_20261210")]
    from diagnose_truck_boxes import cases
    from eval_cifar_flip import CLASSES, image_reference
    from road_decision import decide_road
    from road_preparation import RoadPreparation
    from vehicle_matching import assign_unique, iou_xyxy
    from vehicle_locator import square_view_pixels

    _, classify = image_reference(bench / "image_cifar102_adaptation_20261205/vehicle_selected", True)
    photos = list(dataset(args, cases))
    args.out.mkdir(parents=True, exist_ok=True)

    def owner(rect, truth):
        match = assign_unique([{"output_id": "0", "box": rect}], truth, box_format="xywh")
        return match[0]["annotation_id"] if match else ""

    def physical(rect, size):
        cx, cy, w, h = rect[:4]
        x1, y1, x2, y2 = square_view_pixels(size, (cx-w/2, cy-h/2, cx+w/2, cy+h/2))
        return (x1, y1, x2-x1, y2-y1)

    mode_sets = {"geometry": ("aerial", "context", "tight", "detail"), "three": ("aerial",),
                 "trucks": ("正式自动", "航拍通用", "航拍指定卡车")}
    trial_rows = []
    replay = RoadPreparation("aerial", road_box=(0, 0, 1, 1), road_box_mode="replay")
    for mode in mode_sets[args.study]:
        if args.study == "trucks":
            use_aero = mode != "正式自动"
            if use_aero and args.aerial_model is None:
                cli.error("指定卡车对照需要 --aerial-model")
            prep = RoadPreparation("aerial", aerial_visdrone_model=args.aerial_model if use_aero else None,
                                   aerial_target="truck" if mode == "航拍指定卡车" else None, threads=2)
        else:
            prep = RoadPreparation(mode, max_objects=3 if args.study == "three" else 1, threads=2)
        for batch, group, image_id, path, truth, targets, empty in photos:
            row = {"模式": mode, "材料": batch, "来源或序列": group, "图像编号": image_id, "文件名": path.name}
            if args.study == "three":
                with path.open("rb") as stream:
                    objects = prep.prepare_objects(stream, 12)
                for number, obj in enumerate(objects):
                    selection = obj["selection"]
                    score = classify(obj["pixels"][None])[0]
                    d = decide_road(selection, int(score.argmax()))
                    record = {**row, "返回序号": number, "本图返回数": len(objects),
                              "有效框": int(d["located"]), "道路状态": d["status"],
                              "输入相同": "", "十分数相同": "", "道路状态相同": ""}
                    if d["located"]:
                        replay.road_box = d["selected_box_pixels"]
                        with path.open("rb") as stream:
                            px, _ = replay.prepare(stream, 12)
                        s = classify(px[None])[0]
                        manual = decide_road(replay.last_selection, int(s.argmax()), manual=True)
                        record.update({"输入相同": int(np.array_equal(obj["pixels"], px)),
                                       "十分数相同": int(np.array_equal(score, s)),
                                       "道路状态相同": int(d["status"] == manual["status"])})
                    trial_rows.append(record)
                continue

            with path.open("rb") as stream:
                pixels, target_supported = prep.prepare(stream, 12)
            scores = classify(pixels[None])[0]
            selection = prep.last_selection
            d = decide_road(selection, int(scores.argmax()))
            match_name = owner(d["selected_box_pixels"], truth) if d["located"] else ""
            if args.study == "trucks":
                matches = [ident for ident in targets if match_name and match_name in ident.split(";")]
                trial_rows.append({**row, "确认无车": int(empty), "评分卡车数": len(targets),
                                   "评分卡车编号": ";".join(targets), "实际选中卡车编号": ";".join(matches),
                                   "定位支持指定卡车": "" if target_supported is None else int(target_supported),
                                   "芯片参考预测": CLASSES[int(scores.argmax())], "道路状态": d["status"],
                                   "报车": int(d["report_vehicle"]),
                                   "指定卡车确认": int(bool(target_supported) and CLASSES[int(scores.argmax())] == "truck")
                                   if target_supported is not None else ""})
                continue
            size = selection["image_size"]
            reference = physical(selection["chosen"], size)
            actual = d["selected_box_pixels"]
            reference_owner = owner(reference, truth) if actual else ""
            record = {**row, "原图宽": size[0], "原图高": size[1], "有效框": int(d["located"]),
                      "预测": CLASSES[int(scores.argmax())], "道路状态": d["status"],
                      "输入形状": "x".join(map(str, pixels.shape)), "输入整数像素": pixels.tobytes().hex(),
                      "十分数": " ".join(str(int(v)) for v in scores), "返回原图框": "", "按定位器坐标换回的原图框": "",
                      "最大坐标差像素": "", "两框IoU": "", "返回框超出原图": "",
                      "返回框匹配的车辆": match_name, "按定位器坐标匹配的车辆": reference_owner}
            if actual:
                x, y, w, h = reference
                target = {"x1": x, "y1": y, "x2": x+w, "y2": y+h}
                ax, ay, aw, ah = actual
                record.update({"返回原图框": " ".join(map(str, actual)),
                               "按定位器坐标换回的原图框": " ".join(map(str, reference)),
                               "最大坐标差像素": f"{max(abs(i-j) for i,j in zip(actual,reference,strict=True)):.8f}",
                               "两框IoU": f"{iou_xyxy(actual,target,box_format='xywh'):.8f}",
                               "返回框超出原图": int(ax < -1e-6 or ay < -1e-6 or ax+aw > size[0]+1e-6 or ay+ah > size[1]+1e-6)})
            trial_rows.append(record)
    filenames = {"geometry": "四种取景坐标逐图.csv", "trucks": "既有卡车选项逐图.csv", "three": "可选三框回填逐对象.csv"}
    write_rows(args.out / filenames[args.study], trial_rows)
    print(args.study, len(photos), len(trial_rows))


if __name__ == "__main__":
    main()
