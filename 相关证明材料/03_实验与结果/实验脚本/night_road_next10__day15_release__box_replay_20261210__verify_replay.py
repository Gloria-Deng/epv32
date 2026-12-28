"""Replay formal road boxes and diagnose the registered truck targets."""

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path.insert(0, str(ROOT / "tools"))
from cifar_pixels import area_pixels, quantized_pixels
from eval_cifar_flip import CLASSES, image_reference
from road_decision import decide_road
from road_preparation import RoadPreparation


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return [row for row in csv.DictReader(stream) if row["配置"] == "正式配置"]


def write(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sample(preparation, classifier, path, box=None):
    if box is not None:
        preparation.road_box = box
    with path.open("rb") as stream:
        pixels, _ = preparation.prepare(stream, 12)
    scores = np.asarray(classifier(pixels[None])[0])
    label = int(scores.argmax())
    selection = preparation.last_selection
    decision = decide_road(selection, label)
    return pixels, scores, CLASSES[label], decision, selection


def numbers(values):
    return " ".join(str(int(value)) for value in values.flat)


def compare_sets(datasets, classifier, automatic, replay, legacy):
    comparisons, diagnosis, examples = [], [], []
    for batch, frame_rows, target_rows, photo_root, verify_pairs in datasets:
        results = {}
        for row in frame_rows:
            group, image_id, filename = (row[key] for key in ("序列或来源", "图像编号", "文件名"))
            path = photo_root[group] / filename if isinstance(photo_root, dict) else photo_root / group / filename
            first = sample(automatic, classifier, path)
            pixels, scores, label, road, selection = first
            if label != row["十分类预测"] or road["status"] != row["道路状态"] or int(road["located"]) != int(row["选框有效"]):
                raise ValueError(f"正式自动结果与参照不同 {batch} {path}")
            identity = {"材料": batch, "来源或序列": group, "图像编号": image_id, "文件名": filename}
            repeated = None
            if road["located"]:
                box = road["selected_box_pixels"]
                repeated = sample(replay, classifier, path, box)
                if (not np.array_equal(pixels, repeated[0]) or not np.array_equal(scores, repeated[1])
                        or label != repeated[2] or road["status"] != repeated[3]["status"]
                        or road["report_vehicle"] != repeated[3]["report_vehicle"]
                        or box != repeated[3]["selected_box_pixels"]):
                    raise ValueError(f"同框重放结果不同 {batch} {path}")
                if verify_pairs:
                    old = sample(legacy, classifier, path, box)
                    comparisons.append({**identity, "原图宽": selection["image_size"][0],
                                        "原图高": selection["image_size"][1],
                                        **dict(zip(("原图左", "原图上", "框宽", "框高"), box, strict=True)),
                                        "输入分量数": pixels.size, "一致输入分量数": int(np.count_nonzero(pixels == repeated[0])),
                                        "一致分数个数": int(np.count_nonzero(scores == repeated[1])),
                                        "自动预测": label, "回填预测": repeated[2], "自动道路状态": road["status"],
                                        "回填道路状态": repeated[3]["status"], "是否报车": int(road["report_vehicle"]),
                                        "自动十分数": numbers(scores), "回填十分数": numbers(repeated[1]),
                                        "旧模式不同输入分量": int(np.count_nonzero(pixels != old[0])),
                                        "旧模式预测": old[2], "旧模式道路状态": old[3]["status"]})
            elif not examples and verify_pairs:
                from vehicle_locator import decoded_rgb, ordinary_frame

                with Image.open(path) as image:
                    rgb = ordinary_frame(decoded_rgb(image)).transpose(2, 0, 1)[None]
                whole = quantized_pixels(area_pixels(rgb, 12))[0].transpose(1, 2, 0)
                if not np.array_equal(pixels, whole) or road["status"] != "not_located" or road["report_vehicle"]:
                    raise ValueError(f"整图回退不同 {path}")
                examples.append({**identity, "检查": "未定位整图回退", "输入分量": pixels.size,
                                 "预测": label, "十分数": numbers(scores), "道路状态": road["status"]})
            results[group, image_id] = identity, path, first, repeated

        for row in target_rows:
            identity, path, auto, repeated = results[row["序列或来源"], row["图像编号"]]
            x1, y1, x2, y2 = (float(row[key]) for key in ("标注左", "标注上", "标注右", "标注下"))
            mark = (x1, y1, x2 - x1, y2 - y1)
            precise = sample(replay, classifier, path, mark)
            old = sample(legacy, classifier, path, mark)
            from vehicle_locator import ORDINARY, square_view_pixels

            sx1, sy1, sx2, sy2 = square_view_pixels(auto[4]["image_size"], ORDINARY)
            selected = row["选中卡车"] == "1"
            correct = selected and auto[3]["status"] == "truck"
            if correct != (row["正确报卡车"] == "1"):
                raise ValueError(f"卡车参照结果不同 {path}")
            reason = ("正确报卡车" if correct else "选中卡车但车型判错" if selected else
                      "有合格候选但未选中" if row["有合格候选"] == "1" else "无合格候选")
            record = {**identity, "卡车编号": row["卡车编号"], "正式结果": reason,
                      "所选标注编号": row["所选标注编号"], "所选框对卡车IoU": row["所选框对卡车IoU"],
                      "标注左": x1, "标注上": y1, "标注右": x2, "标注下": y2,
                      "标注框完整在中央正方形": int(x1 >= sx1 and y1 >= sy1 and x2 <= sx2 and y2 <= sy2),
                      "自动原图框": " ".join(map(str, auto[3]["selected_box_pixels"] or ())) }
            for mode, item in (("自动", auto), ("同框回填", repeated), ("原图标注框", precise), ("历史标注框", old)):
                record.update({f"{mode}预测": item[2] if item else "",
                               f"{mode}十分数": numbers(item[1]) if item else "",
                               f"{mode}道路状态": item[3]["status"] if item else "",
                               f"{mode}432个输入分量": numbers(item[0]) if item else ""})
            diagnosis.append(record)
    return comparisons, diagnosis, examples


def summarize(rows):
    groups = dict.fromkeys((row["材料"], row["来源或序列"] if row["材料"] == "开发" else "合计") for row in rows)
    for batch, group in groups:
        items = [row for row in rows if row["材料"] == batch and (group == "合计" or row["来源或序列"] == group)]
        causes = Counter(row["正式结果"] for row in items)
        yield {"材料": batch, "来源": group, "目标数": len(items),
               **{key: causes[key] for key in ("无合格候选", "有合格候选但未选中", "选中卡车但车型判错", "正确报卡车")},
               "给原图标注框后报卡车": sum(row["原图标注框道路状态"] == "truck" for row in items),
               "给历史标注框后报卡车": sum(row["历史标注框道路状态"] == "truck" for row in items)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("mio", "traffic", "bdd", "night", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    refs = HERE / "六序列对照"
    more = HERE / "补充夜间样本"
    datasets = [
        ("开发", read(refs / "开发逐图.csv"), read(refs / "开发逐卡车框.csv"),
         {"mio": args.mio, "traffic": args.traffic}, True),
        ("六序列夜间", read(refs / "独立逐图.csv"), read(refs / "独立逐卡车框.csv"), args.bdd, True),
        ("补充夜间", read(more / "独立逐图.csv"), read(more / "独立逐卡车框.csv"), args.night, False),
    ]
    _, classifier = image_reference(ROOT / "03_实验与结果/results/bench/image_cifar102_adaptation_20261205/vehicle_selected", True)
    automatic = RoadPreparation("aerial")
    replay = RoadPreparation("aerial", road_box=(0., 0., 1., 1.), road_box_mode="replay")
    legacy = RoadPreparation("aerial", road_box=(0., 0., 1., 1.), road_box_mode="legacy")
    comparisons, diagnosis, examples = compare_sets(datasets, classifier, automatic, replay, legacy)
    if len(comparisons) != 60 or len(diagnosis) != 111:
        raise ValueError(f"样本数不同 {len(comparisons)} / {len(diagnosis)}")
    args.out.mkdir(parents=True, exist_ok=True)
    write(args.out / "自动框回填逐图.csv", comparisons)
    write(args.out / "夜间卡车归因逐目标.csv", diagnosis)
    write(args.out / "卡车归因汇总.csv", list(summarize(diagnosis)))
    write(args.out / "整图回退复核.csv", examples)
    print(f"通过 {len(comparisons)} 张同框重放，完成 {len(diagnosis)} 个标注卡车归因。")


if __name__ == "__main__":
    main()
