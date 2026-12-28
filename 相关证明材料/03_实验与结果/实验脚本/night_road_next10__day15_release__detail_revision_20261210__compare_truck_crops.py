"""Compare the actual TrafficNight detections and annotated crops with the same classifier."""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from review_paths import read_rows, write_rows


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
BENCH = ROOT / "03_实验与结果/results/bench"
sys.path[:0] = [str(ROOT / "tools"), str(BENCH / "image_vehicle_locator_20261205")]
from aerial_crop import aerial_detail, aerial_region_geometry
from cifar_pixels import area_pixels
from eval_cifar_flip import CLASSES, image_reference
from road_preparation import RoadPreparation
from vehicle_locator import decoded_rgb
from vehicle_matching import assign_unique, iou_xyxy


def annotation(row):
    x, y, w, h = (float(row[k]) for k in ("left", "top", "width", "height"))
    return dict(row, x1=x, y1=y, x2=x+w, y2=y+h)


def marked_box(target):
    x1, y1, x2, y2 = (float(target[key]) for key in ("x1", "y1", "x2", "y2"))
    return x1, y1, x2-x1, y2-y1


def vehicle_mask(path, photo, target):
    labels = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    index = int(target["annotation_id"].rsplit("_J", 1)[1])-1
    points = [(x*photo.width/labels["imageWidth"], y*photo.height/labels["imageHeight"])
              for x, y in labels["shapes"][index]["points"]]
    mask = Image.new("RGB", photo.size)
    ImageDraw.Draw(mask).polygon(points, fill="white")
    return mask


def occupancy(mask, box):
    _, mark, bounds = aerial_region_geometry(mask.size, box, "replay")
    image = aerial_detail(mask, mark, .20, bounds=bounds)
    coverage = area_pixels(image.transpose(2, 0, 1)[None], 12)[0, 0] / 255
    return float(coverage.sum()), int(np.count_nonzero(coverage >= .5))


def serialized(values):
    return " ".join(str(int(v)) for v in values.flat)


def record_view(record, view, pixels, scores, box, mask):
    if mask is None:
        area = majority = ""
    else:
        area, majority = occupancy(mask, box)
    first = int(scores.argmax())
    record.update({f"{view}{key}": value for key, value in (
        ("原图框", " ".join(map(str, box))), ("432个输入分量", serialized(pixels)),
        ("十个分数", serialized(scores)), ("第一名", CLASSES[first]),
        ("汽车分数", int(scores[1])), ("卡车分数", int(scores[9])),
        ("最高非车辆分数", max(int(scores[i]) for i in range(len(scores)) if i not in (1, 9))),
        ("卡车减第一名分数", int(scores[9]) - int(scores[first])),
        ("目标轮廓等效像素", f"{area:.5f}" if mask is not None else area),
        ("至少一半为目标的像素数", majority),
    )})


def prepare(path, preparation, classify, box=None):
    if box is not None:
        preparation.road_box = box
    with path.open("rb") as stream:
        pixels, _ = preparation.prepare(stream, 12)
    return pixels, classify(pixels[None])[0]


def targets_and_controls(args):
    data = BENCH / "night_road_next10/day1_data_split"
    frames = {(row["source"], row["photo"]): row for row in read_rows(data / "frames.csv")}
    truth = defaultdict(list)
    for row in read_rows(data / "annotations.csv"):
        truth[row["frame_id"]].append(annotation(row))
    selected = [row for row in read_rows(HERE / "既有卡车选项逐图.csv")
                if row["模式"] == "航拍指定卡车" and row["来源或序列"] == "traffic" and row["实际选中卡车编号"]]
    for row in selected:
        frame = frames["traffic", row["文件名"]]
        expected = row["实际选中卡车编号"]
        yield "选中的TrafficNight卡车", frame["date"], args.traffic / frame["photo"], expected, "truck", truth[frame["frame_id"]], row["芯片参考预测"]
    for row in read_rows(HERE / "对照样本.csv"):
        frame = frames["traffic", row["文件名"]]
        yield row["类别"], frame["date"], args.traffic / frame["photo"], row["标注编号"], row["定位配置"], truth[frame["frame_id"]], row["预测"]
    image_id = "b23f7012-fab06dac-0000201"
    refs = [row for row in read_rows(HERE / "六序列/独立官方车辆标注.csv") if row["image_id"] == image_id]
    yield "BDD准确框对照", "", args.bdd / "b23f7012-fab06dac/0000200.jpg", "00117879", "formal", refs, ""


def compare(args):
    _, classify = image_reference(BENCH / "image_cifar102_adaptation_20261205/vehicle_selected", True)
    locators = {"truck": RoadPreparation("aerial", aerial_visdrone_model=args.aerial_model, aerial_target="truck", threads=2),
                "generic": RoadPreparation("aerial", aerial_visdrone_model=args.aerial_model, threads=2),
                "formal": RoadPreparation("aerial", threads=2)}
    replay = RoadPreparation("aerial", road_box=(0., 0., 1., 1.), road_box_mode="replay")
    rows, examples = [], []
    for kind, date, path, expected, mode, truth, reference in targets_and_controls(args):
        locator = locators[mode]
        pixels, scores = prepare(path, locator, classify)
        selection = locator.last_selection
        detected = selection["chosen_pixels"] if selection["found"] else None
        matches = assign_unique([{"output_id": "0", "box": detected}], truth, box_format="xywh") if detected else []
        owner = matches[0]["annotation_id"] if matches else ""
        if reference and CLASSES[int(scores.argmax())] != reference:
            raise ValueError(f"检测分类与既有结果不符 {path}")
        if kind != "BDD准确框对照" and owner not in expected.split(";"):
            raise ValueError(f"目标归属与参照不同 {path} {owner} {expected}")
        target_id = owner if owner in expected.split(";") and owner else expected
        target = next((item for item in truth if item["annotation_id"] == target_id), None)
        with Image.open(path) as image:
            photo = decoded_rgb(image)
            mask = vehicle_mask(path, photo, target) if target and date else None
        best_iou = max((iou_xyxy(detected, item, box_format="xywh") for item in truth), default=0.) if detected else 0.
        row = {"材料": kind, "日期": date, "文件名": path.name, "可选定位配置": mode,
               "目标标注编号": target_id, "实际选中标注编号": owner, "有有效检测框": int(bool(detected)),
               "检测框最大标注IoU": f"{best_iou:.8f}",
               "检测框对本目标IoU": f"{iou_xyxy(detected, target, box_format='xywh'):.8f}" if detected and target else ""}
        if detected:
            repeated, repeated_scores = prepare(path, replay, classify, detected)
            if not np.array_equal(repeated, pixels) or not np.array_equal(repeated_scores, scores):
                raise ValueError(f"检测框未能原样回填 {path}")
            record_view(row, "检测框", repeated, repeated_scores, detected, mask)
        else:
            record_view(row, "检测框", pixels, scores, (), None)
        if target:
            marked = marked_box(target)
            labeled, labeled_scores = prepare(path, replay, classify, marked)
            record_view(row, "标注框", labeled, labeled_scores, marked, mask)
        else:
            labeled = labeled_scores = None
            record_view(row, "标注框", np.array([]), np.zeros(10, dtype=int), (), None)
            for key in row:
                if key.startswith("标注框"):
                    row[key] = ""
        if kind == "选中的TrafficNight卡车":
            examples.append((path.name[4:-4], pixels, labeled, row["检测框第一名"], row["标注框第一名"]))
        row["改变输入分量数"] = int(np.count_nonzero(pixels != labeled)) if labeled is not None else ""
        rows.append(row)
    if len(examples) != 17:
        raise ValueError(f"卡车样本应为17个，复现 {len(examples)} 个")
    return rows, examples


def contact_sheet(examples, output):
    columns = 3
    sheet = Image.new("RGB", (columns*250, ((len(examples)+columns-1)//columns)*145), "white")
    draw = ImageDraw.Draw(sheet)
    for i, (name, detected, marked, first, second) in enumerate(examples):
        x, y = (i % columns)*250, (i // columns)*145
        draw.text((x+3,y+4),name,fill="black")
        for j, (pixels, title) in enumerate(((detected, "Detected " + first), (marked, "Marked " + second))):
            rgb = np.clip(np.rint((pixels.astype(float)+127)*255/254),0,255).astype(np.uint8)
            image = Image.fromarray(rgb).resize((108,108),Image.Resampling.NEAREST)
            sheet.paste(image,(x+3+120*j,y+20))
            draw.text((x+3+120*j,y+129),title,fill="black")
    sheet.save(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("traffic", "bdd", "aerial-model", "out"):
        parser.add_argument("--"+name, required=True, type=Path)
    args = parser.parse_args()
    rows, examples = compare(args)
    args.out.mkdir(parents=True, exist_ok=True)
    write_rows(args.out / "17个卡车及对照样本.csv", rows)
    contact_sheet(examples, args.out / "17个卡车检测框与标注框输入.png")
    print(f"完成 {len(examples)} 个真卡车和 {len(rows)-len(examples)} 个对照的逐图比较。")


if __name__ == "__main__":
    main()
