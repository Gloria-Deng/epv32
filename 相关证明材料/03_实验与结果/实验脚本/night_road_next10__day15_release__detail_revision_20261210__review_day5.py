"""按相同 333 个原图框复算手工入口两种模式与第 5 天像素取景。"""
import argparse
import csv
import sys
import tarfile
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "traffic", "mio-tar", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    source = args.source.resolve()
    bench = source / "03_实验与结果/results/bench"
    fifth = bench / "night_road_next10/day5_crop_aspect"
    sys.path[:0] = [str(source / "tools"), str(bench / "road333_tight_crop_20261206")]
    from eval_cifar_flip import CLASSES, image_reference
    from road_preparation import RoadPreparation
    from run_tight_crop import direct_training_view
    from vehicle_locator import decoded_rgb
    from cifar_pixels import area_pixels, quantized_pixels

    _, classifier = image_reference(bench / "image_cifar102_adaptation_20261205/vehicle_selected", True)
    index = read(bench / "road333_attribution/road333_index.csv")
    targets = {r["target_id"]: r for r in read(bench / "night_road_next10/day1_data_split/targets.csv")}
    prepared = {name: RoadPreparation("aerial", road_box=(0, 0, 1, 1), road_box_mode=name) for name in ("legacy", "replay")}
    references = {}
    for name in ("pixel_training_1p24", "aerial_region"):
        with np.load(fifth / f"corrected_{name}_views.npz", allow_pickle=False) as data:
            references[name] = {key: data[key] for key in ("ids", "labels", "pixels", "scores")}
    with tarfile.open(args.mio_tar, "r:") as tar:
        wanted = {r["photo"] for r in index if r["source"] == "mio"}
        data = {Path(m.name).name: tar.extractfile(m).read() for m in tar
                if "/train/" in m.name and Path(m.name).name in wanted and m.isfile()}
    results = []
    for row in index:
        i = int(row["npz_index"])
        key = row["road_target_id"]
        target = targets[key]
        label = int(row["label"])
        box = tuple(float(target[n]) for n in ("left", "top", "width", "height"))
        encoded = data[row["photo"]] if row["source"] == "mio" else (args.traffic / row["photo"]).read_bytes()
        record = {"目标编号": key, "序号": i, "来源": row["source"], "文件名": row["photo"], "标注类别编号": label}
        with Image.open(BytesIO(encoded)) as image:
            rgb, _ = direct_training_view(decoded_rgb(image), box)
            direct = quantized_pixels(area_pixels(rgb.transpose(2, 0, 1)[None], 12))[0].transpose(1, 2, 0)
        pixels = {"pixel_training_1p24": direct}
        for mode, prep in prepared.items():
            prep.road_box = box
            pixels[mode], _ = prep.prepare(BytesIO(encoded), 12)
        for mode, pix in pixels.items():
            score = classifier(pix[None])[0]
            if key == "R097":
                print(key, mode, CLASSES[int(score.argmax())], " ".join(map(str, score)))
            record[mode + "正确"] = int(int(score.argmax()) == label)
            for refname, ref in references.items():
                if str(ref["ids"][i]) != key or int(ref["labels"][i]) != label:
                    raise ValueError("取样序号不同 " + key)
                record[mode + "输入等于" + refname] = int(np.array_equal(pix, ref["pixels"][i]))
                record[mode + "十分数等于" + refname] = int(np.array_equal(score, ref["scores"][i]))
        results.append(record)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print(len(results), len({(v["来源"], v["文件名"]) for v in results}))
    for mode in ("legacy", "replay", "pixel_training_1p24"):
        print(mode, sum(v[mode+"正确"] for v in results),
              sum(v[mode+"正确"] for v in results if v["来源"]=="traffic"),
              sum(v[mode+"输入等于aerial_region"] for v in results),
              sum(v[mode+"输入等于pixel_training_1p24"] for v in results))


if __name__ == "__main__":
    main()
