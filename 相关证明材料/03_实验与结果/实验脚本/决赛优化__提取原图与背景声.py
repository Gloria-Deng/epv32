"""从原资料中只取本次计时的 896 张 JPEG 和连续语音的三段背景声。"""
import argparse
import csv
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "data"))
from 恢复复现数据 import DEFAULT_CLOUD, inputs, restore


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--to", type=Path, required=True, help="新输出目录，按 jpeg 和 noise 存放")
    parser.add_argument("--cloud", type=Path, default=DEFAULT_CLOUD, help="CIE高校目录")
    args = parser.parse_args()
    photo_table = (REPO / "03_实验与结果/results/finals/experience/jpeg/measurements.csv")
    with photo_table.open(encoding="utf-8-sig", newline="") as f:
        photo_names = {r["file"] for r in csv.DictReader(f)}
    groups = inputs()
    tasks = [
        ("jpeg", ["epv32_source_robustness_20261205", "epv32_resolution_20261205"], photo_names),
        ("noise", ["epv32_firmware_inference"],
         {"1-100210-A-36.wav", "2-106072-A-36.wav", "2-106073-A-36.wav"}),
    ]
    for kind, sources, needed in tasks:
        by_name = {}
        for source in sources:
            for row in groups[source]:
                name = Path(row["相对文件"]).name
                if name in needed:
                    by_name[name] = {**row, "相对文件": name}
        if needed - by_name.keys():
            raise FileNotFoundError(sorted(needed - by_name.keys()))
        restore(kind, list(by_name.values()), args.to, args.cloud)
        print(kind, len(by_name), args.to / kind)


if __name__ == "__main__":
    main()
