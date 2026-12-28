"""Recompute the ordinary file measurements included in the delivery."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


DATA = Path(__file__).resolve().parent
METRICS = ("elapsed_ms", "prepare_ms", "board_request_ms")
OPEN_IMAGES = ("Open Images test", "Open Images validation")


def read_csv(name):
    with (DATA / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def stats(values):
    return float(np.median(values)), float(np.percentile(values, 95))


def source_stats(rows, framing, combined=None):
    groups = defaultdict(list)
    for row in rows:
        groups[row["来源"], row[framing]].append(row)
    if combined:
        groups["Open Images 两组合计", "原始 JPEG"] = [
            row for row in rows if row["来源"] in OPEN_IMAGES
        ]
    results = []
    for (source, image_format), requests in groups.items():
        successful = [row for row in requests if row.get("状态", "成功") == "成功"]
        result = {"来源": source, "取景与编码": image_format, "请求数": len(requests),
                  "成功": len(successful), "失败": len(requests) - len(successful)}
        for metric in METRICS:
            measured = [float(row[metric]) for row in successful]
            median, p95 = stats(measured) if measured else (None, None)
            result[f"{metric} 中位数"] = "" if median is None else f"{median:.5f}"
            result[f"{metric} P95"] = "" if p95 is None else f"{p95:.5f}"
        results.append(result)
    return results


def read_board_run(name):
    lines = (DATA / "交付方四组改前改后" / name).read_text(encoding="utf-8-sig").splitlines()
    rows = [json.loads(line) for line in lines if line.startswith("{")]
    return {row["input"]: row for row in rows}


def paired_stats(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["来源"], int(row["对照组"]), row["执行顺序"]].append(row)
    summary, details = [], []
    for (source, repeat, order), pairs in groups.items():
        prefix = "open_test" if source == OPEN_IMAGES[0] else "open_validation"
        names = {version: f"{prefix}_{number}_{version}.txt"
                 for number, version in enumerate(order, start=2 * repeat - 1)}
        old, new = (read_board_run(names[version]) for version in "AB")
        if set(old) != set(new) or set(old) != {row["文件名"] for row in pairs}:
            raise ValueError(f"文件对应不一致：{source} 第 {repeat} 组")
        summary_row = {"来源": source, "对照组": repeat, "执行顺序": order, "配对数": len(pairs)}
        for row in pairs:
            filename = row["文件名"]
            left, right = old[filename], new[filename]
            for metric in METRICS:
                if (float(row[f"原版 {metric}"]), float(row[f"候选 {metric}"])) != (left[metric], right[metric]):
                    raise ValueError(f"请求耗时与原件不一致：{source} 第 {repeat} 组 {filename}")
            details.append({"来源": source, "对照组": repeat, "文件名": filename,
                            "原版原件": names["A"], "提速版原件": names["B"],
                            **{f"{side}{label}": item[key] if key != "scores" else " ".join(map(str, item[key]))
                               for side, item in (("原版", left), ("提速版", right))
                               for key, label in (("label", "预测"), ("cycles", "周期"),
                                                  ("passes", "遍数"), ("scores", "十分数"))},
                            "两侧输出相同": int(all(left[key] == right[key]
                                                    for key in ("label", "cycles", "passes", "scores")))})
        for metric in METRICS:
            original = [float(row[f"原版 {metric}"]) for row in pairs]
            updated = [float(row[f"候选 {metric}"]) for row in pairs]
            delta = [b - a for a, b in zip(original, updated, strict=True)]
            for name, values in (("原版", original), ("提速版", updated), ("逐文件提速版减原版", delta)):
                median, p95 = stats(values)
                summary_row[f"{name} {metric} 中位数"] = f"{median:.5f}"
                summary_row[f"{name} {metric} P95"] = f"{p95:.5f}"
            summary_row[f"原版 P95 减提速版 P95 {metric}"] = f"{stats(original)[1] - stats(updated)[1]:.5f}"
        summary_row["输出一致数"] = sum(row["两侧输出相同"] for row in details[-len(pairs):])
        summary.append(summary_row)
    return summary, details


def markdown_table(rows, columns):
    return ["| " + " | ".join(columns) + " |",
            "| " + " | ".join("---" for _ in columns) + " |",
            *("| " + " | ".join(str(row[key]) for key in columns) + " |" for row in rows)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    old = source_stats(read_csv("逐请求结果.csv"), "取景与文件", combined=True)
    independent = source_stats(read_csv("提速版独立逐请求.csv"), "取景", combined=True)
    paired, details = paired_stats(read_csv("同文件配对.csv"))
    columns = ("来源", "取景与编码", "成功", "失败", "elapsed_ms 中位数", "elapsed_ms P95")
    lines = ["# 普通文件整请求复算", "", "耗时单位为毫秒，P95 采用线性插值。", ""]
    for name, table in (("原入口五行来源统计", old), ("提速版独立验收五行来源统计", independent)):
        write_csv(args.out / f"{name}.csv", table)
        lines += [f"## {name}", "", *markdown_table(table, columns), ""]
    write_csv(args.out / "四组实板对照.csv", paired)
    write_csv(args.out / "同文件两侧返回.csv", details)
    lines += ["## 原发布的四组实板对照", "",
              *markdown_table(paired, ("来源", "对照组", "配对数", "原版 elapsed_ms P95",
                                       "提速版 elapsed_ms P95", "原版 P95 减提速版 P95 elapsed_ms",
                                       "逐文件提速版减原版 elapsed_ms 中位数", "输出一致数")), ""]
    if (DATA / "覆盖来源逐请求.csv").is_file():
        coverage = read_csv("覆盖来源逐请求.csv")
        table = source_stats(coverage, "取景与编码")
        total = source_stats([{**row, "来源": "全部已测来源", "取景与编码": "各来源实际取景与编码"}
                              for row in coverage], "取景与编码")
        write_csv(args.out / "覆盖来源整请求统计.csv", table + total)
        lines += ["## 扩展测量覆盖及合计", "", *markdown_table(table + total, columns), ""]
    (args.out / "普通文件性能复算.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
