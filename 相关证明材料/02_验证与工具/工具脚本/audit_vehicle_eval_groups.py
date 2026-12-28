#!/usr/bin/env python3
"""Audit independent vehicle-evaluation groups and existing locator box errors."""

from __future__ import annotations

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = Path("E:/codexproject/epv32_diverse_truck_sources_20261205")
DEFAULT_FIXED = Path("E:/codexproject/epv32_fixed_vehicle_20261205")
DEFAULT_LOCATOR = Path("E:/codexproject/epv32_vehicle_locator_20261205")
DEFAULT_LATENCY = Path("E:/codexproject/epv32_vehicle_latency_20261205")
DEFAULT_OUT = ROOT / "03_实验与结果/results/bench/image_vehicle_eval_groups_20261205"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def as_int(value: str) -> int:
    return int(float(value))


def collect_groups(args: argparse.Namespace) -> tuple[list[dict], list[Path]]:
    rows: list[dict] = []
    inputs: list[Path] = []

    mio_split = args.data_root / "mio_splits.csv"
    mio_source = args.fixed_root / "mio/training.csv"
    mio_rows = read_csv(mio_split)
    mio_detail = {row["photo"]: row for row in read_csv(mio_source)}
    for row in mio_rows:
        detail = mio_detail[row["photo"]]
        rows.append({
            "source": "MIO-TCD",
            "partition": row["split"],
            "group_type": "photo_camera_unknown",
            "group_id": f"MIO-TCD|{row['split']}|photo|{row['photo']}",
            "photo": row["photo"],
            "label": as_int(row["label"]),
            "class_name": row["class_name"],
            "area": detail.get("area", ""),
            "detail": detail.get("original_label", ""),
        })
    inputs.extend((mio_split, mio_source))

    for partition in ("training", "development", "held"):
        path = args.night_root / "views" / partition / "order.csv"
        records = [row for row in read_csv(path)
                   if row["source"] == "TrafficNight" and row["mode"] == "marked"]
        for row in records:
            label = as_int(row["label"])
            rows.append({
                "source": "TrafficNight",
                "partition": partition,
                "group_type": "date_frame",
                "group_id": f"TrafficNight|{partition}|date_frame|{row['group']}|{row['frame']}",
                "photo": row["photo"],
                "label": label,
                "class_name": {1: "car", 9: "truck"}.get(label, f"class_{label}"),
                "area": row.get("area", ""),
                "detail": f"date={row['group']};frame={row['frame']};target={row['target']}",
            })
        inputs.append(path)

    for name, path in (
        ("AAU", args.fixed_root / "aau/evaluation.csv"),
        ("Tallinn", args.fixed_root / "tallinn/evaluation.csv"),
    ):
        for row in read_csv(path):
            label = as_int(row["label"])
            rows.append({
                "source": name,
                "partition": "evaluation",
                "group_type": "sequence",
                "group_id": f"{name}|evaluation|sequence|{row['sequence']}",
                "photo": row["photo"],
                "label": label,
                "class_name": {1: "car", 9: "truck"}.get(label, f"class_{label}"),
                "area": row.get("area", ""),
                "detail": f"location={row.get('group', '')};sequence={row['sequence']}",
            })
        inputs.append(path)

    for partition, filename in (("development", "development.csv"), ("holdout", "bdd_held.csv")):
        path = args.locator_root / "sets" / filename
        for row in read_csv(path):
            label = as_int(row["label"])
            rows.append({
                "source": "BDD100K",
                "partition": partition,
                "group_type": "video",
                "group_id": f"BDD100K|{partition}|video|{row['group']}",
                "photo": row["photo"],
                "label": label,
                "class_name": {1: "car", 9: "truck"}.get(label, f"class_{label}"),
                "area": row.get("area", ""),
                "detail": row.get("road_and_time", ""),
            })
        inputs.append(path)

    path = args.locator_root / "sets/a2d2.csv"
    for row in read_csv(path):
        label = as_int(row["label"])
        rows.append({
            "source": "A2D2",
            "partition": "evaluation",
            "group_type": "sequence",
            "group_id": f"A2D2|evaluation|sequence|{row['sequence']}",
            "photo": row["photo"],
            "label": label,
            "class_name": {1: "car", 9: "truck"}.get(label, f"class_{label}"),
            "area": row.get("area", ""),
            "detail": f"frame={row.get('frame', '')}",
        })
    inputs.append(path)

    path = args.locator_root / "sets/iruvd.csv"
    for row in read_csv(path):
        label = as_int(row["label"])
        rows.append({
            "source": "IRUVD",
            "partition": "evaluation",
            "group_type": "photo_video_unknown",
            "group_id": f"IRUVD|evaluation|photo|{row['photo']}",
            "photo": row["photo"],
            "label": label,
            "class_name": {1: "car", 9: "truck"}.get(label, f"class_{label}"),
            "area": row.get("area", ""),
            "detail": row.get("group", ""),
        })
    inputs.append(path)

    path = args.latency_root / "sets/fresh_bdd.csv"
    for row in read_csv(path):
        label = as_int(row["label"])
        rows.append({
            "source": "BDD100K-fresh",
            "partition": "holdout",
            "group_type": "video",
            "group_id": f"BDD100K-fresh|holdout|video|{row['group']}",
            "photo": row["photo"],
            "label": label,
            "class_name": {1: "car", 9: "truck"}.get(label, f"class_{label}"),
            "area": row.get("area", ""),
            "detail": f"{row.get('scene', '')} / {row.get('time', '')}",
        })
    inputs.append(path)
    return rows, inputs


def summarize_groups(rows: list[dict]) -> list[dict]:
    grouped: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for row in rows:
        grouped[(row["source"], row["partition"], row["group_type"])].append(row)
    summary = []
    for (source, partition, group_type), items in sorted(grouped.items()):
        sizes = Counter(row["group_id"] for row in items)
        labels = Counter(row["label"] for row in items)
        both = sum(1 for group in {row["group_id"] for row in items}
                   if {row["label"] for row in items if row["group_id"] == group} == {1, 9})
        values = sorted(sizes.values())
        summary.append({
            "source": source,
            "partition": partition,
            "group_type": group_type,
            "rows": len(items),
            "unique_groups": len(sizes),
            "singleton_groups": sum(size == 1 for size in values),
            "min_group_size": values[0],
            "median_group_size": median(values),
            "max_group_size": values[-1],
            "cars": labels[1],
            "trucks": labels[9],
            "groups_with_both_classes": both,
        })
    return summary


def audit_locator(path: Path) -> tuple[list[dict], dict]:
    rows = read_csv(path)
    output = []
    counts = Counter()
    for row in rows:
        cropped = row["cropped"].strip().lower() == "true"
        coverage = float(row["locator_coverage"])
        confidence = float(row["confidence"])
        counts[(row["source"], "cropped" if cropped else "fallback")] += 1
        if cropped and coverage < 0.5:
            counts[(row["source"], "low_overlap_candidate")] += 1
            output.append({
                "source": row["source"],
                "photo": row["photo"],
                "group": row["group"],
                "label": row["label"],
                "confidence": row["confidence"],
                "locator_coverage": row["locator_coverage"],
                "reason": "selected vehicle box overlaps annotated main vehicle below 0.5",
                "status": "needs_manual_review",
            })
    summary = {
        "rows": len(rows),
        "by_source": {},
        "verified_empty_boxes": 0,
        "verified_nonvehicle_boxes": 0,
        "note": "Low-overlap detections are review candidates, not verified empty/non-vehicle labels.",
    }
    for source in sorted({key[0] for key in counts}):
        summary["by_source"][source] = {
            "cropped": counts[(source, "cropped")],
            "fallback": counts[(source, "fallback")],
            "low_overlap_candidates": counts[(source, "low_overlap_candidate")],
        }
    return output, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--fixed-root", type=Path, default=DEFAULT_FIXED)
    parser.add_argument("--night-root", type=Path, default=Path("E:/codexproject/epv32_night_vehicle_20261205"))
    parser.add_argument("--locator-root", type=Path, default=DEFAULT_LOCATOR)
    parser.add_argument("--latency-root", type=Path, default=DEFAULT_LATENCY)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    rows, inputs = collect_groups(args)
    group_summary = summarize_groups(rows)
    locator_path = args.locator_root / "yolox_context_eval/board_per_photo.csv"
    locator_rows, locator_summary = audit_locator(locator_path)
    inputs.append(locator_path)

    args.out.mkdir(parents=True, exist_ok=True)
    group_fields = ["source", "partition", "group_type", "group_id", "photo", "label", "class_name", "area", "detail"]
    write_csv(args.out / "groups.csv", group_fields, rows)
    write_csv(args.out / "group_summary.csv", list(group_summary[0]), group_summary)
    locator_fields = ["source", "photo", "group", "label", "confidence", "locator_coverage", "reason", "status"]
    write_csv(args.out / "locator_box_candidates.csv", locator_fields, locator_rows)

    manifest = {
        "inputs": [{"path": str(path.resolve()), "sha256": sha256(path)} for path in inputs],
        "rows": len(rows),
        "groups": len({row["group_id"] for row in rows}),
        "locator": locator_summary,
    }
    (args.out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    lines = [
        "# 车辆评估分组与定位框审计",
        "",
        "本页只审计已有本地评估表，不训练模型、不选择阈值，也不把低置信度框冒充已核实负样本。",
        "",
        "## 独立分组",
        "",
        "| 来源 | 划分 | 分组方式 | 标注框/图 | 独立组 | 单组 | 汽车 | 卡车 |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in group_summary:
        lines.append(
            f"| {row['source']} | {row['partition']} | {row['group_type']} | {row['rows']} | "
            f"{row['unique_groups']} | {row['singleton_groups']} | {row['cars']} | {row['trucks']} |"
        )
    lines.extend([
        "",
        "MIO-TCD 只有照片名，没有相机或视频编号，因此只能按照片分组，不能声称相机独立。IRUVD 同样没有视频组信息。",
        "TrafficNight 按日期与帧分组；同一帧的多个车辆框不会重复计作独立拍摄。AAU、Tallinn、A2D2 和 BDD100K 按已有 sequence/video 字段分组。",
        "",
        "## 实际定位器输出",
        "",
        f"既有 YOLOX 逐图表共 {locator_summary['rows']} 行。选中框与主车标注框交并比低于 0.5 的候选共 {len(locator_rows)} 个，已列入 `locator_box_candidates.csv`，仍需人工复核。",
        "",
        "| 来源 | 实际裁取 | 回退普通取景 | 低重叠候选 |",
        "| --- | ---: | ---: | ---: |",
    ])
    for source, values in locator_summary["by_source"].items():
        lines.append(f"| {source} | {values['cropped']} | {values['fallback']} | {values['low_overlap_candidates']} |")
    lines.extend([
        "",
        "当前没有带人工核实的空框或非车辆框标签，故 `verified_empty_boxes=0`、`verified_nonvehicle_boxes=0`。下一步应从新拍摄组中人工标注这些负样本，再把相邻帧和同车连续框放入同一组；不得用模型自己的低置信度框代替真值。",
        "",
        "## 复跑",
        "",
        "```powershell",
        "python -B tools/audit_vehicle_eval_groups.py",
        "```",
        "",
        "输入文件 SHA-256、逐图分组和定位框候选分别保存在 `manifest.json`、`groups.csv` 与 `locator_box_candidates.csv`。",
    ])
    (args.out / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {len(rows)} rows, {len({row['group_id'] for row in rows})} groups, {len(locator_rows)} locator candidates")
    print(args.out / "README.md")


if __name__ == "__main__":
    main()
