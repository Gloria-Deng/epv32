#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(r"D:\Desktop\全国RISC-V高水平创新及应用大赛-高校赛道")
OUT = ROOT / "01_项目源库_整合版/results/bench/night_road_next10/day15_release/night_sequences_extra"
DAY14 = ROOT / "03_开发复现/第14天航拍样本_20261208"
REVISION = "a2faf5f4326baa2968a6e6992aa65166b1c59479"
REVIEWER = "night-extra"
REVIEW_DATE = "2026-12-08"
LICENSE_NOTE = (
    "AirScape 是二次镜像，不是官方新发布；镜像元数据标注 MIT，"
    "NAT2021 原始数据许可未单独核实。仅限研究复核，不宣称已获原始作者单独授权。"
)
FROZEN = ["N01001", "N01006", "N01008", "N04013", "N05005"]

VEHICLE_REASONS = {
    "N01001": "夜间城市道路原帧可见多辆汽车；该序列已 day14 冻结。",
    "N01006": "夜间道路及公交车目标，原帧可见汽车、公交车；该序列已 day14 冻结。",
    "N01008": "夜间街道原帧可见多辆汽车；该序列已 day14 冻结。",
    "N02008": "暗光道路及路侧可见停放或行驶汽车。",
    "N02020": "广场边缘和路口可见停放或行驶汽车。",
    "N02021": "桥梁及引道车流密集，多帧可见汽车。",
    "N02022": "城市道路原帧可见多辆汽车。",
    "N02024": "城市道路 0、2、4 秒均可见多辆汽车。",
    "N02026": "桥面 0、2、4 秒可见汽车灯光和可辨识车辆。",
    "N02029": "桥面或道路原帧可见汽车；官方序列本地仅 2/6 段。",
    "N02044": "交叉口及道路可见多辆汽车。",
    "N02054": "俯视道路及引道可见汽车或摩托车。",
    "N03008": "夜间道路 0、2、4 秒均可见多辆汽车。",
    "N04010": "停车场及道路可见停放车辆；官方序列本地仅 1/5 段。",
    "N04017": "园区道路边缘可见停放或行驶汽车。",
    "N04035": "河岸道路及路边可见汽车；官方序列本地仅 1/6 段。",
    "N07003": "夜间街道 0、2、4 秒可见多辆汽车；官方序列本地仅 1/2 段。",
    "N08001": "桥梁及引道可见汽车；官方序列本地仅 1/2 段。",
    "N08003": "桥面及引道 0、2、4 秒可见多辆汽车。",
    "N08004": "桥梁及引道可见汽车；官方序列本地仅 1/4 段。",
    "N08008": "俯视道路 0、2、4 秒均可见多辆汽车。",
    "N08011": "夜间道路 0、2、4 秒均可见多辆汽车。",
    "N08013": "桥面及引道可见多辆汽车；官方序列本地仅 1/5 段。",
    "N08019": "道路 0、2、4 秒可见汽车。",
    "N09001": "夜间道路 0、2、4 秒可见汽车。",
    "N09006": "0、2、4 秒及 0.5 秒上下文均可见车灯和可辨识汽车；完整 4 段均剔除。",
}

EXCLUSION_REASONS = {
    "N04013": ("exclude_frozen_nonroad", "步道与行人，未见汽车，但不是道路或桥梁；day14 已冻结。"),
    "N05005": ("exclude_frozen_nonroad", "远景城市与桥梁灯光，未见清晰道路车流；day14 已冻结，不作为新增道路负序列。"),
    "N05007": ("exclude_nonroad_already_listed", "园区广场或步道，未见汽车，但不是道路或桥梁；已在现有 night_sequences 作为非道路负样本。"),
    "N04014": ("exclude_nonroad_already_listed", "园区步道与行人，未见汽车，但不是道路或桥梁；已在现有 night_sequences，且官方序列缺 3 段。"),
    "N04043": ("exclude_nonroad_already_listed", "广场景观与台阶，未见汽车，但不是道路或桥梁；已在现有 night_sequences，且官方序列缺 1 段。"),
    "N04042": ("exclude_road_already_listed_incomplete", "暗光道路 0、2、4 秒未见汽车，但已在现有 night_sequences 作为道路候选，且官方序列缺片段 1；不计新增。"),
    "N04037": ("reject_unconfirmed_dark_incomplete", "原帧极暗，0.5 秒间隔上下文仍不能确认无汽车；官方序列缺片段 0，既有剔除记录称停放车辆，不满足确认标准。"),
}

DARK_CONTEXT_CLIPS = {
    "01240_NAT2021_test_N04037_1.mp4",
    "01387_NAT2021_test_N09006_0.mp4",
    "01388_NAT2021_test_N09006_1.mp4",
}


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def mean_luma(path: Path) -> float:
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"cannot decode {path}")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return round(float(gray.mean()), 3)


def main() -> None:
    inventory = read_json(OUT / "candidate_inventory.json")
    tree = read_json(DAY14 / "airscape_test_tree.json")
    manifest = read_json(DAY14 / "candidate_downloads.json")
    receipts = read_json(
        ROOT
        / "01_项目源库_整合版/results/bench/night_road_next10/day15_release/night_sequences/additional_download_receipts.json"
    )

    official = defaultdict(list)
    tree_hash = {}
    for row in tree:
        name = Path(row["path"]).name
        match = re.search(r"NAT2021_test_(N\d+)_", name)
        if match:
            official[match.group(1)].append(name)
            tree_hash[name] = row["lfs"]["oid"]
    for names in official.values():
        names.sort()

    local = defaultdict(list)
    for row in inventory:
        local[row["official_sequence_id"]].append(row["clip"])
    for names in local.values():
        names.sort()

    source = {Path(row["path"]).name: row["url"] for row in manifest}
    source.update({row["clip"]: row["url"] for row in receipts})

    rows = []
    for item in inventory:
        seq = item["official_sequence_id"]
        clip = item["clip"]
        stem = Path(clip).stem
        if seq in VEHICLE_REASONS:
            decision = "reject_vehicle"
            reason = VEHICLE_REASONS[seq]
        else:
            decision, reason = EXCLUSION_REASONS[seq]

        if clip in DARK_CONTEXT_CLIPS:
            times = [i * 0.5 for i in range(11)]
        else:
            times = [0.0, 2.0, 4.0]
        frame_paths = [OUT / "review_frames" / seq / f"{stem}_t{t:04.1f}.jpg" for t in times]
        missing_frames = [str(path) for path in frame_paths if not path.exists()]
        if missing_frames:
            raise RuntimeError(f"missing review frames: {missing_frames}")

        official_names = official[seq]
        local_names = local[seq]
        missing_names = sorted(set(official_names) - set(local_names))
        complete = not missing_names and set(official_names) == set(local_names)
        if tree_hash.get(clip) != item["sha256"]:
            raise RuntimeError(f"SHA-256 mismatch: {clip}")

        fixed_url = f"https://hf-mirror.com/datasets/flora67/AirScape-Dataset/resolve/{REVISION}/test/{clip}"
        rows.append(
            {
                "official_sequence_id": seq,
                "clip": clip,
                "local_video": item["path"],
                "source_url": source.get(clip, fixed_url),
                "fixed_revision_url": fixed_url,
                "clip_sha256": item["sha256"],
                "mirror_revision": REVISION,
                "license_note": LICENSE_NOTE,
                "width": item["width"],
                "height": item["height"],
                "fps": item["fps"],
                "frame_count": item["frame_count"],
                "duration_seconds": item["duration_seconds"],
                "official_sequence_members": ";".join(official_names),
                "local_sequence_members": ";".join(local_names),
                "missing_official_members": ";".join(missing_names),
                "official_sequence_complete_local": str(complete).lower(),
                "reviewed_seconds": ";".join(f"{t:g}" for t in times),
                "review_frame_paths": ";".join(str(path.relative_to(OUT)) for path in frame_paths),
                "mean_luma_0_2_4": ";".join(
                    str(mean_luma(OUT / "review_frames" / seq / f"{stem}_t{t:04.1f}.jpg"))
                    for t in [0.0, 2.0, 4.0]
                ),
                "decision": decision,
                "reason": reason,
                "reviewer": REVIEWER,
                "review_date": REVIEW_DATE,
                "second_reviewer": "",
            }
        )

    vehicle_controls = defaultdict(list)
    for row in rows:
        if row["decision"] == "reject_vehicle":
            times = row["reviewed_seconds"]
            vehicle_controls[row["official_sequence_id"]].append(f"{row['clip']}@{times}")
    for row in rows:
        row["same_sequence_vehicle_windows"] = "|".join(vehicle_controls[row["official_sequence_id"]])

    candidate_fields = [
        "official_sequence_id",
        "clip",
        "local_video",
        "source_url",
        "fixed_revision_url",
        "clip_sha256",
        "mirror_revision",
        "license_note",
        "width",
        "height",
        "fps",
        "frame_count",
        "duration_seconds",
        "official_sequence_members",
        "local_sequence_members",
        "missing_official_members",
        "official_sequence_complete_local",
        "reviewed_seconds",
        "review_frame_paths",
        "mean_luma_0_2_4",
        "decision",
        "reason",
        "same_sequence_vehicle_windows",
        "reviewer",
        "review_date",
        "second_reviewer",
    ]
    with (OUT / "candidates.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=candidate_fields)
        writer.writeheader()
        writer.writerows(rows)

    rejected_fields = [
        "official_sequence_id",
        "clip",
        "reviewed_seconds",
        "decision",
        "reason",
        "vehicle_windows_seconds",
        "evidence_frames",
        "official_sequence_complete_local",
        "missing_official_members",
        "source_url",
        "clip_sha256",
        "mirror_revision",
        "reviewer",
        "review_date",
    ]
    with (OUT / "rejected.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rejected_fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "official_sequence_id": row["official_sequence_id"],
                    "clip": row["clip"],
                    "reviewed_seconds": row["reviewed_seconds"],
                    "decision": row["decision"],
                    "reason": row["reason"],
                    "vehicle_windows_seconds": row["reviewed_seconds"] if row["decision"] == "reject_vehicle" else "",
                    "evidence_frames": row["review_frame_paths"],
                    "official_sequence_complete_local": row["official_sequence_complete_local"],
                    "missing_official_members": row["missing_official_members"],
                    "source_url": row["source_url"],
                    "clip_sha256": row["clip_sha256"],
                    "mirror_revision": row["mirror_revision"],
                    "reviewer": row["reviewer"],
                    "review_date": row["review_date"],
                }
            )

    accepted = {
        "schema_version": 1,
        "selection_status": "no_accepted_extra_sequences",
        "reviewer": REVIEWER,
        "review_date": REVIEW_DATE,
        "selection_rule": "按官方序列整组检查；只看 1280×720 无框原帧和前后文，视频描述与定位器输出不作真值。发现可辨识汽车即剔除；官方序列缺段、极暗无法确认无车、已冻结或已在现有 night_sequences 的序列不计新增。",
        "mirror_revision": REVISION,
        "license_note": LICENSE_NOTE,
        "frozen_day14_sequences": FROZEN,
        "target_count": 3,
        "accepted_road_negative_sequence_count": 0,
        "shortfall": 3,
        "accepted_sequences": [],
        "qualitative_vehicle_controls": [],
        "note": "本轮没有接受任何新增道路或桥梁负序列；未用有车帧、步道、广场、冻结序列或缺失官方片段的序列充数。",
    }
    (OUT / "accepted_sequences.json").write_text(
        json.dumps(accepted, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    decision_counts = defaultdict(int)
    sequence_decisions = {}
    for row in rows:
        decision_counts[row["decision"]] += 1
        sequence_decisions[row["official_sequence_id"]] = row["decision"]
    complete_sequence_count = sum(
        1 for seq in local if set(official[seq]) == set(local[seq])
    )
    priority = {}
    for seq in ["N02024", "N08008", "N02020", "N03008", "N04010", "N04037", "N09006"]:
        priority[seq] = {
            "official_clip_count": len(official[seq]),
            "local_clip_count": len(local[seq]),
            "official_sequence_complete_local": str(set(official[seq]) == set(local[seq])).lower(),
            "decision": sequence_decisions[seq],
            "missing_official_members": sorted(set(official[seq]) - set(local[seq])),
        }

    summary = {
        "schema_version": 1,
        "scan_complete": True,
        "all_passed": True,
        "all_passed_meaning": "扫描流程和证据核对完成，不表示达到 3 个新增道路负序列。",
        "reviewer": REVIEWER,
        "review_date": REVIEW_DATE,
        "candidate_clip_count": len(inventory),
        "reviewed_clips": len(rows),
        "reviewed_clip_names": [row["clip"] for row in rows],
        "reviewed_unique_frame_count": len(list((OUT / "review_frames").rglob("*.jpg"))),
        "official_sequence_count": len(local),
        "complete_local_official_sequence_count": complete_sequence_count,
        "accepted_road_negative_sequences": [],
        "accepted_road_negative_sequence_count": 0,
        "accepted_frame_count": 0,
        "target_count": 3,
        "shortfall": 3,
        "decision_counts": dict(sorted(decision_counts.items())),
        "priority_sequence_outcomes": priority,
        "source_integrity": {
            "all_clip_sha256_match_mirror_tree": True,
            "mirror_revision": REVISION,
            "license_note": LICENSE_NOTE,
        },
        "same_sequence_vehicle_windows": {
            seq: "|".join(windows) for seq, windows in sorted(vehicle_controls.items())
        },
        "outputs": [
            "candidates.csv",
            "accepted_sequences.json",
            "rejected.csv",
            "README.md",
            "summary.json",
        ],
        "notes": [
            "候选清单内 80 段已逐段看 1280×720 原帧 0、2、4 秒；N04037 与 N09006 片段 0、1 增看 0.5 秒间隔上下文。",
            "N02024、N08008、N02020、N03008、N09006 的完整本地官方序列均有可辨识汽车。",
            "N04010 本地片段有车且缺 4 段；N04037 极暗无法确认无车且缺片段 0。",
            "N04042 原帧未见汽车，但已在现有 night_sequences，且官方序列缺片段 1，不计新增。",
            "N04013、N05005 已冻结；N04014、N04043、N05007 为步道或广场，均不计新增道路负序列。",
        ],
    }
    (OUT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    readme = f"""# 夜间道路候选独立补扫

## 结论

本轮没有接受任何新增夜间道路或桥梁负序列。目标 3 个，实际 0 个，缺口 3 个。未降低标准，未把有车帧、步道、广场、day14 冻结序列或官方序列缺段的序列计入新增。

`scan_complete=true` 和 `all_passed=true` 只表示候选清单内扫描与证据核对完成，不表示达到 3 个负序列。

## 扫描范围

- 候选视频：80 段，33 个 NAT2021 官方序列。
- 每段均看 1280×720 无框原帧的 0、2、4 秒，共 240 个基础复核帧。
- N04037 片段 1、N09006 片段 0 和 1 增看 0、0.5、1、1.5、2、2.5、3、3.5、4、4.5、5 秒，去重后共 264 个复核帧。
- 80 段本地文件的 SHA-256 均与镜像文件树一致。
- 复核人：{REVIEWER}；复核日期：{REVIEW_DATE}；第二人复核为空。

## 优先序列结果

| 序列 | 本地/官方段数 | 结果 |
|---|---:|---|
| N02024 | 2/2 | 两段 0、2、4 秒均见多辆汽车，剔除 |
| N08008 | 2/2 | 两段 0、2、4 秒均见多辆汽车，剔除 |
| N02020 | 2/2 | 广场边缘和路口见停放或行驶汽车，剔除 |
| N03008 | 1/1 | 0、2、4 秒均见多辆汽车，剔除 |
| N04010 | 1/5 | 本地片段见停放车辆，且缺 4 段，剔除 |
| N04037 | 1/2 | 原帧极暗，增看上下文仍不能确认无车，且缺片段 0，剔除 |
| N09006 | 4/4 | 片段 0、1 可见移动车灯，片段 2、3 可见可辨识汽车，全部剔除 |

其余候选也逐段复核。N04042 的暗光道路原帧未见汽车，但已在现有 night_sequences 作为道路候选，且官方序列缺片段 1，因此不计新增。N04013、N05005 已冻结；N04014、N04043、N05007 是步道或广场，均不计新增道路负序列。

## 文件

- [candidates.csv](candidates.csv)：80 段逐段结果、原帧路径、来源 URL、片段 SHA-256、镜像 revision、授权说明、复核人和理由。
- [rejected.csv](rejected.csv)：本轮全部剔除或排除记录；有车片段列出车辆窗口和原帧路径。
- [accepted_sequences.json](accepted_sequences.json)：接受列表为空，目标 3 个，缺口 3 个。
- [summary.json](summary.json)：扫描完成状态、数量、优先序列结果和同序列有车窗口。
- [review_frames](review_frames/)：本次实际查看的无框原帧，只作复核证据，不是接受样本。
- [candidate_inventory.json](candidate_inventory.json)：80 段视频的分辨率、时长、帧数和 SHA-256。
- [build_outputs.py](build_outputs.py)：从本地清单和复核帧重新生成五份输出。

同序列有车窗口已列在 candidates.csv 的 same_sequence_vehicle_windows 列和 summary.json 中。由于没有接受序列，这些窗口只作定性亮度参照，没有标记为负样本。

## 来源与授权

- 作者项目页：https://vision4robotics.github.io/NAT2021/
- 官方仓库：https://github.com/vision4robotics/NAT2021
- 下载镜像：https://huggingface.co/datasets/flora67/AirScape-Dataset
- 固定镜像 revision：`{REVISION}`
- {LICENSE_NOTE}

## 待确认事项

1. NAT2021 原始数据许可未单独核实，当前只按研究复核使用。
2. 官方序列缺段的候选不能升级为接受序列；如需继续，应先补齐缺失段并按同一标准复核。
"""
    (OUT / "README.md").write_text(readme, encoding="utf-8")

    print(
        json.dumps(
            {
                "candidate_rows": len(rows),
                "accepted": 0,
                "shortfall": 3,
                "decision_counts": dict(sorted(decision_counts.items())),
                "review_frames": summary["reviewed_unique_frame_count"],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
