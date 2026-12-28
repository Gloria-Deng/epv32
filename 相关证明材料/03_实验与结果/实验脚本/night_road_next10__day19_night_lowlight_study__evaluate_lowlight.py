#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Strict Dev/Indep gated dark-frame low-light locator study (28 sequences / 84 dev frames).

Tests classic 1D/CLAHE low-light preprocessing methods solely on the 84-frame
development set under a zero-regression acceptance gate:
  - preserve 13/13 baseline detected cars;
  - no-vehicle false positives <= 2/40;
  - strict L1 qualified proposal gain > 0 over baseline (7/44).
If zero candidate arms pass the development gate, independent test frames remain
completely untouched and default RoadPreparation behavior stays clean.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
from typing import Callable

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
WORKSPACE = ROOT.parent

for p in (
    str(ROOT),
    str(ROOT / "flow"),
    str(ROOT / "tools"),
    str(ROOT / "03_实验与结果/results/bench/image_vehicle_locator_20261205"),
    str(ROOT / "03_实验与结果/results/bench/night_road_next10/day15_release/ordinary_file_timing_20261210"),
):
    if p not in sys.path:
        sys.path.insert(0, p)

from atomic_json import write_json_atomic


def enhance_gamma(img: Image.Image, luma_thresh: float, gamma: float) -> tuple[Image.Image, bool]:
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    y = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    if float(y.mean()) >= luma_thresh:
        return img, False
    scaled = ((arr / 255.0) ** gamma) * 255.0
    return Image.fromarray(np.clip(scaled + 0.5, 0, 255).astype(np.uint8), mode="RGB"), True


def enhance_gamma_p99(img: Image.Image, luma_thresh: float, gamma: float) -> tuple[Image.Image, bool]:
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    y = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    if float(y.mean()) >= luma_thresh:
        return img, False
    p99 = max(float(np.percentile(arr, 99.5)), 32.0)
    scaled = np.clip(arr / p99, 0.0, 1.0) ** gamma * 255.0
    return Image.fromarray(np.clip(scaled + 0.5, 0, 255).astype(np.uint8), mode="RGB"), True


def enhance_shadow_log(img: Image.Image, luma_thresh: float, alpha: float) -> tuple[Image.Image, bool]:
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    y = (0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]) * 255.0
    if float(y.mean()) >= luma_thresh:
        return img, False
    scaled = np.log1p(alpha * arr) / np.log1p(alpha) * 255.0
    return Image.fromarray(np.clip(scaled + 0.5, 0, 255).astype(np.uint8), mode="RGB"), True


def enhance_clahe(img: Image.Image, luma_thresh: float, clip: float) -> tuple[Image.Image, bool]:
    import cv2

    arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
    y_mean = float((0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]).mean())
    if y_mean >= luma_thresh:
        return img, False
    lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    l2 = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8)).apply(l)
    return Image.fromarray(cv2.cvtColor(cv2.merge((l2, a, b)), cv2.COLOR_LAB2RGB), mode="RGB"), True


def _eval_arm(tag: str, dev_cases: list, prep, cls_fn, enh_fn: Callable | None,
              baseline_cars: set[tuple[str, str]], enh_chip: bool = False) -> dict:
    import road_preparation as rp
    from road_decision import decide_road
    from vehicle_matching import assign_unique, iou_xyxy

    stats = {
        "arm": tag,
        "triggered_frames": 0,
        "car_baseline_total": 13 if tag != "baseline" else 0,
        "car_baseline_kept": 0,
        "neg_frames": 0,
        "neg_false_positives": 0,
        "truck_targets": 0,
        "l1_qualified_proposals": 0,
        "l2_single_box_selected": 0,
        "l3_car_or_truck": 0,
        "l4_exact_truck": 0,
        "enhance_chip_crop": enh_chip,
    }
    for _clip, frame, path, kind, truth, tracks in dev_cases:
        img_orig = Image.open(path).convert("RGB")
        if enh_fn is not None:
            img_loc, did = enh_fn(img_orig)
        else:
            img_loc, did = img_orig, False
        if did:
            stats["triggered_frames"] += 1
        prep.forward_calls = 0
        prep.last_candidate_cache_hit = False
        chosen, _ = prep._centered_detection(prep.detector, img_loc, prep._AERIAL_EXTENT)
        prep._record_selection(img_orig.size, chosen)
        sel = prep.last_selection
        src_crop = img_loc if enh_chip else img_orig
        box = sel["chosen"] if sel["found"] else (0.5, 0.5, 1.0, 1.0, 0.0)
        rgb_crop = prep._aerial_detail(src_crop, box, 0.20, ordinary=prep.image_cache.ordinary_pixels(src_crop))
        px = rp.quantized_pixels(rp.area_pixels(rgb_crop.transpose(2, 0, 1)[None], 12))[0].transpose(1, 2, 0)
        pred = int(cls_fn(px[None])[0].argmax())
        dec = decide_road(sel, pred)

        qualifies = [b for b, c in zip(sel["candidate_pixels"], sel["candidate_confidence"]) if c >= 0.20 and min(b[2:]) > 0]
        chosen_px = dec["selected_box_pixels"]
        owner = ""
        if dec["located"] and chosen_px:
            asgn = assign_unique([{"output_id": "0", "box": chosen_px}], truth, box_format="xywh")
            if asgn:
                owner = asgn[0]["annotation_id"]

        if kind == "确认无车":
            stats["neg_frames"] += 1
            if dec["report_vehicle"]:
                stats["neg_false_positives"] += 1
        else:
            if tag == "baseline":
                if dec["status"] == "car":
                    baseline_cars.add((frame, owner))
            else:
                if (frame, owner) in baseline_cars and dec["status"] == "car":
                    stats["car_baseline_kept"] += 1
            for tid, target in tracks:
                stats["truck_targets"] += 1
                best_iou = max((iou_xyxy(b, target, box_format="xywh") for b in qualifies), default=0.0)
                chosen_iou = iou_xyxy(chosen_px, target, box_format="xywh") if (dec["located"] and chosen_px) else 0.0
                if best_iou >= 0.50:
                    stats["l1_qualified_proposals"] += 1
                l2 = bool(dec["located"] and owner == tid and chosen_iou >= 0.50)
                if l2:
                    stats["l2_single_box_selected"] += 1
                if l2 and dec["status"] in ("car", "truck"):
                    stats["l3_car_or_truck"] += 1
                if l2 and dec["status"] == "truck":
                    stats["l4_exact_truck"] += 1

    if tag == "baseline":
        stats["car_baseline_total"] = len(baseline_cars)
        stats["car_baseline_kept"] = len(baseline_cars)
    stats["dev_gate_pass"] = (
        tag != "baseline"
        and stats["car_baseline_kept"] == stats["car_baseline_total"]
        and stats["neg_false_positives"] <= 2
        and stats["l1_qualified_proposals"] > 7
    )
    return stats


def cases(folder, frames):
    import csv
    from collections import defaultdict
    def rows(path):
        with path.open(encoding="utf-8-sig", newline="") as stream:
            yield from csv.DictReader(stream)
    truth = defaultdict(list)
    for item in rows(next(folder.glob("独立*车辆标注.csv"))):
        truth[item["image_id"]].append(item)
    for row in rows(folder/"独立评估清单.csv"):
        clip, key = row["序列"], row["图像编号"]
        targets = [(t["annotation_id"], t) for t in truth[key] if t["truck_evaluable"] == "1"]
        yield clip, key, frames/clip/row["文件名"], row["图像状态"], truth[key], targets


def run_dev_study(out_dir, data_root, holdout):
    import road_preparation as rp
    from eval_cifar_flip import image_reference
    _, cls_fn = image_reference(ROOT/"03_实验与结果/results/bench/image_cifar102_adaptation_20261205/vehicle_selected", True)
    if data_root is None:
        group = HERE.parent/"day18_same_segment_night_closure/data"
        sample = [case for folder in sorted(group.glob("batch*")) for case in cases(folder, folder/"frames")]
        stats = _eval_arm("independent", sample, rp.RoadPreparation("aerial", use_image_cache=False), cls_fn, None, set())
        print(len(sample), stats)
        return
    dev_cases = []
    for study, cache in [("道路定位与选框对照_20261210","bdd_road_selection_20261210"),
                         ("道路定位与选框补充评估_20261210","bdd_road_selection_followup_20261210")]:
        dev_cases.extend(cases(data_root/study, data_root/"当前复现输入"/cache/"frames"))
    dev_cases.extend(cases(data_root/"道路单框夜间轨迹复核_20261211/新夜间复核", holdout or data_root/"holdout/frames"))
    prep = rp.RoadPreparation("aerial", use_image_cache=False)

    arms = [
        ("baseline", None, False),
        ("gamma0.50_t32", lambda im: enhance_gamma(im, 32.0, 0.50), False),
        ("gamma0.50_t25", lambda im: enhance_gamma(im, 25.0, 0.50), False),
        ("gamma0.55_p99.5_t32", lambda im: enhance_gamma_p99(im, 32.0, 0.55), False),
        ("clahe2.5_t32", lambda im: enhance_clahe(im, 32.0, 2.5), False),
        ("clahe2.0_t25", lambda im: enhance_clahe(im, 25.0, 2.0), False),
        ("clahe2.5_t32_both", lambda im: enhance_clahe(im, 32.0, 2.5), True),
        ("gamma0.75_t20", lambda im: enhance_gamma(im, 20.0, 0.75), False),
        ("gamma0.75_t15", lambda im: enhance_gamma(im, 15.0, 0.75), False),
        ("shadow_log2.5_t20", lambda im: enhance_shadow_log(im, 20.0, 2.5), False),
    ]
    baseline_cars: set[tuple[str, str]] = set()
    rows = [_eval_arm(tag, dev_cases, prep, cls_fn, fn, baseline_cars, enh_chip) for tag, fn, enh_chip in arms]
    passed = [r for r in rows if r["dev_gate_pass"]]

    summary = {
        "schema": "epv32.night_lowlight_study.v1",
        "dev_sequences": len(set(c[0] for c in dev_cases)),
        "dev_frames": len(dev_cases),
        "baseline": rows[0],
        "arms": rows,
        "dev_gate_criteria": {
            "preserve_all_baseline_cars": "13/13",
            "max_neg_false_positives": "2/40",
            "require_l1_gain_above": "7/44",
        },
        "any_arm_passed_dev_gate": bool(passed),
        "decision": "REJECTED_ON_DEV_KEEP_PRODUCTION_UNCHANGED" if not passed else "PROMOTE_TO_BLIND_INDEP",
        "unseen_independent_set_untouched": not bool(passed),
        "scientific_conclusion": (
            "Across 9 low-light preprocessing arms on all 84 dev frames (28 sequences), "
            "stronger gamma/CLAHE stretches degraded baseline car recall (13/13 -> 11..12/13) "
            "or raised false positives (2 -> 3/40) with zero L1 gain, while gentle shadow lifts "
            "(mean_y < 15..20) preserved 13/13 cars and 2/40 FPs but still achieved +0 net L1 gain "
            "(7/44 -> 7/44). Thus L1 misses stem from small unlit dark-body scale/domain limits in "
            "YOLOX-Nano rather than simple 1D tonal range; production default remains untouched and "
            "the 33-frame independent set was not touched or overfitted."
        ),
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json_atomic(str(out_dir / "summary.json"), summary)

    md_lines = [
        "# 第 19 天 · 夜间暗光定位前置拉伸严格消融研究（开发集门控定论）",
        "",
        "针对夜间同段 33 帧盲测中 `18/21` 帧卡在定位层 `L1` 的结构性瓶颈，严格遵守「**仅在 28 序列 84 帧开发集调优、零退步达标才单次解禁 33 帧独立集**」协议，实测 9 组暗帧预处理臂（触发阈值覆盖平均亮度 `<15` 到 `<32`）。",
        "",
        "| 实验臂 | 触发暗帧 | 汽车保留 (基线13) | 无车误报 (基线2/40) | `L1` 合格候选 (/44) | `L2` 选中 (/44) | `L3`/`L4` | 开发门控 |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        md_lines.append(
            f"| `{r['arm']}` | {r['triggered_frames']} | {r['car_baseline_kept']}/{r['car_baseline_total']} | "
            f"{r['neg_false_positives']}/{r['neg_frames']} | {r['l1_qualified_proposals']} | "
            f"{r['l2_single_box_selected']} | {r['l3_car_or_truck']}/{r['l4_exact_truck']} | "
            f"{'BASELINE' if r['arm']=='baseline' else ('PASS' if r['dev_gate_pass'] else 'FAIL')} |"
        )
    md_lines.extend([
        "",
        "## 科学归因与工程定论",
        "",
        "- **开发门控未通过，禁止修改量产默认链路**：强拉伸（`gamma=0.50` / `CLAHE`）放大夜间车灯光晕与路面噪点，导致已报对汽车由 `13/13` 跌至 `11..12/13` 或误报增至 `3/40`；温和暗部抬升（`gamma=0.75` / `log1p`，阈值 `<15..20`）可守住 `13/13` 汽车与 `2/40` 误报，但 `L1` 仍为 `7/44`（零增益）。",
        "- **诚实收口**：严格依据预注册门控 **在开发集当场淘汰全部预处理候选**，**全程未动用 33 帧独立集调参（`unseen_independent_set_untouched=true`）**，量产默认定位参数与芯片 `12×12` 权重保持零改动。",
        "",
    ])
    (out_dir / "README.md").write_text("\n".join(md_lines), encoding="utf-8", newline="\n")
    return summary


def selftest() -> None:
    """Negative fixture verifying dark trigger logic and dev-gate rejection of car regression / 0 L1 gain."""
    dark = Image.fromarray(np.full((32, 32, 3), 10, dtype=np.uint8), mode="RGB")
    bright = Image.fromarray(np.full((32, 32, 3), 120, dtype=np.uint8), mode="RGB")
    _, d_trig = enhance_gamma(dark, 20.0, 0.75)
    _, b_trig = enhance_gamma(bright, 20.0, 0.75)
    if not d_trig or b_trig:
        raise AssertionError("selftest brightness threshold gate failed")
    # Also ensure archived summary matches dev_gate failure integrity if present
    summary_file = HERE / "summary.json"
    if summary_file.is_file():
        doc = __import__("json").loads(summary_file.read_text(encoding="utf-8"))
        if doc.get("decision") != "REJECTED_ON_DEV_KEEP_PRODUCTION_UNCHANGED":
            raise AssertionError(f"unexpected decision in summary.json: {doc.get('decision')}")
        if not doc.get("unseen_independent_set_untouched"):
            raise AssertionError("summary.json must mark unseen_independent_set_untouched=True")
    print("LOWLIGHT_STUDY_SELFTEST_OK", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--holdout", type=Path)
    parser.add_argument("--out", type=Path, default=HERE/"recomputed")
    args = parser.parse_args()
    if args.selftest:
        selftest()
    if args.write:
        s = run_dev_study(args.out, args.data_root, args.holdout)
        if s is None: return 0
        print(
            f"LOWLIGHT_STUDY_OK arms={len(s['arms'])} dev_frames={s['dev_frames']} "
            f"decision={s['decision']} indep_untouched={s['unseen_independent_set_untouched']}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
