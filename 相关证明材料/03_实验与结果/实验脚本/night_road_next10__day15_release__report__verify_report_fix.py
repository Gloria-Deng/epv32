#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""核对压缩后的设计报告：官方篇幅、Markdown/Word 同源、一手汇总与附件精度。"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import unicodedata
import zipfile
from contextlib import redirect_stdout
from pathlib import Path
from statistics import median, quantiles
from tempfile import TemporaryDirectory

import pymupdf
from docx import Document
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph
from lxml import etree

REPORT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = REPORT_DIR.parents[4]
MD_PATH = PROJECT_ROOT / "docs" / "参赛项目设计报告.md"
DOCX_PATH = PROJECT_ROOT / "docs" / "参赛项目设计报告.docx"
APPENDIX_PATH = PROJECT_ROOT / "docs" / "附件A_缺陷与门禁台账.md"
TXT_PATH = REPORT_DIR / "report_fix_final_docx.txt"
TIMING_SUMMARY = PROJECT_ROOT / "03_实验与结果/results/bench/night_road_next10/day15_release/timing/results/summary.json"
JOINT_SUMMARY = PROJECT_ROOT / "03_实验与结果/results/bench/night_road_next10/day15_release/joint_measurement/results/summary.json"
ENTRY_SUMMARY = PROJECT_ROOT / "03_实验与结果/results/bench/night_road_next10/day15_release/entry_validation/summary.json"
BITSTREAM_VERIFICATION = PROJECT_ROOT / "03_实验与结果/results/bench/night_road_next10/day15_release/bitstream_rebuild/verification.json"
BITSTREAM_BOARD_SUMMARY = PROJECT_ROOT / "03_实验与结果/results/bench/night_road_next10/day15_release/bitstream_rebuild/board_validation/summary.json"
SCORING_SUMMARY = PROJECT_ROOT / "03_实验与结果/results/bench/night_road_next10/day15_release/scoring/validation_summary.json"
MULTI_OBJECT_SUMMARY = PROJECT_ROOT / "03_实验与结果/results/bench/night_road_next10/day15_release/multi_object/summary.json"
NIGHT_SEQUENCE_SUMMARY = PROJECT_ROOT / "03_实验与结果/results/bench/night_road_next10/day15_release/night_sequences/review_summary.json"
NIGHT_FRAMES_REVIEWED = PROJECT_ROOT / "03_实验与结果/results/bench/night_road_next10/day15_release/night_sequences/frames_reviewed.csv"
NIGHT_EXTRA_SUMMARY = PROJECT_ROOT / "03_实验与结果/results/bench/night_road_next10/day15_release/night_sequences_extra/summary.json"
REQUEST_PAIRED = PROJECT_ROOT / "03_实验与结果/results/bench/night_road_next10/day15_release/request_optimization/results/paired_analysis.json"
REQUEST_ARCHIVED_PAIRED = PROJECT_ROOT / "03_实验与结果/results/bench/night_road_next10/day15_release/request_optimization/results_day17_four_round/paired_analysis.json"
REQUEST_CURRENT_PAIRED = PROJECT_ROOT / "03_实验与结果/results/bench/night_road_next10/day15_release/request_optimization/results_day18_four_round/paired_analysis.json"
REQUEST_SUMMARY = PROJECT_ROOT / "03_实验与结果/results/bench/night_road_next10/day15_release/request_optimization/results/summary.json"
REQUEST_OUTPUT = PROJECT_ROOT / "03_实验与结果/results/bench/night_road_next10/day15_release/request_optimization/results/output_validation.json"
FILE_REQUESTS = REPORT_DIR.parent / "ordinary_file_timing_20261210/覆盖来源逐请求.csv"
FROZEN_SUMMARY = PROJECT_ROOT / "03_实验与结果/results/bench/night_road_next10/day15_release/night_frozen_evaluation/summary.json"
FROZEN_GROUPS = PROJECT_ROOT / "03_实验与结果/results/bench/night_road_next10/day15_release/night_frozen_evaluation/group_summary.csv"
ROAD_PER_IMAGE = PROJECT_ROOT / "03_实验与结果/results/bench/night_road_next10/day14_road_scoring/per_image_unique.csv"
ROAD_INTEGER_PER_IMAGE = PROJECT_ROOT / "03_实验与结果/results/bench/night_road_next10/day14_road_scoring/integer_rule_per_image.csv"
ROAD_PER_TARGET = PROJECT_ROOT / "03_实验与结果/results/bench/night_road_next10/day14_road_scoring/per_target_unique.csv"
ROAD_INTEGER_PER_TARGET = PROJECT_ROOT / "03_实验与结果/results/bench/night_road_next10/day14_road_scoring/integer_rule_per_target.csv"
OFFICIAL_TEMPLATE = PROJECT_ROOT / "赛题" / "官方模板全文.md"
FIGURE_REGISTRY = PROJECT_ROOT / "docs" / "附图" / "registry.json"
PDF_PATH = REPORT_DIR / "参赛项目设计报告.pdf"
OUT_PATH = REPORT_DIR / "report_fix_checks.json"

NS = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
HAN = re.compile(r"[\u4e00-\u9fff]")
HEADING = re.compile(r"^(?:#{1,4}\s+)?(?:[一二三四五六七八九十]、|\d+\.\d+\s+)")
IMAGE_LINE = re.compile(r"^!\[[^\]]*\]\([^)]+\)$")
TABLE_SEPARATOR = re.compile(r"^\s*\|?[\s:\-\|]+\|[\s:\-\|]*$")


def compact(text: str) -> str:
    return re.sub(r"\s+", "", text)


def section(text: str, start: str, end: str | None = None) -> str:
    value = text.split(start, 1)[1]
    if end:
        value = value.split(end, 1)[0]
    return value


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def road_attribution() -> dict:
    """按正式定位和候选整数规则分别重算冻结 BDD 成绩。"""
    configurations = (
        ("formal", "oldloc_oldcls", ROAD_PER_IMAGE, ROAD_PER_TARGET),
        ("integer_candidate", "oldloc_integer", ROAD_INTEGER_PER_IMAGE, ROAD_INTEGER_PER_TARGET),
    )
    result = {}
    for label, combo, image_path, target_path in configurations:
        images = [row for row in read_csv_rows(image_path)
                  if row["combo"] == combo and row["source"] == "BDD100K MOT 2020"
                  and row["vehicle_status"] == "vehicle"]
        targets = [row for row in read_csv_rows(target_path)
                   if row["combo"] == combo and row["source"] == "BDD100K MOT 2020"]
        truck_rows = [row for row in targets if row["evaluation_class"] == "truck"]
        truck_tracks = {(row["official_sequence_id"], row["annotation_id"]) for row in truck_rows}
        correct_truck_tracks = {(row["official_sequence_id"], row["annotation_id"])
                                for row in truck_rows if int(row["unique_and_correct"])}
        result[label] = {
            "combo": combo,
            "bdd_vehicle_frames": len(images),
            "reported_vehicle_frames": sum(int(row["reported_vehicle"]) for row in images),
            "vehicle_targets": len(targets),
            "selected_and_correct_targets": sum(int(row["unique_and_correct"]) for row in targets),
            "truck_tracks": len(truck_tracks),
            "correct_truck_tracks": len(correct_truck_tracks),
            "per_image_source": str(image_path),
            "per_target_source": str(target_path),
        }
    return result


def body_han(text: str, markdown: bool = False) -> int:
    """统计可见正文汉字；标题和图片替代文本不计，表格可见文字计入。"""
    kept = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or HEADING.match(stripped):
            continue
        if markdown and (IMAGE_LINE.match(stripped) or TABLE_SEPARATOR.match(stripped)):
            continue
        kept.append(line)
    return len(HAN.findall("\n".join(kept)))


def docx_visible_text(path: Path) -> str:
    """按文档顺序回读段落和表格，避免把表格误排到正文之后。"""
    doc = Document(path)
    lines = []
    for child in doc.element.body.iterchildren():
        if child.tag == qn("w:p"):
            text = Paragraph(child, doc).text
            if text.strip():
                lines.append(text)
        elif child.tag == qn("w:tbl"):
            table = Table(child, doc)
            for row in table.rows:
                lines.append(" | ".join(cell.text.replace("\n", " ") for cell in row.cells))
    return "\n".join(lines)


def word_matches_source(visible_text: str) -> bool:
    """用项目的排版程序生成临时 Word，按阅读顺序核对正文、表格和插图。"""
    def illustrations(path):
        document = Document(path)
        return [document.part.related_parts[node.get(qn("r:embed"))].blob
                for node in document.element.body.xpath(".//a:blip") if node.get(qn("r:embed"))]

    with TemporaryDirectory() as folder:
        generated = Path(folder) / "report.docx"
        env = {**os.environ, "DOCX_SRC": str(MD_PATH), "DOCX_DST": str(generated)}
        subprocess.run([sys.executable, "-X", "utf8", "-B", str(PROJECT_ROOT / "02_验证与工具/flow/build_docx.py")],
                       cwd=PROJECT_ROOT, env=env, check=True, stdout=subprocess.DEVNULL)
        return (docx_visible_text(generated) == visible_text
                and illustrations(generated) == illustrations(DOCX_PATH))


def pdf_matches_word() -> bool:
    """核对 PDF 中各段正文的顺序及表格单元格的文字。"""
    def normalized(value):
        return "".join(unicodedata.normalize("NFKC", value).split()).replace("\u00ad", "")

    document = Document(DOCX_PATH)
    with pymupdf.open(PDF_PATH) as pdf, redirect_stdout(sys.stderr):
        printable = normalized("".join(page.get_text() for page in pdf))
        position = 0
        for paragraph in document.paragraphs:
            wanted = normalized(paragraph.text)
            if wanted:
                start = printable.find(wanted, position)
                if start < 0:
                    return False
                position = start + len(wanted)
        cells = {normalized(cell.text) for table in document.tables for row in table.rows for cell in row.cells}
        missing = {cell for cell in cells if cell and cell not in printable}
        for page in pdf:
            if not missing:
                break
            # 按表格位置读取可还原上标等跨排版片段的文字。
            for table in page.find_tables().tables:
                for row in table.extract():
                    missing.difference_update(normalized(cell) for cell in row if cell)
        return not missing


def structure(path: Path) -> dict:
    with zipfile.ZipFile(path) as package:
        bad_member = package.testzip()
        xml_names = [name for name in package.namelist() if name.endswith((".xml", ".rels"))]
        for name in xml_names:
            etree.fromstring(package.read(name))
        root = etree.fromstring(package.read("word/document.xml"))
    return {
        "zip_bad_member": bad_member,
        "xml_members_parsed": len(xml_names),
        "paragraphs": len(root.xpath(".//w:p", namespaces=NS)),
        "tables": len(root.xpath(".//w:tbl", namespaces=NS)),
        "drawings": len(root.xpath(".//w:drawing", namespaces=NS)),
        "sections": len(root.xpath(".//w:sectPr", namespaces=NS)),
    }


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    md = MD_PATH.read_text(encoding="utf-8")
    appendix = APPENDIX_PATH.read_text(encoding="utf-8")
    official = OFFICIAL_TEMPLATE.read_text(encoding="utf-8")
    txt = docx_visible_text(DOCX_PATH)
    TXT_PATH.write_text(txt + "\n", encoding="utf-8")
    timing = json.loads(TIMING_SUMMARY.read_text(encoding="utf-8"))
    joint = json.loads(JOINT_SUMMARY.read_text(encoding="utf-8"))
    entry = json.loads(ENTRY_SUMMARY.read_text(encoding="utf-8"))
    bitstream = json.loads(BITSTREAM_VERIFICATION.read_text(encoding="utf-8"))
    bitstream_board = json.loads(BITSTREAM_BOARD_SUMMARY.read_text(encoding="utf-8"))
    scoring = json.loads(SCORING_SUMMARY.read_text(encoding="utf-8"))
    multi_object = json.loads(MULTI_OBJECT_SUMMARY.read_text(encoding="utf-8"))
    night_sequences = json.loads(NIGHT_SEQUENCE_SUMMARY.read_text(encoding="utf-8"))
    night_extra = json.loads(NIGHT_EXTRA_SUMMARY.read_text(encoding="utf-8"))
    request_paired = json.loads(REQUEST_PAIRED.read_text(encoding="utf-8"))
    request_archived_paired = json.loads(REQUEST_ARCHIVED_PAIRED.read_text(encoding="utf-8"))
    request_current_paired = json.loads(REQUEST_CURRENT_PAIRED.read_text(encoding="utf-8"))
    request_summary = json.loads(REQUEST_SUMMARY.read_text(encoding="utf-8"))
    request_output = json.loads(REQUEST_OUTPUT.read_text(encoding="utf-8"))
    frozen = json.loads(FROZEN_SUMMARY.read_text(encoding="utf-8"))
    with FROZEN_GROUPS.open(encoding="utf-8-sig", newline="") as stream:
        frozen_groups = list(csv.DictReader(stream))
    with NIGHT_FRAMES_REVIEWED.open(encoding="utf-8-sig", newline="") as stream:
        night_frames = list(csv.DictReader(stream))
    accepted_night_frames = [row for row in night_frames if row["review_status"] == "passed"]
    accepted_vehicle_frames = sum(row["reviewed_vehicle_status"] == "vehicle" for row in accepted_night_frames)
    accepted_no_vehicle_frames = sum(row["reviewed_vehicle_status"] == "no_vehicle" for row in accepted_night_frames)
    road = road_attribution()
    formal_road = road["formal"]
    integer_road = road["integer_candidate"]
    nat_road_negative = next(row for row in frozen_groups
                             if row["config"] == "production_night" and row["max_objects"] == "1"
                             and row["group"] == "road_no_vehicle")
    nat_road_negative_false_frames = int(nat_road_negative["reported"])
    nat_road_negative_total_frames = int(nat_road_negative["frames"])

    md_summary = section(md, "## 一、项目摘要", "## 二、设计背景")
    md_body = section(md, "## 二、设计背景")
    txt_summary = section(txt, "一、项目摘要", "二、设计背景")
    txt_body = section(txt, "二、设计背景")
    md_test = section(md, "## 五、方案测试及总结")
    txt_test = section(txt, "五、方案测试及总结")
    md_counts = {
        "summary_han": body_han(md_summary, markdown=True),
        "test_summary_han": body_han(md_test, markdown=True),
    }
    docx_counts = {
        "summary_han": body_han(txt_summary),
        "test_summary_han": body_han(txt_test),
    }

    new_full = timing["full_new_resident"]
    old_full = timing["archived_old"]
    paired = timing["paired_old_new_independent"]
    new_joint = joint["configs"]["new_night_resident"]
    old_joint = joint["configs"]["old_night_independent"]
    simulation_counts = {
        tier: {
            "total": len(item["checks"]),
            "passed": sum(bool(value) for value in item["checks"].values()),
        }
        for tier, item in bitstream["simulations"].items()
    }
    simulation_current12_phrase = (
        f"current12 仿真 {simulation_counts['current12']['passed']}/{simulation_counts['current12']['total']}"
    )
    simulation_current10_phrase = (
        f"current10 {simulation_counts['current10']['passed']}/{simulation_counts['current10']['total']}"
    )
    new_mean = new_full["image_cycles"]["mean"]
    old_mean = old_full["image_cycles"]["mean"]
    cycle_delta = old_mean - new_mean
    reduction_pct = cycle_delta / old_mean * 100
    cycle_us = cycle_delta / 30.30303

    required_in_summary = [
        "自研", "RV32IM", "20 条自定义指令", "20 个 128 位向量寄存器",
        "AutoTile", "INT8", "图像分类", "语音关键词识别", "车辆分类",
        "23,645 张", "12×12 单遍", "分类结果相同", "4.73%",
        "20/333", "34/333", "9 个有候选", "5 个被选中", "0 个车型正确",
        "电脑定位与准备", "12 张 NAT 图",
    ]
    required_in_body = [
        "20/333", "5/225", "34/333", "10/225",
        "9 个有合适候选", "5 个被正式选中", "0 个车型正确",
        "36,511.5793", "36,516", "34,783.5793", "34,784", "34,788",
        "1,728", "4.73%", "12 张 NAT 图三档各 60 次连续道路请求",
        "23.96585", "27.16230", "19.41895", "10.20845", "4.34955", "1.14794",
        "all_sources.npz", "23,645 张", "逐图十分数零差异",
        "第二层平均由 19,135 降至 17,407 周期",
        "64 张同输入旧/新独立配对也每张少 1,728 周期、十分数零差异",
        "57.0 μs", "连接与含固件装载的首图另计",
        "整请求中位 4.247 ms、P95 6.281 ms", "22,749 个输入是 32×32 PNG",
        "896 张 Open Images 原始 JPEG 的整请求 P95 为 20.335 ms", "覆盖来源逐请求.csv", "附件 A.43",
        "双缓冲异步流水线", "不先改 8×8 卷积",
        "12.0799/13.1707", "4.4073/5.2241", "24/24 组变快",
        "18.6890/28.9609", "15.4171/24.2990", "31/36 组变快",
        "分类分数全同", "连续不同图无重复命中，不宣称收益",
        "0、1、2、3 个有效框分别为 28、0、8、12 对", "0 框整图分类一次",
        "中位分别省 1.406 ms、2.871 ms", "10 对有效单框另行统计", "整请求中位慢 0.087 ms",
        "108 行与交付逐字段一致", "K=1/2/3 认对 2/4/5",
        "普通航拍认对 3/5/6", "分类 8/11/13 次", "错误框 2/4/5",
        "附件 A.42",
        "Vivado 2026.1", simulation_current12_phrase, simulation_current10_phrase, "96/96 张",
        "默认仍为单框", "认对 2/5/6", "旧中心优先单框为 4/24",
        "20 次定位前向", "约 882 ms", "新增认对 0", "新增无车误报 0", "不默认启用",
        "N05007", "8 个序列、18 帧、37 个框", "35 汽车、1 公交、1 卡车",
        "10 张有车、8 张无车", "N04042", "尚缺 4 个",
        "补扫 80 个片段、264 张原帧", "当前不能据此估计跨场景误报",
        "YOLOX-Nano", "正式十分类", "0.76 搜索区",
        f"正式定位配正式十分类报车 {formal_road['reported_vehicle_frames']} 张",
        f"候选整数规则报车 {integer_road['reported_vehicle_frames']} 张",
        f"{formal_road['truck_tracks']} 条卡车轨迹中的任何一条",
        f"{formal_road['selected_and_correct_targets']}/{formal_road['vehicle_targets']} 个车辆目标",
        "有车分对 4/24", "误报 1/3", f"道路负样本出现无有效框误报（{nat_road_negative_false_frames}/{nat_road_negative_total_frames}）",
        "附件 A.40", "附件 A.41",
    ]
    required_anywhere = ["5×3 首层", "4×4 第二层", "bias 复用", "只读权重缓冲"]
    forbidden_anywhere = [
        "15/333", "27/333", "夜间 0/225", "夜间 74 个目标没有合适候选",
        "冻结 BDD 有车图只报 5/16",
        "原图准确紧裁", "尚待实测", "尚待同策略实测", "跨场景误报已解决",
    ]

    checks: dict[str, bool] = {}
    for label, text in (("md_summary", md_summary), ("docx_summary", txt_summary)):
        joined = compact(text)
        for phrase in required_in_summary:
            checks[f"{label}:{phrase}"] = compact(phrase) in joined
    for label, text in (("md_body", md_body), ("docx_body", txt_body)):
        joined = compact(text)
        for phrase in required_in_body:
            checks[f"{label}:{phrase}"] = compact(phrase) in joined
    for label, text in (("md", md), ("docx", txt), ("report_and_appendix", md + "\n" + appendix)):
        joined = compact(text)
        for phrase in required_anywhere:
            checks[f"{label}:{phrase}"] = compact(phrase) in joined
        for phrase in forbidden_anywhere:
            checks[f"{label}:absent:{phrase}"] = compact(phrase) not in joined

    checks["official:summary_about_200"] = "项目摘要（200字左右）" in official
    checks["official:test_limit_2000"] = "方案测试及总结（2000字以内）" in official
    checks["length:md_summary"] = 160 <= md_counts["summary_han"] <= 260
    checks["length:docx_summary"] = 160 <= docx_counts["summary_han"] <= 260
    checks["length:md_test_summary"] = md_counts["test_summary_han"] <= 2000
    checks["length:docx_test_summary"] = docx_counts["test_summary_han"] <= 2000
    checks["length:md_docx_summary_equal"] = md_counts["summary_han"] == docx_counts["summary_han"]
    checks["length:md_docx_test_equal"] = md_counts["test_summary_han"] == docx_counts["test_summary_han"]
    for heading in ("一、项目摘要", "二、设计背景", "三、设计方案", "四、技术创新点", "五、方案测试及总结"):
        checks[f"section:md:{heading}"] = heading in md
        checks[f"section:docx:{heading}"] = heading in txt
    checks["appendix:history_sections"] = "A.40 第 15 天八来源芯片计算全精度与计时范围" in appendix and "A.41 第 14 至 15 天历史复测、位流重建与道路详细结果" in appendix
    checks["appendix:timing_scope"] = "八来源普通文件实板计时见 A.43" in appendix
    checks["appendix:request_and_frozen"] = "A.42 普通请求优化与冻结夜间样本复算" in appendix
    with FILE_REQUESTS.open(encoding="utf-8-sig", newline="") as stream:
        ordinary = list(csv.DictReader(stream))
    elapsed = [float(row["elapsed_ms"]) for row in ordinary]
    jpeg = [float(row["elapsed_ms"]) for row in ordinary if row["来源"].startswith("Open Images")]
    checks["source:ordinary_files"] = len(elapsed) == 23645 and len(jpeg) == 896 and len(elapsed) - len(jpeg) == 22749
    checks["source:ordinary_files_median"] = round(median(elapsed), 3) == 4.247
    checks["source:ordinary_files_p95"] = round(quantiles(elapsed, n=100, method="inclusive")[94], 3) == 6.281
    checks["source:ordinary_jpeg_p95"] = round(quantiles(jpeg, n=100, method="inclusive")[94], 3) == 20.335
    checks["appendix:ordinary_files"] = all(text in appendix for text in
        ("A.43 八来源普通文件逐请求实板计时", "4.24700 | 6.28100", "13.94000 | 20.33500", FILE_REQUESTS.name))

    checks["source:timing_all_passed"] = timing["all_passed"] is True
    checks["source:timing_images"] = timing["images"] == timing["full_rows"] == 23645
    checks["source:timing_policy"] = timing["policy"] == "single pass, adaptive=False, 12-by-12, same frozen arrays and archived score order"
    checks["source:new_correct"] = new_full["correct"] == 12863
    checks["source:new_score_mismatches"] = new_full["score_mismatches"] == 0
    checks["source:new_mean"] = math.isclose(new_mean, 34783.57927680271, rel_tol=0, abs_tol=1e-8)
    checks["source:new_median"] = new_full["image_cycles"]["median"] == 34784
    checks["source:new_p95"] = new_full["image_cycles"]["p95"] == 34788
    checks["source:old_correct"] = old_full["correct"] == 12863
    checks["source:old_mean"] = math.isclose(old_mean, 36511.57927680271, rel_tol=0, abs_tol=1e-8)
    checks["source:old_p95"] = old_full["image_cycles"]["p95"] == 36516
    checks["source:conv2"] = new_full["conv2_cycles"]["mean"] == 17407 and old_full["conv2_cycles"]["mean"] == 19135
    checks["source:paired"] = paired["images"] == 64 and paired["cycle_delta"]["min"] == paired["cycle_delta"]["max"] == 1728 and paired["score_mismatches"] == 0
    checks["source:cycle_delta"] = math.isclose(cycle_delta, 1728, rel_tol=0, abs_tol=1e-8)
    checks["source:reduction_pct"] = round(reduction_pct, 2) == 4.73
    checks["source:cycle_us"] = round(cycle_us, 1) == 57.0
    checks["source:joint_all_passed"] = joint["all_passed"] is True and joint["comparison_all_passed"] is True
    checks["source:joint_scope"] = joint["frames"] == 12 and joint["repeats"] == 5 and new_joint["requests"] == 60
    checks["source:whole_request"] = math.isclose(new_joint["whole_request_ms"]["median"], 23.965849948581308, rel_tol=0, abs_tol=1e-10) and math.isclose(new_joint["whole_request_ms"]["p95"], 27.162295038579032, rel_tol=0, abs_tol=1e-10)
    checks["source:prepare"] = math.isclose(new_joint["prepare_ms"]["median"], 19.41895001800731, rel_tol=0, abs_tol=1e-10)
    checks["source:locate"] = math.isclose(new_joint["locate_ms"]["median"], 10.208449966739863, rel_tol=0, abs_tol=1e-10)
    checks["source:board_request"] = math.isclose(new_joint["board_request_ms"]["median"], 4.349549999460578, rel_tol=0, abs_tol=1e-10)
    checks["source:board_compute"] = math.isclose(new_joint["board_compute_ms"]["median"], 1.14793801147938, rel_tol=0, abs_tol=1e-10)
    checks["source:old_whole_request"] = math.isclose(old_joint["whole_request_ms"]["median"], 25.176200026180595, rel_tol=0, abs_tol=1e-10)
    checks["source:first_request"] = math.isclose(joint["first_requests"][2]["whole_request_ms"], 40.07160000037402, rel_tol=0, abs_tol=1e-10)
    checks["source:connection"] = math.isclose(joint["connections"][2]["connect_ms"], 27454.557099961676, rel_tol=0, abs_tol=1e-8)
    checks["source:eight_sources"] = len(timing["by_source"]) == 8 and sum(row["images"] for row in timing["by_source"]) == 23645 and sum(row["correct"] for row in timing["by_source"]) == 12863
    appendix_digits = appendix.replace(",", "")
    for row in timing["by_source"]:
        name = row["source"]
        mean = str(row["image_cycles"]["mean"])
        checks[f"appendix:source:{name}:mean_raw"] = mean in appendix_digits
        checks[f"appendix:source:{name}:counts"] = f'| {row["images"]:,} | {row["correct"]:,} |' in appendix
    checks["appendix:aggregate_mean_raw"] = str(new_mean) in appendix_digits

    checks["source:entry_all_passed"] = entry["all_passed"] is True and len(entry["cases"]) == 8
    checks["source:entry_sizes"] = [case.get("input_size") for case in entry["cases"][:3]] == [12, 12, 10]
    checks["source:entry_resident"] = [case.get("prefer_resident") for case in entry["cases"][:3]] == [True, False, True]
    checks["source:bitstream_all_passed"] = bitstream["all_checks_passed"] is True
    expected_timing = {
        "resident": (1.366, 0.027, 14787, 5702),
        "independent": (1.068, 0.021, 14806, 5705),
        "current10_resident": (1.627, 0.075, 14801, 5702),
    }
    for target, expected in expected_timing.items():
        item = bitstream["targets"][target]
        checks[f"source:bitstream:{target}"] = (
            item["clock_period_ns"] == 33.0
            and (item["wns_ns"], item["whs_ns"], item["slice_luts"], item["slice_registers"]) == expected
            and item["lut_as_distributed_ram"] == 260
            and item["block_ram_tiles"] == 13
            and item["dsp_slices"] == 20
        )
    checks["source:simulation_current12"] = (
        bitstream["simulations"]["current12"]["all_passed"] is True
        and simulation_counts["current12"]["total"] > 0
        and simulation_counts["current12"]["passed"] == simulation_counts["current12"]["total"]
    )
    checks["source:simulation_current10"] = (
        bitstream["simulations"]["current10"]["all_passed"] is True
        and simulation_counts["current10"]["total"] > 0
        and simulation_counts["current10"]["passed"] == simulation_counts["current10"]["total"]
    )
    checks["source:bitstream_board_all_passed"] = bitstream_board["all_passed"] is True
    checks["source:bitstream_board_96"] = all(
        item["images"] == 32 and item["differences"] == [] and item["all_passed"] is True
        for item in bitstream_board["targets"].values()
    )
    checks["source:scoring_all_passed"] = scoring["all_passed"] is True
    checks["source:road_order_invariance"] = (
        scoring["checks"]["road_order_invariance"]["per_image_differences"] == {"reversed": 0, "annotation_id_sorted": 0}
        and scoring["checks"]["road_order_invariance"]["per_target_differences"] == {"reversed": 0, "annotation_id_sorted": 0}
    )
    checks["source:nat_order_invariance"] = (
        scoring["checks"]["nat_order_invariance"]["per_image_differences"] == {"reversed": 0, "annotation_id_sorted": 0}
        and scoring["checks"]["nat_order_invariance"]["per_target_differences"] == {"reversed": 0, "annotation_id_sorted": 0}
    )
    checks["source:nat_both_4_of_24"] = scoring["checks"]["nat_both_configs_4_of_24"] is True
    checks["source:road_formal_attribution"] = (
        formal_road["bdd_vehicle_frames"] == 16
        and formal_road["reported_vehicle_frames"] == 7
        and formal_road["vehicle_targets"] == 105
        and formal_road["selected_and_correct_targets"] == 2
        and formal_road["truck_tracks"] == 22
        and formal_road["correct_truck_tracks"] == 0
    )
    checks["source:road_integer_attribution"] = (
        integer_road["bdd_vehicle_frames"] == 16
        and integer_road["reported_vehicle_frames"] == 5
        and integer_road["vehicle_targets"] == 105
        and integer_road["truck_tracks"] == 22
        and integer_road["correct_truck_tracks"] == 0
    )
    checks["source:nat_road_negative_0_of_3"] = (
        nat_road_negative_false_frames == 0 and nat_road_negative_total_frames == 3
    )
    checks["source:multi_object_compatibility"] = multi_object["compatibility_all_passed"] is True
    production_multi = multi_object["configs"]["production_night"]
    checks["source:multi_object_scope"] = production_multi["vehicle_targets"] == 24 and production_multi["images"] == 12
    checks["source:multi_object_coverage"] = (
        production_multi["raw_candidate_covered_targets"] == 15
        and production_multi["qualified_raw_covered_targets"] == 14
        and [production_multi[f"top{count}_covered_targets"] for count in (1, 2, 3)] == [4, 7, 10]
        and [production_multi[f"top{count}_correct_targets"] for count in (1, 2, 3)] == [2, 5, 6]
        and production_multi["legacy_correct_targets"] == 4
    )
    checks["source:local_search"] = (
        production_multi["local_search_triggered_frames"] == 5
        and production_multi["local_search_forwards_total"] == 20
        and round(production_multi["local_search_ms_total"]) == 882
        and production_multi["local_search_new_correct_targets"] == 0
        and production_multi["local_search_no_vehicle_reported_frames"] == 0
    )
    checks["source:night_review_all_passed"] = night_sequences["all_passed"] is True and night_sequences["second_review_complete"] is True
    checks["source:night_review_counts"] = (
        night_sequences["sequences"] == 9
        and night_sequences["sequences_passed"] == 8
        and night_sequences["sequences_rejected"] == 1
        and night_sequences["frames"] == 20
        and night_sequences["frames_passed"] == 18
        and night_sequences["frames_rejected"] == 2
        and night_sequences["annotations"] == 50
        and night_sequences["accepted_annotations"] == 37
        and night_sequences["rejected_annotations"] == 13
    )
    checks["source:night_vehicle_types"] = (
        night_sequences["cars"] == 35
        and night_sequences["buses"] == 1
        and night_sequences["trucks"] == 1
        and len(accepted_night_frames) == 18
        and accepted_vehicle_frames == 10
        and accepted_no_vehicle_frames == 8
    )
    checks["source:night_frozen_sequences"] = (
        night_sequences["frozen_development_sequences"] == ["N02044", "N04014", "N04042", "N08003"]
        and night_sequences["frozen_independent_sequences"] == ["N02054", "N04043", "N08019", "N09001"]
        and night_sequences["rejected_sequences"] == ["N05007"]
    )
    checks["source:night_no_overlap"] = (
        night_sequences["development_independent_overlap"] == []
        and night_sequences["day14_overlap"] == {"development": [], "independent": []}
    )
    checks["source:night_road_negative_gap"] = (
        night_sequences["road_negative_sequences"] == 1
        and night_sequences["non_road_negative_sequences"] == 2
        and night_sequences["road_negative_target"] == 5
        and night_sequences["road_negative_gap"] == 4
        and night_sequences["road_negative_sequences_detail"][0]["official_sequence_id"] == "N04042"
    )
    checks["source:night_extra_scan"] = (
        night_extra["scan_complete"] is True
        and night_extra["candidate_clip_count"] == 80
        and night_extra["reviewed_clips"] == 80
        and night_extra["reviewed_unique_frame_count"] == 264
        and night_extra["accepted_road_negative_sequence_count"] == 0
        and night_extra["accepted_frame_count"] == 0
    )

    repeated = request_paired["repeated_image"]
    multi_request = request_paired["multi_object"]
    checks["source:request_scores_equal"] = request_summary["all_scores_equal"] is True and request_summary["errors"] == [] and all(item["all_scores_equal"] is True and item["score_mismatches"] == [] for item in request_summary["comparisons"])
    checks["source:request_output_contract"] = request_output["all_passed"] is True and request_output["single_selected_box_items"] == 5 and request_output["multi_selected_box_items"] == [5, 5, 5] and request_output["chinese_status_preserved"] is True
    checks["source:request_repeated_second"] = repeated["old/request_2"]["samples"] == repeated["new/request_2"]["samples"] == 24 and math.isclose(repeated["old/request_2"]["median"], 12.079900014214218, rel_tol=0, abs_tol=1e-10) and math.isclose(repeated["old/request_2"]["p95"], 13.17068999633193, rel_tol=0, abs_tol=1e-10) and math.isclose(repeated["new/request_2"]["median"], 4.407300031743944, rel_tol=0, abs_tol=1e-10) and math.isclose(repeated["new/request_2"]["p95"], 5.224084935616702, rel_tol=0, abs_tol=1e-10)
    checks["source:request_repeated_gain"] = repeated["new/request_2"]["candidate_cache_hits"] == 24 and repeated["new/request_2"]["locator_forwards"] == 0 and repeated["paired_second_request_new_minus_old_ms"]["improved_pairs"] == 24
    checks["source:request_multi_batch"] = multi_request["old_sequential"]["samples"] == multi_request["new_batch"]["samples"] == 36 and math.isclose(multi_request["old_sequential"]["median"], 18.68900004774332, rel_tol=0, abs_tol=1e-10) and math.isclose(multi_request["old_sequential"]["p95"], 28.960875002667308, rel_tol=0, abs_tol=1e-10) and math.isclose(multi_request["new_batch"]["median"], 15.417149988934398, rel_tol=0, abs_tol=1e-10) and math.isclose(multi_request["new_batch"]["p95"], 24.299024982610717, rel_tol=0, abs_tol=1e-10) and multi_request["paired_batch_minus_old_sequential_ms"]["improved_pairs"] == 31
    checks["source:request_different_no_claim"] = request_summary["configs"]["different_images/new"]["candidate_cache_hits"] == 0
    original_multi = request_archived_paired["same_version"]["multi_object_by_effective_boxes"]
    current_multi = request_current_paired["same_version"]["multi_object_by_effective_boxes"]
    expected_multi = {
        "0": (7, 28, 28, 28),
        "1": (0, 0, 0, 0),
        "2": (2, 8, 16, 8),
        "3": (3, 12, 36, 12),
    }
    for label, groups in (("archived", original_multi), ("current_four_round", current_multi)):
        checks[f"source:request:{label}:rows"] = (
            request_archived_paired["rows"] == 242 if label == "archived" else request_current_paired["rows"] == 242
        )
        for count, expected in expected_multi.items():
            item = groups[count]
            checks[f"source:request:{label}:effective_{count}"] = (
                (item["images"], item["paired_samples"],
                 item["left"]["classification_calls"], item["left"]["locator_forwards"]) == expected
                and item["right"]["classification_calls"] == expected[2]
                and item["right"]["locator_forwards"] == expected[3]
            )
    for label, groups, two_delta, two_faster, three_delta, three_faster in (
        ("archived", original_multi, -1.4064, 8, -2.87075, 12),
        ("current_four_round", current_multi, -1.4481, 6, -2.77245, 11),
    ):
        for count, delta, faster in (("2", two_delta, two_faster), ("3", three_delta, three_faster)):
            paired_difference = groups[count]["metrics"]["whole_request_ms"]["paired_difference"]
            checks[f"source:request:{label}:effective_{count}:whole_gain"] = (
                round(paired_difference["median"], 5) == delta
                and paired_difference["right_faster_pairs"] == faster
            )
    checks["source:request:current_four_round:fallback"] = round(
        current_multi["0"]["metrics"]["whole_request_ms"]["paired_difference"]["median"], 5
    ) == 1.0108
    original_single = request_archived_paired["same_version"]["different_images_single_object_by_effective_boxes"]["1"]
    original_single_difference = original_single["metrics"]["whole_request_ms"]["paired_difference"]
    checks["source:request:different_single_effective"] = (
        original_single["images"] == 5 and original_single["paired_samples"] == 10
        and original_single["left"]["classification_calls"] == original_single["right"]["classification_calls"] == 10
        and original_single["left"]["locator_forwards"] == original_single["right"]["locator_forwards"] == 10
        and round(original_single_difference["median"], 5) == 0.08665
        and original_single_difference["right_faster_pairs"] == 4
    )
    checks["source:request:after_keyword_not_comparable"] = (
        request_archived_paired["same_version"]["after_keyword"]["comparable"] is False
        and request_current_paired["same_version"]["after_keyword"]["comparable"] is False
    )
    for value in (
        repeated["old/request_2"]["median"], repeated["old/request_2"]["p95"],
        repeated["new/request_2"]["median"], repeated["new/request_2"]["p95"],
        multi_request["old_sequential"]["median"], multi_request["old_sequential"]["p95"],
        multi_request["new_batch"]["median"], multi_request["new_batch"]["p95"],
    ):
        checks[f"appendix:request_raw:{value}"] = str(value) in appendix

    checks["source:frozen_all_passed"] = frozen["all_passed"] is True and all(frozen["checks"].values())
    checks["source:frozen_counts"] = frozen["frames"] == 18 and frozen["sequences"] == 8 and frozen["annotations"] == 37 and frozen["image_rows"] == 108 and frozen["expected_reproduction"]["difference_count"] == 0 and frozen["expected_reproduction"]["all_108_rows_exact"] is True
    checks["source:frozen_default_single"] = frozen["adoption_decision"]["max_objects"] == 1
    expected_independent = {"production_night": [2, 4, 5], "normal_aerial": [3, 5, 6]}
    expected_development = {"production_night": [1, 1, 1], "normal_aerial": [1, 2, 2]}
    for config, correct_values in expected_independent.items():
        config_rows = [row for row in frozen_groups if row["config"] == config]
        independent_rows = sorted((row for row in config_rows if row["group"] == "independent"), key=lambda row: int(row["max_objects"]))
        park_rows = sorted((row for row in config_rows if row["group"] == "park_walkway"), key=lambda row: int(row["max_objects"]))
        road_rows = sorted((row for row in config_rows if row["group"] == "road_no_vehicle"), key=lambda row: int(row["max_objects"]))
        development_rows = sorted((row for row in config_rows if row["group"] == "development"), key=lambda row: int(row["max_objects"]))
        checks[f"source:frozen:{config}:independent_correct"] = [int(row["correct"]) for row in independent_rows] == correct_values
        checks[f"source:frozen:{config}:classification_calls"] = [int(row["classification_calls"]) for row in independent_rows] == [8, 11, 13]
        checks[f"source:frozen:{config}:park_false_boxes"] = [int(row["false_positive_boxes"]) for row in park_rows] == [2, 4, 5]
        checks[f"source:frozen:{config}:road_no_false"] = all(int(row["false_positive_boxes"]) == 0 for row in road_rows)
        checks[f"source:frozen:{config}:development_correct"] = [int(row["correct"]) for row in development_rows] == expected_development[config]
        checks[f"source:frozen:{config}:one_to_one_order"] = all(row["all_one_to_one"] == "True" and row["all_order_invariant"] == "True" for row in config_rows)

    final_structure = structure(DOCX_PATH)
    md_tables = sum(1 for index, line in enumerate(md.splitlines()[:-1]) if line.strip().startswith("|") and TABLE_SEPARATOR.match(md.splitlines()[index + 1]))
    md_images = sum(bool(IMAGE_LINE.match(line.strip())) for line in md.splitlines())
    checks["docx:zip_integrity"] = final_structure["zip_bad_member"] is None
    checks["docx:xml_parsed"] = final_structure["xml_members_parsed"] >= 10
    checks["docx:python_docx_open"] = len(Document(DOCX_PATH).paragraphs) > 0
    checks["docx:tables_match_markdown"] = final_structure["tables"] == md_tables == 2
    checks["docx:drawings_match_markdown"] = final_structure["drawings"] == md_images == 9
    figure_registry = json.loads(FIGURE_REGISTRY.read_text(encoding="utf-8"))
    registered_figures = figure_registry["figures"] + figure_registry.get("supplemental_figures", [])
    checks["figures:registry_files_and_hashes"] = all(
        (FIGURE_REGISTRY.parent / item["file"]).is_file()
        and sha256(FIGURE_REGISTRY.parent / item["file"]) == item["sha256"]
        for item in registered_figures
    )
    referenced_figures = set(re.findall(r"!\[[^\]]*\]\(附图/([^)]+)\)", md))
    checks["figures:data_figures_referenced"] = {item["file"] for item in figure_registry["figures"]} <= referenced_figures
    checks["figures:supplemental_referenced"] = {item["file"] for item in figure_registry.get("supplemental_figures", [])} <= referenced_figures
    checks["docx:matches_markdown"] = word_matches_source(txt)
    checks["docx:extracted_text_written"] = TXT_PATH.is_file() and TXT_PATH.read_text(encoding="utf-8") == txt + "\n"
    checks["docx:libreoffice_pdf_exists"] = PDF_PATH.is_file() and PDF_PATH.stat().st_size > 0
    if PDF_PATH.is_file():
        checks["docx:libreoffice_pdf_header"] = PDF_PATH.read_bytes()[:5] == b"%PDF-"
        checks["pdf:matches_word"] = pdf_matches_word()

    failed = [name for name, passed in checks.items() if not passed]
    if "docx:matches_markdown" in failed:
        print("Word 尚未与当前 Markdown 正文、表格或插图同步。", file=sys.stderr)
    if "pdf:matches_word" in failed:
        print("PDF 内容与当前 Word 不符，请用当前 Word 重新导出。", file=sys.stderr)
    result = {
        "ok": not failed,
        "failed": failed,
        "checks_passed": sum(checks.values()),
        "checks_total": len(checks),
        "counting_basis": "CJK ideographs in visible body; headings and Markdown image alt text excluded; table text included",
        "md_counts": md_counts,
        "docx_counts": docx_counts,
        "simulation_counts": simulation_counts,
        "md_path": str(MD_PATH),
        "docx_path": str(DOCX_PATH),
        "appendix_path": str(APPENDIX_PATH),
        "md_sha256": sha256(MD_PATH),
        "docx_sha256": sha256(DOCX_PATH),
        "appendix_sha256": sha256(APPENDIX_PATH),
        "extracted_text_path": str(TXT_PATH),
        "timing_summary_path": str(TIMING_SUMMARY),
        "joint_summary_path": str(JOINT_SUMMARY),
        "entry_summary_path": str(ENTRY_SUMMARY),
        "bitstream_verification_path": str(BITSTREAM_VERIFICATION),
        "bitstream_board_summary_path": str(BITSTREAM_BOARD_SUMMARY),
        "scoring_summary_path": str(SCORING_SUMMARY),
        "multi_object_summary_path": str(MULTI_OBJECT_SUMMARY),
        "night_sequence_summary_path": str(NIGHT_SEQUENCE_SUMMARY),
        "night_frames_reviewed_path": str(NIGHT_FRAMES_REVIEWED),
        "night_extra_summary_path": str(NIGHT_EXTRA_SUMMARY),
        "request_paired_path": str(REQUEST_PAIRED),
        "request_archived_paired_path": str(REQUEST_ARCHIVED_PAIRED),
        "request_current_paired_path": str(REQUEST_CURRENT_PAIRED),
        "request_summary_path": str(REQUEST_SUMMARY),
        "request_output_path": str(REQUEST_OUTPUT),
        "frozen_summary_path": str(FROZEN_SUMMARY),
        "frozen_groups_path": str(FROZEN_GROUPS),
        "road_attribution": road,
        "road_attribution_path": str(REPORT_DIR / "report_fix_road_attribution.json"),
        "accepted_night_vehicle_frames": accepted_vehicle_frames,
        "accepted_night_no_vehicle_frames": accepted_no_vehicle_frames,
        "final_structure": final_structure,
        "pdf_path": str(PDF_PATH),
        "pdf_bytes": PDF_PATH.stat().st_size if PDF_PATH.is_file() else 0,
        "checks": checks,
    }
    (REPORT_DIR / "report_fix_road_attribution.json").write_text(
        json.dumps(road, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    OUT_PATH.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "checks"},
                     ensure_ascii=False, indent=2))
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
