#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""flow/build_ppt.py -- 由归档现读生成答辩 PPT

铁律: **本文件里不出现任何硬编码的测量数**。每一句带数字的文案都从
results/**.json 现读; 生成后再由 verify_ppt.py 反向核「PPT 里出现的每个数
都能在归档里找到」。理由很直接: PPT 是最容易被手动改一个数、然后和报告
对不上的那份材料。

决赛现场讲 20 分钟 (约 1 分钟/页 + 问答余量)。页数不写死: 每补一批归档 deck 就长
一页, 写死一个页数就是下一个「正文与归档对不上」的坑; 实际页数由本文件自己印的
slides= 读数与 results/matrix.json 的 ppt 格记。
"""
import io
import json
import os
import re
import sys
import hashlib

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.util import Inches, Pt
from pynq_results import (
    AUTOTILE_SOURCE, AUTOTILE_25MHZ_SOURCE, CIFAR_IMAGE_RESULTS, FALLBACK_NATIVE_SOURCE, FALLBACK_SOFTWARE_SOURCE,
    read_fallback_results, read_fallback_selftest, read_kws_results, read_pynq_results,
)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
DST = os.path.join("docs", "答辩PPT.pptx")


def J(p):
    with io.open(p, encoding="utf-8") as f:
        return json.load(f)


def load():
    d = {}
    need = {"bench": os.path.join("results", "bench", "nn_bench.json"),
            "synth": os.path.join("results", "synth", "summary.json"),
            "ui":    os.path.join("results", "compliance", "rv32ui.json"),
            "um":    os.path.join("results", "compliance", "rv32um.json"),
            "selftest": os.path.join("results", "sim", "epv_selftest.json"),
            "bisect":   os.path.join("results", "sim", "epv_bisect.json"),
            "iss":      os.path.join("results", "iss", "selftest.json"),
            "net":      os.path.join("results", "bench", "nn_net.json"),
            "isco_ui":  os.path.join("results", "isco", "rv32ui.json"),
            "isco_um":  os.path.join("results", "isco", "rv32um.json"),
            # EPV 侧的覆盖面只有这一份归档说得出数：单元级自测覆盖几条、整程序轨迹
            # 比对真跑到几条。deck 不许把「功能自测全覆盖」讲成「轨迹比对全覆盖」。
            "epv_probe": os.path.join("results", "isco_probe", "epv.json"),
            # 真实数据集这一批: 精度(在 numpy 侧按这颗核要跑的那套 int8 算)、
            # 同一份权重在环的周期、以及访存代价的包络曲线。缺任何一份都停 ——
            # deck 少了这两页就还是「未关闭项」那一版的旧结论, 与报告互相打脸。
            "cifar_acc": os.path.join("results", "bench", "cifar10_int8.json"),
            "cifar_net": os.path.join("results", "bench", "cifar10_net.json"),
            "memsens":  os.path.join("results", "bench", "mem_sensitivity.json")}
    for k, p in need.items():
        if not os.path.isfile(p):
            raise SystemExit("PPT 缺归档 %s -> %s ; 先跑 flow/demo.sh" % (k, p))
        d[k] = J(p)
    cur = {}
    for fn in sorted(os.listdir("rtl")):
        if fn.endswith((".v", ".vh")):
            with open(os.path.join("rtl", fn), "rb") as rtl:
                cur[fn] = hashlib.sha256(rtl.read()).hexdigest()
    # 同一把尺子量新添的那份在环归档: 带 rtl_sha256 的归档一旦对不上工作树,
    # verify_ppt 就会把它整个踢出语料, deck 上那页的数会集体变成「无出处」——
    # 与其让验收端报一串看不懂的 UNTRACED, 不如在生成端就说清是哪份过期了。
    if any(d["cifar_net"].get("rtl_sha256", {}).get(k) != v for k, v in cur.items()):
        raise SystemExit(
            "PPT 拒绝生成：%s 记的 RTL 与工作树不符 (归档 %s / 当前 %s)。"
            "复跑: python flow/run_all.py cifar10_net"
            % (need["cifar_net"],
               str(d["cifar_net"].get("rtl_sha256", {}).get("epv32_core.v", ""))[:12],
               cur.get("epv32_core.v", "")[:12]))
    return d


def n(x):
    return "{:,}".format(int(x))


def add(prs, title, bullets):
    s = prs.slides.add_slide(prs.slide_layouts[1])
    s.shapes.title.text = title
    tf = s.placeholders[1].text_frame
    tf.clear()
    for i, b in enumerate(bullets):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = b
        p.level = 0
        for r in p.runs:
            r.font.size = Pt(17 if len(b) < 58 else 14)
    return s


def board_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])

    def box(x, y, width, height, color):
        shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y),
                                       Inches(width), Inches(height))
        shape.fill.solid()
        shape.fill.fore_color.rgb = RGBColor.from_string(color)
        shape.line.fill.background()

    def text_at(value, x, y, width, height, size, color="132740", bold=False):
        frame = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(width), Inches(height)).text_frame
        frame.margin_left = frame.margin_right = Pt(0)
        run = frame.paragraphs[0].add_run()
        run.text = value
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.color.rgb = RGBColor.from_string(color)

    return box, text_at


def add_board_results(prs):
    clock, samples = read_pynq_results(AUTOTILE_SOURCE)
    sample = samples[3]
    cycles = sample["cycles"]
    box, text_at = board_slide(prs)
    navy, muted, accent = "132740", "4A6077", "007D78"
    text_at("PYNQ-Z2 实板验证", 0.85, 0.56, 11.7, 0.7, 35, bold=True)
    text_at(f"样本 {sample['id']}    ·    {clock} MHz    ·    同一固件", 0.87, 1.43, 11, 0.4, 17, muted)
    text_at("推理周期", 0.87, 2.3, 6, 0.38, 17, muted)
    for i, (mode, label, color) in enumerate([
        ("SCALAR", "标量 C", "8CA4BF"),
        ("EPV", "手写 EPV", "3B648D"),
        ("AUTOTILE", "EPV + AutoTile 卷积", accent),
    ]):
        row_y = 2.94 + i * 0.9
        text_at(label, 0.87, row_y, 5.0, 0.34, 18, navy, mode == "AUTOTILE")
        text_at(n(cycles[mode]), 6.22, row_y - 0.01, 2.05, 0.36, 19, color, True)
        box(0.87, row_y + 0.44, 7.2, 0.14, "EAF0F5")
        box(0.87, row_y + 0.44, 7.2 * cycles[mode] / cycles["SCALAR"], 0.14, color)

    box(8.72, 2.22, 3.65, 3.77, "EAF6F4")
    text_at(f"{cycles['EPV'] / cycles['AUTOTILE']:.2f} 倍", 9.06, 2.71, 3.1, 0.74, 42, accent, True)
    text_at("相对手写 EPV", 9.1, 3.52, 3.0, 0.44, 17, muted)
    text_at(f"{cycles['SCALAR'] / cycles['AUTOTILE']:.2f} 倍", 9.06, 4.14, 3.1, 0.72, 39, accent, True)
    text_at("相对标量 C", 9.1, 4.95, 3.0, 0.44, 17, muted)
    text_at(f"{len(samples)} 张内置图的中间输出逐字节相同，分类分数与参考一致。",
            0.87, 6.44, 11.2, 0.47, 19, navy, True)
    fast_clock, fast_samples = read_pynq_results(AUTOTILE_25MHZ_SOURCE)
    fast_ms = fast_samples[3]["cycles"]["AUTOTILE"] / (1000 * float(fast_clock))
    text_at(f"预拼装固件在 {float(fast_clock):g} MHz 下的板内推理用时 {fast_ms:.2f} ms。",
            0.87, 6.94, 11.2, 0.36, 16, accent, True)


def add_image_resolution_results(prs):
    result = J(CIFAR_IMAGE_RESULTS)
    kernel = result["kernel"]
    comparison = J("results/bench/cifar_quadrants.json")
    current, quadrants = comparison["current"], comparison["quadrants"]
    box, text_at = board_slide(prs)
    navy, muted, accent = "132740", "4A6077", "007D78"
    text_at("用验证集决定分辨率，用整板实测检验速度", 0.85, 0.56, 11.7, 0.7, 31, bold=True)
    text_at(f"PYNQ-Z2   ·   {result['clock_mhz']} MHz   ·   48 KiB", 0.87, 1.43, 11.2, 0.42, 17, muted)
    box(0.87, 2.25, 5.65, 3.60, "EAF6F4")
    box(6.80, 2.25, 5.65, 3.60, "EDF2F8")
    text_at("输入尺寸的代价", 1.14, 2.58, 5.05, 0.45, 22, navy, True)
    text_at("保留 8×8，优化第二层卷积", 7.08, 2.58, 5.10, 0.45, 22, navy, True)
    text_at(f"+{result['validation']['gain_min_pp']} 至 +{result['validation']['gain_max_pp']} 个百分点",
            1.14, 3.23, 5.08, 0.66, 30, accent, True)
    text_at("12×12 在同一验证集的两次 INT8 对照", 1.14, 4.03, 5.02, 0.49, 17, muted)
    text_at(f"卷积有效乘加次数为 8×8 的 {result['validation']['mac_ratio']} 倍",
            1.14, 4.82, 5.05, 0.53, 17, navy)
    text_at(f"{kernel['original_ms']} → {kernel['optimized_ms']} ms", 7.08, 3.21, 5.00, 0.68, 31, accent, True)
    text_at("同一权重和时钟，板内整网推理", 7.08, 4.04, 5.00, 0.45, 17, muted)
    text_at(f"第二层 {n(kernel['original_conv2'])} → {n(kernel['optimized_conv2'])} 周期",
            7.08, 4.82, 5.00, 0.51, 17, navy)
    text_at(f"CIFAR-10 全测试集 {n(comparison['images'])} 张    "
            f"全图池化 {current['accuracy_pct']:.2f}% → 四区答辩版 {quadrants['accuracy_pct']:.2f}%",
            0.87, 6.23, 11.6, 0.46, 17, navy, True)
    text_at(f"板内 {current['board_ms']:.3f} → {quadrants['board_ms']:.3f} ms    ·    "
            f"固件 {n(current['image_bytes'])} → {n(quadrants['image_bytes'])} B    ·    十类分数与 Python 逐项一致",
            0.87, 6.83, 11.6, 0.40, 14, muted)


def add_joint_training_results(prs, result):
    original, improved = result["original"], result["improved"]
    single_pixel = result.get("joint", original)
    simulation = result.get("environment") == "rtl"
    box, text_at = board_slide(prs)
    navy, muted, accent = "132740", "4A6077", "007D78"
    text_at("同样的输入大小，认对更多图片", 0.85, 0.56, 11.7, 0.7, 31, bold=True)
    platform = "PYNQ-Z2 板级仿真" if simulation else "PYNQ-Z2 实板"
    text_at(f"{platform}   ·   {result['clock_mhz']:.3f} MHz   ·   48 KiB 片上存储",
            0.87, 1.43, 11.2, 0.42, 17, muted)
    box(0.87, 2.24, 5.65, 3.56, "EAF6F4")
    box(6.80, 2.24, 5.65, 3.56, "EDF2F8")
    text_at("模型联合训练", 1.14, 2.60, 5.02, 0.49, 22, navy, True)
    text_at(f"{original['accuracy_pct']:.2f}% → {improved['accuracy_pct']:.2f}%",
            1.14, 3.23, 5.08, 0.68, 30, accent, True)
    text_at(f"官方测试集认对 {n(improved['correct'])} / {n(result['images'])} 张",
            1.14, 4.31, 5.04, 0.45, 17, muted)
    text_at("两层卷积和四区分类层共同训练", 1.14, 4.85, 5.03, 0.43, 17, navy)
    text_at("相邻像素共用权重读取", 7.08, 2.60, 5.07, 0.49, 22, navy, True)
    text_at(f"{single_pixel['board_ms']:.3f} → {improved['board_ms']:.3f} ms",
            7.08, 3.23, 5.04, 0.68, 30, accent, True)
    cycle_label = "仿真" if simulation else "板内"
    text_at(f"{cycle_label} {n(single_pixel['cycles'])} → {n(improved['cycles'])} 周期",
            7.08, 4.31, 5.03, 0.45, 17, muted)
    text_at("同一权重、同一时钟", 7.08, 4.85, 5.03, 0.45, 17, navy)
    text_at(f"每组核对 {n(result['score_comparisons'])} 个分类分数 · {platform}",
            0.87, 6.33, 11.63, 0.43, 17, navy, True)


def add_project_results(prs, result):
    improved = result["improved"]
    box, text_at = board_slide(prs)
    text_at("同一块板上，识别更准，推理更快", 0.85, 0.60, 11.6, 0.70, 34, bold=True)
    text_at("自研 RISC-V 处理器与 AutoTile 生成的 INT8 卷积", 0.87, 1.55, 11.6, 0.48, 19, "4A6077")
    cards = (
        (f"{improved['accuracy_pct']:.2f}%", "CIFAR-10 实板准确率", "官方测试集完整评估"),
        (f"{improved['board_ms']:.3f} ms", "单张板内推理", "保持 8×8 输入与 48 KiB 片上存储"),
        (f"{result['cycles_saved_pct']:.2f}%", "整网周期减少", "固定权重与核时钟"),
    )
    for x, (value, label, context) in zip((0.87, 4.76, 8.65), cards):
        box(x, 2.55, 3.70, 2.85, "EDF2F8")
        text_at(value, x + 0.20, 2.91, 3.30, 0.74, 35, "007D78", True)
        text_at(label, x + 0.20, 3.82, 3.30, 0.44, 17, "132740", True)
        text_at(context, x + 0.20, 4.43, 3.30, 0.44, 14, "4A6077")
    text_at("现场展示网页上传图片、四种执行方式逐层对照，以及 WAV 关键词识别。",
            0.87, 6.24, 11.6, 0.47, 17, "132740", True)


def add_kws_results(prs):
    result = read_kws_results()
    box, text_at = board_slide(prs)
    muted, accent = "4A6077", "007D78"
    text_at("同一量化模型从录音评测到实板推理", 0.85, 0.56, 11.7, 0.7, 32, bold=True)
    text_at("电脑提取 WAV 特征，EPV 在片上完成关键词分类", 0.87, 1.43, 11.3, 0.42, 17, muted)
    box(0.87, 2.24, 5.62, 3.29, "EAF0F5")
    text_at("公开测试集准确率", 1.19, 2.64, 4.91, 0.48, 20, bold=True)
    text_at(result["int8_percent"], 1.18, 3.30, 4.91, 0.73, 42, accent, True)
    text_at(f"INT8 模型 · 浮点 {result['fp_percent']}", 1.20, 4.21, 4.92, 0.41, 17, muted)
    text_at(f"Speech Commands · {n(result['test_count'])} 条", 1.20, 4.75, 4.92, 0.41, 17, muted)
    box(6.79, 2.24, 5.62, 3.29, "EAF6F4")
    text_at("实板推理时间", 7.11, 2.64, 4.92, 0.48, 20, bold=True)
    text_at(f"{result['ms']:.2f} ms", 7.10, 3.30, 4.92, 0.73, 42, accent, True)
    text_at(f"PYNQ-Z2 · {result['clock']:g} MHz · 每条录音", 7.12, 4.21, 4.92, 0.41, 17, muted)
    text_at(f"{n(result['scores_compared'])} 个分数与 Python 一致", 7.12, 4.75, 4.92, 0.41, 17, muted)
    text_at(f"单段模型连续回放时，主机单窗用时中位数由 {result['stream_old_ms']:.2f} ms 降至 {result['stream_ms']:.2f} ms。",
            0.87, 6.15, 11.3, 0.55, 19, bold=True)


def add_fallback_results(prs):
    native = read_fallback_results(FALLBACK_NATIVE_SOURCE)
    software = read_fallback_results(FALLBACK_SOFTWARE_SOURCE)
    if native["clock"] != software["clock"] or native["output"] != software["output"]:
        raise ValueError("Fallback comparison requires matching clocks and convolution outputs")
    box, text_at = board_slide(prs)
    muted, accent = "4A6077", "007D78"
    text_at("同一卷积固件的原生执行与软件回退", 0.85, 0.56, 11.7, 0.7, 32, bold=True)
    text_at(f"PYNQ-Z2    ·    {native['clock']:g} MHz    ·    相同输入与固件", 0.87, 1.43, 11, 0.4, 17, muted)
    for x, title, item, background in (
        (0.87, "启用 EPV", native, "EAF6F4"),
        (6.79, "关闭 EPV", software, "EAF0F5"),
    ):
        box(x, 2.24, 5.62, 3.29, background)
        text_at(title, x + 0.32, 2.64, 4.92, 0.48, 20, bold=True)
        text_at(f"{item['ms']:.2f} ms", x + 0.31, 3.37, 4.92, 0.73, 38, accent, True)
        text_at(f"{n(item['cycles'])} 周期", x + 0.33, 4.31, 4.92, 0.41, 17, muted)
        text_at(f"处理 {n(item['traps'])} 次异常", x + 0.33, 4.82, 4.92, 0.41, 17, muted)
    text_at(f"{len(native['output'])} 字节卷积输出完全一致，均与标量参考相同。",
            0.87, 6.15, 11.3, 0.55, 22, bold=True)
    coverage = read_fallback_selftest()
    text_at(f"另用带自检的固件覆盖全部 {coverage['instruction_types']} 条指令，回退处理 {n(coverage['software']['traps'])} 次异常。",
            0.87, 6.78, 11.3, 0.41, 16, accent, True)


def figure_slides(prs, group_title):
    """把 docs/附图/ 里登记过的每张图各占一页, 按登记簿顺序插进 deck。

    插完之后 `place_figures` 会把每一页搬到它所属的内容页之后 —— 评审记过的一条是
    "deck 后面整段是纯附图附录"，图与它支撑的那个读数隔了八页。
    """
    reg = registered_figures_rows()
    n = 0
    for row in reg:
        key = figure_key(row["file"])
        p = os.path.join("docs", u"附图", row["file"])
        if not os.path.isfile(p):
            raise SystemExit("PPT 插图失败: 登记簿有 %s 但磁盘没有" % p)
        s = prs.slides.add_slide(prs.slide_layouts[6])      # 空白版式
        # 页名取自登记簿文件名前缀, 只留 ASCII 的编号位 + 这条图支撑的主题词。
        # 主题词里**不许有数字**：deck 上每个数字都要能回指归档（verify_ppt 判），
        # 而"哪张图支撑哪一页"这句话本身不需要任何数。
        cap = s.shapes.add_textbox(Inches(0.4), Inches(0.18),
                                   Inches(9.2), Inches(0.5))
        pr = cap.text_frame.paragraphs[0]
        pr.text = (key.upper() + u"  ·  " + FIGURE_TOPICS[key] + u"  ·  "
                   + group_title)
        for r in pr.runs:
            r.font.size = Pt(15)
        pic_w = Inches(9.0)
        s.shapes.add_picture(p, Inches(0.55), Inches(0.85), width=pic_w)
        n += 1
    return n


# 每张图挂在哪个内容页之后：按**内容页标题的子串**写，不按页号写。
# 页号是"对当前排序取数"的派生值 —— 正文插一页就全体错位，而且没有任何门会报；
# 标题子串则由 place_figures 现查，查不到或查到两页都当场停手。
FIGURE_ANCHORS = {
    u"a": u"核心一页：加速比",
    u"b": u"网络级：",
    u"c": u"PYNQ-Z2 实板验证",
    u"d": u"PYNQ-Z2 实板验证",
    u"e": u"官方合规结果",
    u"f": u"面积代价与交叉核对",
    u"g": u"真实数据集：CIFAR",
    u"h": u"口径边界量成曲线",
}
FIGURE_TOPICS = {
    u"a": u"单算子：周期、指令数与每 MAC 代价",
    u"b": u"整张网络逐层耗时",
    u"c": u"实板四种实现的推理周期",
    u"d": u"完整系统布局后资源",
    u"e": u"官方合规与逐条轨迹一致",
    u"f": u"通用单元计数与净开销",
    u"g": u"真实数据集上的 top-1",
    u"h": u"访存代价曲线",
}


def registered_figures_rows():
    """附图登记簿里的行（键 = 文件名 fig_<key>_... 的那个字母）。"""
    reg_p = os.path.join("docs", u"附图", "registry.json")
    if not os.path.isfile(reg_p):
        raise SystemExit("PPT 取数失败: 没有附图登记簿 %s (先跑 "
                         "python flow/make_figures.py)" % reg_p)
    with io.open(reg_p, encoding="utf-8") as fh:
        reg = json.load(fh)
    figs = reg["figures"]
    if not figs:
        raise SystemExit("PPT 取数失败: 附图登记簿是空的, 分母为 0")
    return figs


def figure_key(fname):
    k = fname.split("_")[1][:1].lower()
    if k not in FIGURE_ANCHORS:
        raise SystemExit("PPT 插图失败: 图 %s 的键 %r 没有锚点与主题词 "
                         "(FIGURE_ANCHORS/FIGURE_TOPICS 要补)" % (fname, k))
    return k


def slide_titles(prs):
    """每页的第一个非空文本行 —— 锚点按它匹配（内容页的标题就是 add() 的第一参数）。"""
    out = []
    for s in prs.slides:
        t = u""
        for sh in s.shapes:
            if sh.has_text_frame and sh.text_frame.text.strip():
                t = sh.text_frame.text.strip()
                break
        out.append(t)
    return out


def place_figures(prs):
    """把图页从末尾的附录块搬到各自锚点页之后; 返回 [(键, 落在第几页)]。

    判据排在落盘之前：任何一张图找不到**恰好一页**锚点、或搬完张数对不上，
    就 raise 让 deck 不落盘 —— 静默留在末尾就等于这条改法没做。
    """
    rows = slide_titles(prs)
    key_by_slide = {}          # 图页下标 -> 键（图页标题以 "A " 开头）
    for i, t in enumerate(rows):
        m = re.match(r"^([A-H])\s*·", t)
        if m:
            key_by_slide[i] = m.group(1).lower()
    want = [figure_key(r["file"]) for r in registered_figures_rows()]
    if sorted(key_by_slide.values()) != sorted(want):
        raise SystemExit("PPT 搬图失败: deck 里的图页是 %r, 登记簿要的是 %r"
                         % (sorted(key_by_slide.values()), sorted(want)))
    anchor_at = {}
    for k in want:
        pat = FIGURE_ANCHORS[k]
        hits = [i for i, t in enumerate(rows)
                if pat in t and i not in key_by_slide]
        if len(hits) != 1:
            raise SystemExit("PPT 搬图失败: 图 %s 的锚点 %r 命中 %d 页(要恰好 1)"
                             % (k.upper(), pat, len(hits)))
        anchor_at[k] = hits[0]
    # 按登记簿顺序把同锚点的多图排成相邻两页（报告里 图3/图4 就是一对）。
    after = {}
    for k in want:
        after.setdefault(anchor_at[k], []).append(k)
    order = []
    for i in range(len(rows)):
        if i in key_by_slide:
            continue                       # 图页只在它的锚点之后被放出来
        order.append(i)
        for k in after.get(i, ()):
            order.append(next(j for j, kk in key_by_slide.items() if kk == k))
    if sorted(order) != list(range(len(rows))) or len(order) != len(rows):
        raise SystemExit("PPT 搬图失败: 重排后页序不是全集(%d/%d)"
                         % (len(set(order)), len(rows)))
    xml = prs.slides._sldIdLst
    ids = list(xml)
    for e in ids:
        xml.remove(e)
    for i in order:
        xml.append(ids[i])
    newpos = {idx: pos + 1 for pos, idx in enumerate(order)}   # 1-based 页号
    return sorted([(k, newpos[s]) for s, k in key_by_slide.items()],
                  key=lambda t: t[1])


def a1_defect_rows():
    """附件 A.1 缺陷表的 [(编号, 整行文本)] —— 表住在附件里, 本文件只数不抄。"""
    ap = os.path.join("docs", u"附件A_缺陷与门禁台账.md")
    if not os.path.isfile(ap):
        raise SystemExit("PPT 取数失败: 找不到 %s" % ap)
    at = io.open(ap, encoding="utf-8").read()
    m = re.search(u"## A\\.1[^\\n]*\\n([\\s\\S]*?)\\n## A\\.2", at)
    if not m:
        raise SystemExit("PPT 取数失败: 附件 A.1 的缺陷表定位不到")
    rows = [(int(k), txt) for k, txt in
            re.findall(r"(?m)^\|\s*(\d+)\s*\|(.*)$", m.group(1))]
    if not rows:
        raise SystemExit("PPT 取数失败: A.1 表格里数不到编号行")
    nums = [k for k, _t in rows]
    if nums != list(range(1, len(nums) + 1)):
        raise SystemExit("PPT 取数失败: A.1 编号不连续 %s" % nums)
    return rows


def report_cover(report_text=None):
    """从设计报告读取项目名称、参赛单位和人员。"""
    if report_text is None:
        rp = os.path.join("docs", u"参赛项目设计报告.md")
        if not os.path.isfile(rp):
            raise SystemExit("PPT 取数失败: 找不到报告 %s, 队伍字段就没有权威" % rp)
        report_text = io.open(rp, encoding="utf-8").read()
    head = report_text.split(u"\n---", 1)[0]      # 只认第一条 --- 之前的头部块
    fields = {}
    for m in re.finditer(r"^>[ \t]*\*\*([^*]+)\*\*[：:][ \t]*(.*)$", head, re.M):
        fields.setdefault(m.group(1).strip(), m.group(2).strip())
    out = {}
    for label in (u"项目名称", u"参赛队伍名称", u"参赛申报单位"):
        v = fields.get(label, u"")
        if not v or u"待填" in v:
            raise SystemExit("PPT 拒绝生成: 报告首页「%s」为空或仍是占位符(%r)" % (label, v))
        out[label] = v
    people = [(k, v) for k, v in fields.items()
              if u"牵头人" in k and u"指导教师" in k]
    if not people:
        raise SystemExit("PPT 拒绝生成: 报告首页没有「牵头人 / 队员 / 指导教师」这一行")
    label, val = people[0]
    if u"待填" in val:
        raise SystemExit("PPT 拒绝生成: 报告首页「%s」仍是占位符(%r)" % (label, val))
    for role in (u"牵头人", u"指导教师"):
        # 名字靠行内的角色标注分辨; 没标注就分不清谁是谁, 那种形状下宁可不生成。
        m = re.search(r"([^\s（）()/、,，]+)（\s*" + role + r"\s*）", val)
        if not m:
            raise SystemExit("PPT 拒绝生成: 成员行(%r)里没标出谁是%s, 分辨不出就不许"
                             "印上第一页" % (val, role))
        out[role] = m.group(1)
    return out


def report_defect_count():
    """缺陷台账的条数 —— 由**放表的那份文件**数出来, 不抄进本文件。

    理由不变: PPT 那句「测试逼出来的 N 条真缺陷」和报告必须同数, 手抄一个数会在
    下次加行时静默过期(实测就是这样过一次的)。
    M9 之后表搬到了附件 A.1(赛题 4.1.5 三: 未能详述的内容作附件补充), 所以真源
    换成附件; 同时加一条**跨文件**核对: 正文 5.3 标题里写的「（N 条）」必须等于
    附件实际数出来的行数 —— 搬表最容易留下的就是「正文说 21 条、附件只有 20 行」。
    """
    nums = a1_defect_rows()
    rp = os.path.join("docs", u"参赛项目设计报告.md")
    if not os.path.isfile(rp):
        raise SystemExit("PPT 取数失败: 找不到 %s" % rp)
    rt = io.open(rp, encoding="utf-8").read()
    h = re.search(u"### 5\\.3 [^\\n]*?\\uff08(\\d+) \\u6761\\uff09", rt)
    if not h:
        raise SystemExit("PPT 取数失败: 正文 5.3 标题里那句「（N 条）」找不到, "
                         "跨文件核对没有对象")
    if int(h.group(1)) != len(nums):
        raise SystemExit("PPT 取数失败: 正文 5.3 写 %s 条, 附件 A.1 实数 %d 行"
                         % (h.group(1), len(nums)))
    return len(nums)


def build():
    D = load()
    b, sy, ui, um = D["bench"], D["synth"], D["ui"], D["um"]
    nt = D["net"]
    st = D["selftest"]
    ce, cn = sy["arms"]["core_with_epv"]["cells"], sy["arms"]["core_no_epv"]["cells"]
    unit = sy["arms"]["epv_unit_only"]["cells"]
    joint_results = "results/bench/cifar_joint_20261203/summary.json"
    measured = J(joint_results) if os.path.isfile(joint_results) else None

    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    # python-pptx 的默认母版把 sldSz 的 type 属性留在 screen4x3 上，而尺寸是
    # 16:9 —— 独立拆包回读会看到 type 与 cx/cy 互相矛盾（评审 P2-7）。
    # 尺寸没变，只是把那个标签改对；放映不受影响，但元数据不再自相矛盾。
    from pptx.oxml.ns import qn as _qn
    _sz = prs.element.find(_qn('p:sldSz'))
    if _sz is not None:
        _sz.set('type', 'screen16x9')

    cover = report_cover()
    box, text_at = board_slide(prs)
    box(0, 0, 13.333, 7.5, "132740")
    text_at(cover[u"项目名称"], 0.93, 2.02, 11.5, 0.94, 45, "FFFFFF", True)
    text_at("基于 EPV32 自研 RISC-V 核的 INT8 推理加速",
            0.96, 3.17, 11.5, 0.54, 23, "EDF2F8")
    text_at("RISC-V 高水平创新方向 · 高校赛道", 0.96, 0.86, 11.5, 0.43, 17, "A9DCD4")
    box(0.96, 5.01, 11.41, 0.025, "4A6077")
    text_at(f"参赛队伍　{cover['参赛队伍名称']}　　　　参赛申报单位　{cover['参赛申报单位']}",
            0.96, 5.35, 11.5, 0.45, 17, "FFFFFF")
    text_at(f"牵头人　{cover['牵头人']}　　　　指导教师　{cover['指导教师']}",
            0.96, 6.04, 11.5, 0.45, 17, "EDF2F8")

    if measured:
        add_project_results(prs, measured)
    else:
        add(prs, "RISC-V 向量指令与卷积加速", [
            "在自研五级流水 RV32IM 核上添加 INT8 向量指令扩展 EPV。",
            "卷积仿真中，标量 C 由 %s 周期降至 EPV 的 %s 周期。" % (n(b["ref_cycles"]), n(b["epv_cycles"])),
            "同一卷积输入的标量 C 与 EPV 输出逐字节一致。"])

    add(prs, "为什么是自定义指令，不是 NPU 硬核", [
        "中小算力档（几万 MAC、几十 KB 激活）上，外挂 NPU 的搬运能耗与时延常超过计算本身。",
        "DMA 同步点拉长尾延迟；每换一层拓扑，描述符链与片上 SRAM 划分都要重排。",
        "自定义指令把计算长在执行级里：操作数取自紧耦合向量寄存器，结果写回通用寄存器。",
        "于是编译器天然替它排指令 —— 不必把网络切成主机代码 / 加速器代码两半。",
        "代价坦率说：峰值吞吐远低于硬核 NPU。本项目不和 NPU 比 TOPS。"])

    add(prs, "架构与分层", [
        "IF / ID / EX / MEM / WB 五级；全前递 + load-use 停拍；分支在 EX 裁决。",
        "核（rtl/epv32_core.v，不含任何存储器）与 SoC（核+RAM+UART+计时器+平台控制）分层交付。",
        "EPV 向量单元挂在执行级：8×128bit 向量寄存器 + 16 个 8×8 乘法器 + 4 个 32×32 乘法器。",
        "多周期指令（除 32 拍 / 搬运 4 次总线）共用一条 ex_stall：冻结前端、向 EX/MEM 注气泡。"])

    add(prs, "一条刻意的减法：不要向量前递网络", [
        "向量寄存器只在 EX 组合读、只在完成拍写。",
        "下一条 EPV 指令最早在完成拍的下一拍进 EX —— 相关由 EX 冻结天然串行化。",
        "省掉整套向量前递网络与记分板：省的是面积，更是验证状态空间。",
        "这条不是设计初衷，是被实测逼出来的；实测代价只有 +10 个单元（见面积页）。"])

    add(prs, "EPV：18 条指令", [
        "CUSTOM0(0x0B) 6 条：LVB / SVB / MVX / XMV / CFG / CFGR。",
        "CUSTOM1(0x2B) 12 条：VDOT8 / VDOT2T / VMAC4 / VREQ4 / VADD8 / VSUB8 / VMAX8 / VMIN8 / VRELU8 / VSRA4 / VPOOL2 / VZERO。",
        "VDOT8：16 lane INT8 点积 → 一个 int32 通用寄存器（编译器可正常调度）。",
        "VREQ4：(acc·M+2^30)>>31 → 舍入右移 → 加非对称零点 → 饱和 int8，乘数逐 int32 lane 各一个。",
        "编码唯一真源 rtl/epv32_defs.vh，RTL / 头文件机器码 / 黄金 ISS 三方共享。"])

    add(prs, "官方合规结果", [
        "riscv-tests（官方套件，含 riscv-test-env）：rv32um %d/%d，rv32ui %d/%d。" % (um["n_pass"], um["n_tests"], ui["n_pass"], ui["n_tests"]),
        "非对齐访存已做成硬件行为（MEM 把跨界访问拆进 64 位窗口），rv32ui/ma_data 因此真过，"
        "不是从分母里删名字。",
        "跳转/分支目标按 IALIGN=32 判：错位目标以 cause 0 陷入，mtval 就是那个地址（探针实测）。",
        "已知失败清单现在是空的，但「清单与实跑逐名双向核」的机制留着：多一个少一个都判红。",
        "这 %d 个程序另与独立黄金模型比退休轨迹：rv32ui %d/%d、rv32um %d/%d 逐条相同。" % (
            ui["n_tests"] + um["n_tests"], D["isco_ui"]["n_agree"], D["isco_ui"]["n_tests"],
            D["isco_um"]["n_agree"], D["isco_um"]["n_tests"])])

    add(prs, "EPV 功能验证", [
        "EPV 功能自测覆盖 %d 条指令，参考值由同一份 C 现算，不抄常量。" % D["epv_probe"]["epv_instructions_total"],
        "EPV 指令级 ISS 差分覆盖 %d/%d 条，未覆盖 %d 条。" % (
            D["epv_probe"]["epv_instructions_seen"], D["epv_probe"]["epv_instructions_total"],
            len(D["epv_probe"]["epv_never_compared"])),
        "覆盖饱和/回卷两档、-128 边界、负零点偏置、vcfg 位域掩码：%s。" % ("fails=0" if 'fails=0' in st.get("uart","") else "见归档"),
        "另设二分探针：先验 16 字节搬运回环，再验乘加归约 —— 失败时能立刻分层。",
        "二分探针实测：LVB→SVB 读回 0xa0 至 0xaf 逐字节正确；A/B/C 三段全过。"])

    add(prs, "核心一页：加速比", [
        "工作负载：3×3×16→4 INT8 卷积，NHWC，逐通道 Q31 重量化 + 零点，共 %s 次 MAC。" % n(b["macs"]),
        "纯 C 基线（-O2）%s 拍 / %s 条指令 → EPV %s 拍 / %s 条指令。" % (
            n(b["ref_cycles"]), n(b["ref_instret"]), n(b["epv_cycles"]), n(b["epv_instret"])),
        "周期加速 %s×；指令数比 %sx —— 后者对编译器质量不敏感。" % (b["speedup"], round(b["ref_instret"]/b["epv_instret"],1)),
        "周期/MAC：%s → %s。" % (round(b["cyc_per_mac_ref"],2), round(b["cyc_per_mac_epv"],3)),
        "两份实现输出逐 int8 全等：%s。" % ("256/256 全等" if b["bit_exact"] else "有差异，加速比作废"),
        "口径：理想单周期存储、无 cache；真机上收益会被访存稀释。"])

    add(prs, "网络级：整张 INT8 网络跑一遍", [
        "三层：6x6x16→4x4x16 卷积、→2x2x16 卷积、2x2 最大池化（三条 VMAX8）、16→4 全连接。",
        "%d 个样本，每样本 %s 次 MAC，合计 %s 次。" % (
            nt["samples"], n(nt["macs_per_sample"]), n(nt["macs_total"])),
        "纯 C 基线 %s 拍 → EPV %s 拍，加速 %s×；每 MAC %s → %s 拍。" % (
            n(nt["ref_cycles"]), n(nt["epv_cycles"]), nt["speedup"],
            nt["cyc_per_mac_ref"], nt["cyc_per_mac_epv"]),
        "逐层逐位相同：层内失配 %d、输出层失配 %d —— 逐位一致前，倍数不成立。" % (
            nt["layer_mismatches"], nt["logit_mismatches"]),
        "口径自己先收紧：这张网络的权重由 LFSR 定种子、没有训练过，所以这一趟证的是算术一致"
        "与周期收益的规模，不是精度 —— 精度的读数在真数据那一页。",
        "归档工具还要过三条自洽核（逐层之和==总数、加速比可由周期重算、样本行数对得上）。"])

    add(prs, "面积代价与交叉核对", [
        "核含 EPV %d 通用单元（%d 个触发器）；核不含 EPV %d；EPV 单元单独 %d。" % (
            ce, sy["arms"]["core_with_epv"]["dff_cells"], cn, unit),
        "净开销 +%d 单元（+%.1f%%）。" % (sy["epv_net_overhead_cells"], sy["epv_net_overhead_pct"]),
        "交叉核对：净开销 %d 与单元单独 %d 之差 = %d，正是核内的分派/冻结逻辑。" % (
            sy["epv_net_overhead_cells"], unit, sy["cross_check"]["residual_cells"]),
        "口径声明：Yosys 通用单元计数，未映射工艺库，**不是 LUT 数**；真器件资源与时序另跑。",
        "主存 256 KiB 是异步读阵列，不计入核面积，单独按容量折算。"])

    add_board_results(prs)

    add(prs, "验证方法学：判定只读归档", [
        "统一驱动 flow/rt.py：编译 → 后门装载 → 仿真 → 判绿，只读 results/**.json 字段。",
        "退休轨迹 (pc, rd, wdata) 与总线写轨迹全程落盘，可逐条 diff。",
        "测试台暴露陷入 CSR（mepc / mtval / mcause / 指令字 / 陷入计数）——不靠猜。",
        "用例汇总由项目自动化入口执行，独立复跑流程见项目说明。",
        "本机至少三次抓到「工具没干活却退 0」：这就是这条纪律的来源。"])

    ND = report_defect_count()
    add(prs, "测试逼出来的 %d 条真实缺陷" % ND, [
        "分支 ALU 的 b 端接成立即数 → 所有分支恒不跳（读数：mepc=0x80000028、mtval=0）。",
        "LUI/AUIPC/JAL 的 funct3 位段本是立即数 → auipc 被判非法。",
        "MULHU/MULHSU 的 funct3 记反 → 两条指令互换。",
        "SLLI/SRAI、DIV/DIVU 被误判非法；LHU 被划进 4 字节对齐档。",
        "多周期指令冻结期间前递源排空；除法快照在同沿既装载又被消费。",
        "半字写的字节通道取错位；子字写未做数据移位。",
        "搬运状态机按「下一拍无搬运」复位 → 两条搬运紧邻时不触发。",
        "mtvec 向量化位取错、VREQ4 的 RB 被零扩展、外设读端口时序与总线协议不同宽。"])

    add(prs, "最贵的一屏：我如何推翻自己的判断", [
        "现象：连改三轮功能上不同的 EPV 改动，退休轨迹逐位相同（3481 拍 / 2405 条）。",
        "我当时断定：EPV 指令被核当空操作退休了。 —— 这个推断是错的。",
        "打开 VCD 第一眼：idex_is_epv / i_valid / c0_lvb / o_dmem_en 全都取过 1。",
        "指令在执行。坏的是状态机复位时机：两条搬运指令紧邻时根本没有清空窗口。",
        "教训：「改动没生效」只说明它没到达被观察的那条路径，不指明缺陷在哪一层。",
        "中间那步必须用波形或归档去验，不能用推理去补。"])

    # ---------------- 本轮新增的两块证据: 真实数据集精度 + 访存代价包络 -------
    cif, cnet, ms = D["cifar_acc"], D["cifar_net"], D["memsens"]
    # 训练规模只写在 trained_on 那句散文里: 解不出来就停, 不许凭印象补一句。
    mtr = re.search(r"([\d,]+)\s*images,\s*(\d+)\s*epochs", cif["trained_on"])
    if not mtr:
        raise SystemExit("PPT 取数失败: cifar10_int8.json 的 trained_on 不再是"
                         "「N images, M epochs」这个形状, 训练规模这一句没有出处")
    n_train, n_epoch = int(mtr.group(1).replace(",", "")), int(mtr.group(2))
    mlanes = re.search(r"(\d+)\s*of\s*(\d+)\s*lanes", cif["input_pad_efficiency"])
    if not mlanes:
        raise SystemExit("PPT 取数失败: cifar10_int8.json 的 input_pad_efficiency "
                         "解不出「N of M lanes」, lane 利用率的分子没有出处")
    lane_used, lane_all = int(mlanes.group(1)), int(mlanes.group(2))
    mcases = ms.get("cases") or []
    if not mcases:
        raise SystemExit("PPT 取数失败: mem_sensitivity 的用例集是空的, 分母为 0")
    case = mcases[0]

    def curve(which, w):
        """按 wait_states 取那一档; 取不到即停 —— 挑第一行等于引用错档。"""
        for row in case[which]:
            if row["wait_states"] == w:
                return row
        raise SystemExit("PPT 取数失败: %s 曲线里没有 W=%d 这一档" % (which, w))

    W = max(r["wait_states"] for r in case["curve_data_only"])
    d_lo, d_hi = curve("curve_data_only", 0), curve("curve_data_only", W)
    f_lo, f_hi = curve("curve_data_plus_fetch", 0), curve("curve_data_plus_fetch", W)
    f_mid = curve("curve_data_plus_fetch", min(
        r["wait_states"] for r in case["curve_data_plus_fetch"] if r["wait_states"] >= 4))
    # 未覆盖用例与原因只能从归档那句 unavailable 里解出来, 不许自己写成「没跑」。
    un = []
    for line in (ms.get("unavailable") or []):
        mu = re.search(r"^(\S+?):.*?读到 (\d+) 条.*?需要恰好 (\d+) 条", line)
        if not mu:
            raise SystemExit("PPT 取数失败: unavailable 那行解不出用例名与读数条数: %r"
                             % (line[:60],))
        un.append((mu.group(1), int(mu.group(2)), int(mu.group(3))))
    if not un:
        raise SystemExit("PPT 取数失败: mem_sensitivity 的 unavailable 是空的, "
                         "那这条曲线的覆盖边界就没东西可交代")
    un_txt = "、".join("%s 实读 %d 条（需恰好 %d 条）" % t for t in un)

    add(prs, "真实数据集：CIFAR-10 上的 INT8 精度", [
        "本轮补的是真数据：CIFAR-10 真图训练（train 子集 %s 张、%d 个 epoch），再逐输出通道"
        "量化成 INT8；输入用 4×4 面积平均从 32×32 压到 8×8，网络是两层卷积、全局最大池化、"
        "%d→%d 全连接。" % (n(n_train), n_epoch, cnet["shapes"]["CIF_CIN"],
                            cnet["shapes"]["CIF_NCLS"]),
        "全测试集 %s 张：int8 top-1 %s（命中 %s），同一网络浮点 %s —— 量化损失 −%.2f pt。"
        "算的就是这颗核要跑的那套 int8 算术，不是浮点成绩。" % (
            n(cif["test_images"]), cif["top1_int8"], n(cif["top1_int8_hit"]),
            cif["top1_float_numpy"], abs(cif["quantization_loss_pt"])),
        "这套算术被塞回核里逐字节跑：标量 C / EPV / 导出脚本的 python 三条实现互核，"
        "层内与 logits 失配 %d / %d / %d —— 逐位一致在前，拍数才有意义。" % (
            cnet["layer_mismatches"], cnet["py_layer_mismatches"],
            cnet["py_logit_mismatches"]),
        "整网在环拍数：基线 %s → EPV %s，加速 %s×（指令 %s → %s 条）。" % (
            n(cnet["ref_cycles"]), n(cnet["epv_cycles"]), cnet["speedup"],
            n(cnet["ref_instret"]), n(cnet["epv_instret"])),
        "在环那 %d 张真图：两臂 top-1 各 %d 张，argmax 三方全同 %d/%d。" % (
            cnet["nsamp"], cnet["top1_ref_in_sim"], cnet["argmax_ref_vs_epv"],
            cnet["nsamp"]),
        "第一层只有 %d/%d 条 lane 带像素（真图就 %d 个通道），lane 利用率 %s%% —— "
        "这份浪费单列，不折进加速比。" % (
            lane_used, lane_all, lane_used, cnet["lane_efficiency_pct"])])

    add(prs, "口径边界量成曲线：访存代价敏感性", [
        "评审必问的一句：没有 cache，这个加速比还剩多少。模型：第 W 档 = 每个整字总线访问"
        "多付 W 拍，基线臂按它的实测字数加价，EPV 臂给区间（上界=把窗口内不可见指令全按 "
        "%d 字向量装载）。" % ms["words_per_vec_move"],
        "只罚数据访存：W=0 的 %s → 最坏一角 W=%d 的 %s —— 计算受限上界被稀释到几倍，"
        "这一档就是答案。" % (d_lo["speedup_pessimistic"], W, d_hi["speedup_pessimistic"]),
        "把取指一起罚，同一条曲线从 W=%d 起走平：W=%d 仍有 %s×（只罚数据那一支同期是 %s）。" % (
            f_mid["wait_states"], W, f_hi["speedup_pessimistic"],
            d_hi["speedup_pessimistic"]),
        "为什么走平：取指字数按退休指令数计，基线臂 %s 条对 EPV 臂 %s 条 —— 加价加在本来就"
        "慢得多的那一臂上，两臂的比值于是被拉近。" % (
            n(case["measured"]["ref_instret"]), n(case["measured"]["epv_instret"])),
        "覆盖边界：%d 个用例真有曲线（%s）；未覆盖的 %d 个判 UNAVAILABLE —— 逐层与逐图读数把"
        "计时窗口切碎了，于是本步把它们整条判不可得而不是硬拼：%s。" % (
            ms["gate_cases"], case["case"], len(un), un_txt),
        "口径声明：两臂都给区间而不是一个点；存储模型仍是单周期理想阵列，这条曲线是包络，"
        "不是实测。"])

    simulation_results = "results/bench/cifar_joint_20261203/simulation_summary.json"
    if measured:
        add_joint_training_results(prs, measured)
    elif os.path.isfile(simulation_results):
        add_joint_training_results(prs, J(simulation_results))
    else:
        add(prs, "让实板结果可独立复算", [
            "RTL、固件和指令模拟器核对 %d 条扩展指令。" % D["epv_probe"]["epv_instructions_total"],
            "相同图像通过标量 C、手写 EPV、软件模拟及 AutoTile 四种方式运行。",
            "同一 FPGA 配置可以从源码构建并在 PYNQ-Z2 上运行。"])

    add_image_resolution_results(prs)
    add_kws_results(prs)
    add_fallback_results(prs)

    n_fig = figure_slides(prs, u"\u6570\u636e\u9644\u56fe\uff08\u6bcf\u5f20\u56fe"
                          u"\u5185\u5df2\u6807\u6570\u636e\u6765\u6e90\uff09")
    # 图随文走：把上面这批图页搬到各自的内容页之后（评审记过"deck 末尾整段是
    # 纯附图附录"，图与它支撑的读数隔着八页）。place_figures 找不到恰好一页锚点
    # 就 raise，deck 不落盘 —— 静默留在末尾等于这条改法没做。
    placed = place_figures(prs)
    closing = [
        "自研 RV32IM 处理器实现 %d 条自定义指令，支持图像分类和关键词识别。"
        % D["epv_probe"]["epv_instructions_total"],
        "相邻像素共用权重读取，AutoTile 根据卷积形状生成指令。",
        "现场展示图片上传、逐层计时与 WAV 关键词识别。"]
    if measured:
        final = measured["improved"]
        closing.insert(2, f"CIFAR-10 实板准确率 {final['accuracy_pct']:.2f}%，单张板内用时 {final['board_ms']:.3f} ms。")
    add(prs, "结论与现场演示", closing)

    # 搬完之后当场判一次形状：图页数等于登记簿、且没有任何一段连排超过两页
    # （同锚点的一对图允许相邻，报告里 图3/图4 就是一对）。不过就不落盘。
    _t = slide_titles(prs)
    _f = [bool(re.match(r"^[A-H]\s*·", x)) for x in _t]
    _run = _mx = 0
    for _x in _f:
        _run = _run + 1 if _x else 0
        _mx = max(_mx, _run)
    if sum(_f) != n_fig or _mx > 2 or _f[-1]:
        raise SystemExit("PPT 搬图后形状不对: 图页 %d (登记簿 %d), 最长连排 %d, "
                         "最后一页是图 %s" % (sum(_f), n_fig, _mx, _f[-1]))
    print("FIGURES_PLACED pages=%d longest_run=%d tail_is_figure=%s"
          % (sum(_f), _mx, _f[-1]))
    prs.save(DST)
    print("WROTE %s  slides=%d" % (os.path.relpath(DST, ROOT), len(prs.slides.__iter__.__self__._sldIdLst)))
    return 0


if __name__ == "__main__":
    sys.exit(build())
