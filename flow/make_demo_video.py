#!/usr/bin/env python3
"""Build the EPV32 demo video from stored simulation and PYNQ-Z2 results.

Run with --dry for the timeline, --check-only to validate the scene plan,
or --no-audio to produce the captioned replay without synthesized narration.
"""
import hashlib
import io
import json
import os
import re
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.join(ROOT, "flow"))
from pynq_results import (
    AUTOTILE_SOURCE as SOURCE, CIFAR_IMAGE_RESULTS, KWS_STREAM_COMPARISON, TIMING, UTILIZATION,
    read_pynq_implementation, read_pynq_results,
)
from atomic_json import write_json_atomic                    # noqa: E402

DEMO = os.path.join("results", "demo")
OUT_MP4 = os.path.join(DEMO, "demo_video.mp4")
OUT_JSON = os.path.join(DEMO, "demo_video.json")
W, H, FPS = 1280, 720, 10
LIMIT_S, LIMIT_MB = 600.0, 100.0
TARGET_S = 420.0
LINE_H = 22
TOP_Y, BOT_Y = 78, 660                 # 正文可用区; 一屏放得下的行数:
CAP_LINES = (BOT_Y - TOP_Y) // LINE_H  # 超出就翻页, 不许静默截掉
FILL_FRAC = 0.45                       # 段内前多少时间用来"打字", 之后满屏
CAP_BAND_Y0, CAP_LINE_H = 664, 24      # 字幕条: 正文区到 660 为止, 664..720 是字幕
CAP_MAX_LINES = (H - CAP_BAND_Y0) // CAP_LINE_H   # 装不下就抛, 不许静默截掉半句
CAP_GEOM = []                            # 出片时填: [每行字数, 行数, 每页字数上限, 字宽]

# 本次运行里「印到画面上的每个承重读数」与它的出处（文件 + 归档键 + 字面打印串）。
# 它是成片与归档之间那条**内容级**同源判据的基础：哈希每趟都变（归档里有时间戳），
# 而 (文件, 键, 打印串) 三元组在同代 RTL 上必须逐字仍然成立。
KEY_READINGS = []
# 每页的字幕文本 = 该页要念的旁白（同一串字符既上屏又进音轨，不会出现两说一套）。
CAPTIONS = {}
CAP_STATS = {}

# 画面里允许出现的"结构性"数字: 它们描述的是形状/量程而不是测量结果。
# 白名单要窄 —— 往里塞 45/60/90 这类数就等于允许编造"60 倍加速"。
SHAPE_OK = {"0", "1", "2", "3", "4", "5", "7", "8", "9", "16", "31", "32",
            "64", "128", "256", "512", "1024", "4096", "65536",
            "2026"}                              # 报告封面的年份

CJK_FONT_CANDIDATES = [
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
    r"C:\Windows\Fonts\simsun.ttc",
]
ASCII_FONT_CANDIDATES = [
    r"C:\Windows\Fonts\consola.ttf",
    r"C:\Windows\Fonts\cour.ttf",
]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(65536), b""):
            h.update(b)
    return h.hexdigest()


def read(p):
    with io.open(p, encoding="utf-8", errors="replace") as f:
        return f.read()


def jload(p):
    return json.loads(read(p))


# --------------------------------------------------------------- 语料与取数
def corpus():
    """本次可引用的全部读数来源 (文件 -> 文本)。数字只能从这里来。"""
    demo_sources = (
        "01_compliance_rv32ui.txt", "02_compliance_rv32um.txt",
        "03_epv_selftest.txt", "05_nn_bench.txt", "06_wave_probe.txt",
        "08_encoding_gate.txt",
    )
    want = [os.path.join(DEMO, name) for name in demo_sources]
    want += [
        "results/bench/nn_bench.json", "results/bench/nn_net.json",
        "results/synth/summary.json", "results/compliance/rv32ui.json",
        "results/compliance/rv32um.json", "results/isco/rv32ui.json",
        "results/bench/cifar10_int8.json", "results/bench/cifar10_net.json",
        "results/bench/mem_sensitivity.json", SOURCE, TIMING, UTILIZATION, KWS_STREAM_COMPARISON,
        CIFAR_IMAGE_RESULTS,
    ]
    have = {}
    for p in want:
        if os.path.isfile(p) and os.path.getsize(p):
            have[p.replace("\\", "/")] = read(p)
    return have


def lines_of(corpus, rel, keep=None, drop=()):
    """取某份产物的行 (去掉空行与 CR), 只留内容行。"""
    txt = corpus.get(rel, "")
    out = []
    for ln in txt.replace("\r\n", "\n").split("\n"):
        ln = ln.rstrip()
        if not ln:
            continue
        if any(d in ln for d in drop):
            continue
        out.append(ln)
    return (out[:keep] if keep else out)


def _dig(cur, parts, miss, k):
    """按点分路径取值, 支持字典键与列表下标 (cases.0.curve_data_only.5.speedup)。

    取不到就记进 miss 由调用方判红 —— 静默跳过会让整段读数从画面上消失而脚本
    一路绿 (见 json_lines 的说明)。
    """
    for part in parts:
        if isinstance(cur, dict):
            cur = cur.get(part)
        elif isinstance(cur, list) and part.isdigit() and int(part) < len(cur):
            cur = cur[int(part)]
        else:
            cur = None
        if cur is None:
            miss.append(k)
            return None
    return cur


def json_lines(corpus, rel, keys):
    """把归档里的若干字段印成画面行: 只印归档自己印得出的东西。

    取不到的键**必须**报出来：早先这里对缺键静默跳过，于是 "synthesis.epv"
    这种写错的路径会让整段器件读数从画面里消失而脚本一路绿 —— 少画一格比
    画错一格更难发现。
    """
    txt = corpus.get(rel)
    if not txt:
        raise AssertionError("画面要用 %s, 但语料里没有这份归档" % rel)
    d = json.loads(txt)
    out, miss = [], []
    for k in keys:
        cur = _dig(d, k.split("."), miss, k)
        if cur is None:
            continue
        # 打印格式必须与归档里的字面量一致：用 "%g" 会把 0.62405056... 印成
        # 0.624051，屏上那个数就不再逐字存在于任何归档里 —— 出处自检正是这样
        # 抓住它的（"造不出出处的数字" 与 "自己舍出来的数字" 是同一条判据）。
        shown = cur if isinstance(cur, str) else json.dumps(cur)
        out.append("%-46s %s" % (k, shown))
        KEY_READINGS.append({"file": rel, "key": k, "printed": shown})
    if miss:
        raise AssertionError("%s 里没有这些键: %s —— 键名写错会让整段读数静默消失"
                             % (rel, miss))
    return out


# --------------------------------------------------------------- 时间轴
def field(corpus, rel, key):
    """取一个归档字段的**字面打印串**，用来把数嵌进解释性的句子里。

    存在的理由：出处自检核的是「屏上每个数字逐字在语料里」，所以一句人话里的
    数字也必须是从归档现取的那个串，不能是格式化出来的另一个值。取不到键即抛。
    """
    txt = corpus.get(rel)
    if not txt:
        raise AssertionError("画面要用 %s, 但语料里没有这份归档" % rel)
    miss = []
    v = _dig(json.loads(txt), key.split("."), miss, key)
    if miss:
        raise AssertionError("%s 里没有键 %s —— 键名写错会让整段读数静默消失"
                             % (rel, key))
    shown = v if isinstance(v, str) else json.dumps(v)
    KEY_READINGS.append({"file": rel, "key": key, "printed": shown})
    return shown


def curve_rows(corpus, rel, key, heading):
    """把访存敏感性归档里的一组曲线印成表。

    六个 W 点全印, 一条都不挑 —— 只印好看的那几档就等于把曲线的形状替我说了。
    每个数都取归档里的字面量 (json.dumps 的打印形式与归档逐字一致)。
    """
    txt = corpus.get(rel)
    if not txt:
        raise AssertionError("画面要用 %s, 但语料里没有这份归档" % rel)
    d = json.loads(txt)
    miss, rows = [], []
    cases = _dig(d, ["cases"], miss, "cases")
    if not cases:
        raise AssertionError("%s 的 cases 是空的 —— 一条曲线都没有, 本段无从画" % rel)
    for r in _dig(cases[0], [key], miss, key) or []:
        vals = []
        for f in ("wait_states", "ref_cycles", "epv_cycles_lo", "epv_cycles_hi",
                  "speedup_at_epv_lo", "speedup_pessimistic"):
            if f not in r:
                miss.append("%s.%s" % (key, f))
                vals.append("?")
            else:
                vals.append(json.dumps(r[f]))
        rows.append("  W=%-3s 基线 %-9s EPV %-7s~%-7s 加速 %-8s 悲观 %s" % tuple(vals))
    if miss:
        raise AssertionError("%s 的曲线里没有这些字段: %s —— 键名写错会让整组读数"
                             "静默消失" % (rel, miss))
    if not rows:
        raise AssertionError("%s 的 %s 是空列表 —— 画一条空曲线比不画更糟"
                             % (rel, key))
    return [heading] + rows


def build_scenes(corpus):
    """返回 [(标题, 类型, 行列表, 计划秒数)]。每段的行全部现取自语料。"""
    b = json_lines(corpus, "results/bench/nn_bench.json",
                   ["macs", "ref_cycles", "epv_cycles", "speedup",
                    "bit_exact", "cyc_per_mac_ref", "cyc_per_mac_epv"])
    n = json_lines(corpus, "results/bench/nn_net.json",
                   ["macs_total", "ref_cycles", "epv_cycles", "speedup",
                    "bit_exact_per_layer", "samples"])
    y = json_lines(corpus, "results/synth/summary.json",
                   ["arms.core_with_epv.cells", "arms.core_no_epv.cells",
                    "epv_net_overhead_cells"])
    u = json_lines(corpus, "results/compliance/rv32ui.json", ["n_pass", "n_tests"])
    um = json_lines(corpus, "results/compliance/rv32um.json", ["n_pass", "n_tests"])
    is_ = json_lines(corpus, "results/isco/rv32ui.json",
                     ["n_agree", "n_tests", "all_agree"])
    # 本轮新增的两块证据: 真实数据集精度 + 在环周期数, 以及访存代价曲线。
    # 取数字段一律现读归档, 打印形式沿用归档里的字面量 (见 json_lines 的说明)。
    ci = json_lines(corpus, "results/bench/cifar10_int8.json",
                    ["dataset", "test_images", "top1_int8", "top1_int8_hit",
                     "top1_float_numpy", "quantization_loss_pt", "trained_on",
                     "network", "preprocessing", "input_pad_efficiency",
                     "dataset_tarball_sha256", "torch_version"])
    cc = json_lines(corpus, "results/bench/cifar10_net.json",
                    ["nsamp", "macs_exec", "macs_info", "ref_cycles", "epv_cycles",
                     "ref_instret", "epv_instret", "speedup", "lane_efficiency_pct",
                     "layer_mismatches", "py_layer_mismatches", "py_logit_mismatches",
                     "bit_exact_ref_vs_epv", "bit_exact_ref_vs_python",
                     "top1_ref_in_sim", "top1_epv_in_sim", "argmax_ref_vs_epv",
                     "verdict", "gate", "run_archive", "source"])
    mm = json_lines(corpus, "results/bench/mem_sensitivity.json",
                    ["gate", "gate_cases", "words_per_vec_move",
                     "cases.0.case", "cases.0.archive", "cases.0.zero_point_ok",
                     "cases.0.words_ref_data", "cases.0.words_epv_data",
                     "cases.0.words_ref_all", "cases.0.words_epv_all",
                     "cases.0.invisible_instr_ref", "cases.0.invisible_instr_epv",
                     "cases.0.measured.ref_instret",
                     "cases.0.measured.epv_instret"])
    nb_ratio = json_lines(corpus, "results/bench/nn_bench.json",
                          ["inst_ratio_x1000"])
    clock, samples = read_pynq_results(SOURCE)
    resources, wns, whs = read_pynq_implementation()
    board_rows = [
        "PYNQ-Z2 实板输出回放   |   FCLK0 = %s MHz" % clock,
        "出处：" + SOURCE, "",
    ]
    for row in (samples[3], samples[0]):
        cycles = row["cycles"]
        board_rows.extend([
            "样本 %s   |   标签 %s   |   预测 %s" % (
                row["id"], row["label"], row["top1"]["EPV"]),
            "标量 C %d 周期   /   手写 EPV %d 周期" % (cycles["SCALAR"], cycles["EPV"]),
            "AutoTile %d 周期   /   软件模拟 %d 周期" % (cycles["AUTOTILE"], cycles["EMUL"]),
            "十个分类分数：" + row["logits"], "",
        ])
    statuses = [line for line in corpus[SOURCE].splitlines()
                if line.startswith(("EPV-SELFTEST fails", "EQ01=", "REF_OK=", "AUTOTILE_DIFF="))]
    board_rows.append("   ".join(dict.fromkeys(statuses)))

    S = []
    S.append(("EPV32 · RISC-V 端侧 INT8 推理", "card", [
        "RISC-V 高水平创新方向 · 高校赛道",
        "PYNQ-Z2 实板输出与仿真结果回放",
        "",
        "EPV 执行 INT8 点积、重量化和饱和运算。",
        "四种实现同板比较，全部 %s 张内置图的分类分数与参考输出一致。" % len(samples),
        "AutoTile 用时 %d 周期，较手写 EPV 快 %.2f 倍。" % (
            samples[0]["cycles"]["AUTOTILE"], samples[0]["cycles"]["EPV"] / samples[0]["cycles"]["AUTOTILE"]),
        "",
        "实板输出出处：" + SOURCE,
    ], 35))
    S.append(("官方 riscv-tests 合规与轨迹比对", "term",
              ["$ python flow/rt.py riscv rv32ui", "$ python flow/rt.py riscv rv32um"]
              + lines_of(corpus, "results/demo/01_compliance_rv32ui.txt", 6)
              + lines_of(corpus, "results/demo/02_compliance_rv32um.txt", 6)
              + [""] + u + um + [""] + is_, 50))
    S.append(("自定义指令编码与一致性检查", "term",
              ["$ grep -n EPV_F7 rtl/epv32_defs.vh",
               "$ python tools/check_encoding_consistency.py",
               "$ python tools/check_encoding_consistency.py --selftest"]
              + lines_of(corpus, "results/demo/08_encoding_gate.txt", 22), 52))
    S.append(("EPV 逐条功能自测：参考值由同一份 C 现算", "term",
              ["$ python flow/rt.py bench sw/bench/epv_selftest.c"]
              + lines_of(corpus, "results/demo/03_epv_selftest.txt", 24), 52))
    S.append(("波形：一条 LVB 拆成 4 次整字总线访问", "term",
              ["$ python tools/vcd_probe.py   (读 results/wave/bisect.vcd.gz)"]
              + lines_of(corpus, "results/demo/06_wave_probe.txt", 20) + [
                  "", "说明：这一页来自一次 4200 拍的截窗运行，不是认证运行；",
                  "      它的归档单独带 tag，认证归档没被它写过。"], 55))
    S.append(("核心一页：同一件事少花多少周期，而且逐位一样", "term",
              ["$ python flow/rt.py bench sw/bench/nn_bench.c",
               "$ python tools/bench_archive.py"]
              + lines_of(corpus, "results/demo/05_nn_bench.txt", 20) + [""] + b, 62))
    S.append(("网络级：整张合成权重的 INT8 网络跑一遍", "term",
              ["$ python flow/rt.py bench sw/bench/nn_net.c",
               "$ python tools/net_archive.py"] + n + [
                  "", "注意：这张网络的权重是 LFSR 定种子生成的、没有训练过，所以",
                  "      这一屏证的是「算术逐位一致」与「周期收益的规模」，",
                  "      它不给精度；精度在下一屏，那份权重训练过。"], 48))
    S.append(("真实数据集：CIFAR-10 上量化网络的 top-1", "term",
              ["$ python tools/train_cifar_int8.py",
               "归档：results/bench/cifar10_int8.json"] + ci + [
                  "", "读法：top1_int8 与 top1_float_numpy 的差就是量化损失；",
                  "      test_images 是精度那个数的分母，trained_on 写明训练用了",
                  "      多少张真实图；权重与图像都按 nn_cifar.c 那套 int8 定点导出。"], 50))
    S.append(("在环：同一张 CIFAR-10 网络跑在周期精确模型上", "term",
              ["$ python flow/rt.py bench sw/bench/nn_cifar.c",
               "$ python tools/cifar_archive.py"] + cc + [
                  "读法：ref_cycles 是同算式的标量 C，两条 bit_exact 是与核、与",
                  "      python 导出侧的逐位核对；lane_efficiency_pct 是 3/16 lane",
                  "      携带像素的空转，它没折进加速比。"], 54))
    S.append(("访存代价：把「理想单周期存储」这个假设量成一条曲线", "term",
              ["$ python tools/mem_sensitivity.py"] + mm + [""] +
              curve_rows(corpus, "results/bench/mem_sensitivity.json",
                         "curve_data_only",
                         "只罚数据访问 curve_data_only：") + [""] +
              curve_rows(corpus, "results/bench/mem_sensitivity.json",
                         "curve_data_plus_fetch",
                         "数据 + 取指一起罚 curve_data_plus_fetch：") + nb_ratio + [
                  "", "读法：悲观那一列把 EPV 臂看不见的指令全当成 4 字向量装载；",
                  "      第二组曲线明显比第一组平，因为基线臂每拍都要取指、它的",
                  "      指令字数是 EPV 臂的几十倍（比值见上一行，单位千分之一）。"], 58))
    implementation_rows = [
        "完整系统布局后资源   |   已用 / 器件容量",
        "出处：" + UTILIZATION, "",
    ]
    for resource, (used, capacity, _) in resources.items():
        implementation_rows.append(f"{resource:18s}   {used} / {capacity}")
    implementation_rows.extend([
        "", "布线后建立 / 保持时间裕量：%s ns / %s ns" % (wns, whs),
        "出处：" + TIMING, "",
        "Yosys 通用单元计数：",
        *y,
    ])
    S.append(("PYNQ-Z2 布局资源与时序", "card", implementation_rows, 45))
    S.append(("PYNQ-Z2 CIFAR-10 实板推理", "card", board_rows, 65))
    old_stream_ms = field(corpus, KWS_STREAM_COMPARISON, "scalar_and_epv_20ms_poll.median_host_window_ms")
    stream_ms = field(corpus, KWS_STREAM_COMPARISON, "epv_2ms_poll.median_host_window_ms")
    scored_windows = field(corpus, KWS_STREAM_COMPARISON, "matching_windows")
    matched_scores = field(corpus, KWS_STREAM_COMPARISON, "python_scores_compared")
    final_ms = field(corpus, CIFAR_IMAGE_RESULTS, "kernel.optimized_ms")
    old_ms = field(corpus, CIFAR_IMAGE_RESULTS, "kernel.original_ms")
    accuracy = field(corpus, CIFAR_IMAGE_RESULTS, "test.accuracy_pct")
    score_count = field(corpus, CIFAR_IMAGE_RESULTS, "test.scores")
    S.append(("现场复现", "card", [
        "网页可上传图片，并显示 EPV32 实际使用的输入像素。",
        f"保留 8×8 输入。第二层卷积优化后，板内推理由 {old_ms} ms 降至 {final_ms} ms。",
        f"CIFAR-10 全测试集准确率 {accuracy}%，{score_count} 个实板分数与 Python 一致。",
        "数据来源：" + CIFAR_IMAGE_RESULTS,
        "",
        "单段语音模型连续回放时，每次处理一个重叠窗口。",
        f"{scored_windows} 个窗口，{matched_scores} 个分类分数逐项一致。",
        f"主机单窗用时中位数由 {old_stream_ms} ms 降至 {stream_ms} ms。",
        "",
        "& './flow/pynq_z2/ssh_run.ps1' -ClockMHz 25 -KwsStreamWav $wav",
        "",
        "实板配置与回放方法见 flow/pynq_z2/README.md。",
    ], 34))
    return S


def paginate(S, fonts):
    """把每段按'一屏放得下'翻页。

    早先版本把超出一屏的行直接丢掉（`if y > H-60: break`），于是画面少了一页
    而脚本一路绿 —— 少画一格比画错一格更难发现。这里先按字体真实折行，再按
    容量切页，段时长按行数分摊。
    """
    cjk, ascii_f = fonts
    out = []
    for title, kind, rows, sec in S:
        wrapped = []
        for ln in rows:
            f = ascii_f if _is_ascii(ln) else cjk
            wrapped.extend(_wrap(ln, f, W - 36))
        pages = [wrapped[i:i + CAP_LINES] for i in range(0, max(1, len(wrapped)),
                                                          CAP_LINES)]
        if not wrapped:
            pages = [[]]
        for j, pg in enumerate(pages):
            t = title if len(pages) == 1 else u"%s（%d/%d）" % (title, j + 1, len(pages))
            share = sec * (len(pg) / float(max(1, len(wrapped))))
            out.append((t, kind, pg, max(10, int(round(share)))))
    return out


def recorded_cps():
    """上一条音轨实测出来的语速（字/秒）。第一次出片时还没有它，返回 None。"""
    try:
        if os.path.isfile(OUT_JSON):
            c = jload(OUT_JSON).get("audio", {}).get("speech_rate_cps_measured")
            if c:
                return float(c)
    except Exception:
        pass
    return None


def build_captions(S, cps=None):
    """按页把讲稿的口播分下来，填 CAPTIONS。取不到讲稿即抛，不静默出无声片。"""
    import demo_narration as NR
    segs = NR.parse_script()
    use = cps or recorded_cps() or NR.DEFAULT_CPS
    # 每行能放几个汉字由**真正要画字幕的那个字体**量出来（不是凭眼力写 65）。
    from PIL import ImageFont
    path = [q for q in CJK_FONT_CANDIDATES if os.path.isfile(q)][0]
    fnt = ImageFont.truetype(path, 19)
    sample = u"端侧量化网络指令扩展周期精确仿真逐通道重量化"
    per_char = fnt.getlength(sample) / float(len(sample))
    per_line = int((W - 40) / per_char)
    max_chars = per_line * CAP_MAX_LINES
    caps, stats = NR.allocate([x[0] for x in S], [x[3] for x in S], segs, cps=use,
                              max_chars=max_chars)
    CAP_GEOM[:] = [per_line, CAP_MAX_LINES, max_chars, round(per_char, 2)]
    return caps, stats


def plan(corpus_map, cps=None, captions=True):
    """排时间轴的唯一路径：建段 -> 缩放 -> 翻页 -> 配旁白。
    --dry / 自检 / 编码都走它，所以字幕与音轨不可能各排一套时间轴。"""
    fonts = pick_fonts()
    KEY_READINGS[:] = []            # 承重读数的账从空重记（排在 build_scenes 之前）
    S = paginate(fit_timings(build_scenes(corpus_map)), fonts)
    if captions:
        CAPTIONS.clear()
        CAP_STATS.clear()
        caps, stats = build_captions(S, cps)
        CAPTIONS.update(caps)
        CAP_STATS.update(stats)
    return S


def total_seconds(S):
    return sum(s[3] for s in S)


def fit_timings(S, target=TARGET_S):
    """把各段时长按比例缩放到目标附近, 并保证整数秒、每段 ≥12 s。"""
    t = total_seconds(S)
    if t <= 0:
        raise AssertionError("时间轴总长为 0, 没有素材可放")
    k = target / t
    out = []
    for title, kind, rows, sec in S:
        # 行数多的段不许被压到读不完: 每行至少 0.55 s
        need = max(12.0, 0.55 * max(1, len(rows)))
        out.append((title, kind, rows, max(need, round(sec * k))))
    return out


# --------------------------------------------------------------- 数字出处
NUM = re.compile(r"\d[\d,]*\.?\d*")


def strip_commas(s):
    return s.replace(",", "")


def unsourced_numbers(S, corpus_text):
    """返回 [(段, 行, 数字)] —— 画面上印了但语料里没有的数。

    字幕也在扫描范围内：旁白是从讲稿来的，而讲稿里的数是人手写的转述，
    正是这条判据最该盯的东西（它不许「15.734」被讲成「15.73 倍」之外的任何值）。
    """
    hay = strip_commas(corpus_text)
    bad = []
    for title, _kind, rows, _sec in S:
        lines = list(rows) + [CAPTIONS.get(title, u"")]
        for ln in lines:
            if not ln:
                continue
            for tok in NUM.findall(ln):
                v = strip_commas(tok)
                if v in SHAPE_OK or v in hay:
                    continue
                # 允许 "8 分 30 秒" 这类时间轴自述与纯排版序号
                if re.search(u"分|秒|页|段|行|字|MB|GHz|MHz|ns|拍", ln):
                    continue
                bad.append((title, ln[:70], tok))
    return bad


# --------------------------------------------------------------- 渲染
def pick_fonts():
    from PIL import ImageFont
    cjk = ascii_f = None
    for p in CJK_FONT_CANDIDATES:
        if os.path.isfile(p):
            cjk = ImageFont.truetype(p, 21)
            break
    for p in ASCII_FONT_CANDIDATES:
        if os.path.isfile(p):
            ascii_f = ImageFont.truetype(p, 20)
            break
    if cjk is None or ascii_f is None:
        raise AssertionError("字体没找到: cjk=%s ascii=%s" % (cjk, ascii_f))
    return cjk, ascii_f


def assert_cjk_glyphs():
    """证明中文字形真的画得出来（选错字体只会画一排方框而脚本照样绿）。"""
    from PIL import ImageFont, ImageDraw, Image
    f = None
    for p in CJK_FONT_CANDIDATES:
        if os.path.isfile(p):
            f = ImageFont.truetype(p, 40)
            break
    if f is None:
        raise AssertionError("没有可用的中文字体, 画面会变成方框")
    def mask(ch):
        im = Image.new("L", (80, 60), 0)
        d = ImageDraw.Draw(im)
        d.text((2, 2), ch, font=f, fill=255)
        return list(im.tobytes())        # 不用 getdata: Pillow 14 会移除它
    a, b = mask(u"中"), mask(u"\ue009")     # 私有区码位: 缺字形时画的就是方框
    ink = sum(1 for v in a if v)
    if ink < 60:
        raise AssertionError("中文字形墨点只有 %d, 等于没画出来" % ink)
    if a == b:
        raise AssertionError("「中」与私有区码位点阵相同 —— 该字体没有 CJK 字形")
    return {"font": [p for p in CJK_FONT_CANDIDATES if os.path.isfile(p)][0],
            "ink_pixels_probe_CJK": ink}


def assert_scene_glyphs(S):
    """把本片**实际要画的**每个非 ASCII 字符逐个试画, 与私有区码位比点阵。

    assert_cjk_glyphs 只拿「中」一个字证明字体选对了, 但一句新加的旁白里只要
    有一个字符不在字体里 (箭头、全角符号都算), 画面上就是一个方框而脚本一路绿
    —— 评委看到的坏字形没人知道。所以这条按本次字符集来核。
    """
    from PIL import ImageFont, ImageDraw, Image
    path = [p for p in CJK_FONT_CANDIDATES if os.path.isfile(p)][0]
    f = ImageFont.truetype(path, 40)

    def mask(ch):
        im = Image.new("L", (80, 60), 0)
        ImageDraw.Draw(im).text((2, 2), ch, font=f, fill=255)
        return list(im.tobytes())

    box = mask(u"\ue009")
    chars = set()
    for title, _kind, rows, _sec in S:
        for txt in [title] + list(rows) + [CAPTIONS.get(title, u"")]:
            chars.update(ch for ch in txt if ord(ch) > 127)
    missing = sorted(ch for ch in chars if mask(ch) == box)
    if missing:
        raise AssertionError("字体 %s 画不出这些字符 (会变成方框): %s"
                             % (os.path.basename(path),
                                " ".join("\\u%04x" % ord(c) for c in missing)))
    return {"font": os.path.basename(path),
            "distinct_non_ascii_chars_policed": len(chars),
            "missing_glyphs": 0}


def _wrap(text, font, px):
    """按像素宽度折行。直接截断会把一行读到一个没写完的半句 —— 画面里宁可
    折两行，也不要出现被切掉的尾巴。"""
    out, cur = [], ""
    for ch in text:
        if font.getlength(cur + ch) <= px:
            cur += ch
            continue
        out.append(cur)
        cur = ch
    out.append(cur)
    return out or [""]


def frame_image(title, rows, cursor, fonts, hold=False):
    from PIL import Image, ImageDraw
    cjk, ascii_f = fonts
    im = Image.new("RGB", (W, H), (12, 14, 18))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, W, 46], fill=(28, 34, 46))
    d.text((18, 11), title, font=cjk, fill=(226, 232, 240))
    d.text((18, 58), "$ " + "=" * 60, font=ascii_f, fill=(70, 80, 96))
    y = 78
    shown = 0
    for ln in rows:
        if shown >= cursor:
            break
        f = ascii_f if _is_ascii(ln) else cjk
        for seg in _wrap(ln, f, W - 36):
            if y > H - 60:
                raise AssertionError(
                    "一段画不下了: %r 第 %d 行溢出 (CAP_LINES=%d) —— "
                    "翻页的容量算法与实际渲染不一致" % (title, shown, CAP_LINES))
            col = (226, 232, 240)
            if ln.startswith("$"):
                col = (122, 200, 255)
            elif (ln.startswith(u"注意") or u"未做" in ln or u"还没" in ln
                  or ln.startswith(u"      实物")):
                col = (250, 180, 90)
            d.text((18, y), seg, font=f, fill=col)
            y += 22
        shown += 1
    if hold:
        d.rectangle([W - 250, 8, W - 18, 40], fill=(46, 54, 70))
        d.text((W - 240, 14), "本段读数已停在满屏", font=cjk, fill=(150, 162, 180))
    d.text((18, H - 26), u"EPV32 · 实板输出与仿真结果回放",
           font=cjk, fill=(90, 100, 116))
    return im


def _is_ascii(s):
    try:
        s.encode("ascii")
        return True
    except UnicodeEncodeError:
        return False


_CAP_FONT = [None]


def cap_font():
    from PIL import ImageFont
    if _CAP_FONT[0] is None:
        cands = [p for p in CJK_FONT_CANDIDATES if os.path.isfile(p)]
        if not cands:
            raise AssertionError("找不到中文字体，字幕画不出来")
        _CAP_FONT[0] = ImageFont.truetype(cands[0], 19)
    return _CAP_FONT[0]


def draw_caption(bgr, text):
    """把这一页要念的旁白原样烧进字幕条 —— 音轨念的是同一串字符。

    装不下即抛，不许截半句：一句说不完的字幕比没有字幕更糟，而归档里那句是完整的。
    字幕与音轨同源这条设计的目的：改旁白只改讲稿一处，不会出现「说的是一套、
    屏上是另一套」那种本包刚被抓住过的代际漂移。
    """
    if not text:
        return bgr
    import cv2
    import numpy as np
    from PIL import Image, ImageDraw
    segs = _wrap(text, cap_font(), W - 40)
    if len(segs) > CAP_MAX_LINES:
        raise AssertionError("字幕装不下: %d 行 > %d 行 (%r) —— 这一页旁白太长"
                             % (len(segs), CAP_MAX_LINES, text[:30]))
    im = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(im)
    d.rectangle([0, CAP_BAND_Y0 - 6, W, H], fill=(6, 8, 12))
    y = CAP_BAND_Y0
    for s in segs:
        d.text((20, y), s, font=cap_font(), fill=(255, 214, 132))
        y += CAP_LINE_H
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)


def encode(S, fonts, path):
    import cv2
    import numpy as np
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = None
    written = 0
    for title, kind, rows, sec in S:
        n = int(round(sec * FPS))
        if vw is None:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            vw = cv2.VideoWriter(path, fourcc, FPS, (W, H))
            if not vw.isOpened():
                raise AssertionError("VideoWriter 打不开编码器 (fourcc=mp4v)")
        # 打字速度由 FILL_FRAC 决定, 与 reveal_check 共用同一个算式：
        # 第一版按整段线性铺开, 抽帧一看大半画面是空的。
        steps = max(1, min(len(rows), n))
        fill = max(1, int(round(n * FILL_FRAC)))
        cache = {}
        for i in range(n):
            if kind == "card":
                cursor = len(rows)
            else:
                cursor = min(len(rows), 1 + int((i + 1) * steps / float(fill)))
            hold = i >= n - FPS * 2
            key = (cursor, hold)
            if key not in cache:            # 同一屏内容只渲染一次 PIL
                im = frame_image(title, rows, cursor, fonts, hold)
                cache[key] = cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)
                cache[key] = draw_caption(cache[key], CAPTIONS.get(title, u""))
            vw.write(cache[key])
            written += 1
    if vw is not None:
        vw.release()
    return written


def measure(path):
    """从容器回读真实时长 —— 判据只认量出来的那个数。"""
    import cv2
    v = cv2.VideoCapture(path)
    if not v.isOpened():
        raise AssertionError("成片写完了却回读不了: %s" % path)
    fps = v.get(cv2.CAP_PROP_FPS)
    frames = int(v.get(cv2.CAP_PROP_FRAME_COUNT))
    ok, fr = v.read()
    shape = None if not ok else tuple(fr.shape[:2])
    v.release()
    if frames <= 0 or fps <= 0:
        raise AssertionError("容器里的帧数/帧率不合法: frames=%d fps=%s" % (frames, fps))
    return {"frames_measured": frames, "fps_measured": fps,
            "duration_measured_s": round(frames / fps, 1),
            "first_frame_readable": bool(ok), "frame_shape": list(shape or [])}


# --------------------------------------------------------------- 自检
def reveal_check(S):
    """到每段的 70% 时画面必须已经满屏 —— 否则观众看到的是大半段空屏。

    这条判据与 encode 用同一个 FILL_FRAC/steps 算式（不另写一遍），
    它抓的是"排版计划"层面的错，不需要真的把片子编出来再看。
    """
    bad = []
    for title, kind, rows, sec in S:
        if kind == "card" or not rows:
            continue
        n = int(round(sec * FPS))
        steps = max(1, min(len(rows), n))
        fill = max(1, int(round(n * FILL_FRAC)))
        i = int(0.7 * n)
        cursor = min(len(rows), 1 + int((i + 1) * steps / float(fill)))
        if cursor < len(rows):
            bad.append("SLOW-REVEAL: %r 到 %.0f%% 处只露出 %d/%d 行"
                       % (title[:24], 70.0, cursor, len(rows)))
    return bad


def selfcheck(S, corpus_map):
    """出片前必须全过；任何一条不过就不落 mp4。"""
    ct = "\n".join(name + "\n" + text for name, text in corpus_map.items())
    problems = []
    uns = unsourced_numbers(S, ct)
    if uns:
        problems.append("DRAWN-NOT-IN-ARCHIVE: %d 处, 首例 %s / %r"
                        % (len(uns), uns[0][2], uns[0][1]))
    problems += reveal_check(S)
    # 字幕超行也排在编码之前：渲染端那条「装不下就抛」的断言是对的，但它抛在
    # 已经写完 5000 帧之后 —— 产物被删、这一趟白跑。这里提前判，同一把尺子
    # （同一个字体、同一个 CAP_MAX_LINES），不另写第二份容量算式。
    if CAPTIONS:
        over = []
        for t, txt in sorted(CAPTIONS.items()):
            if txt and len(_wrap(txt, cap_font(), W - 40)) > CAP_MAX_LINES:
                over.append((t[:18], len(_wrap(txt, cap_font(), W - 40))))
        if over:
            problems.append("CAPTION-OVERFLOW: %d 页字幕超过 %d 行, 首例 %r "
                            "(每页上限 %s 字)"
                            % (len(over), CAP_MAX_LINES, over[0],
                               CAP_GEOM[2] if CAP_GEOM else "?"))
    tot = total_seconds(S)
    if tot > LIMIT_S:
        problems.append("TOO-LONG: 计划 %.0f s 超过赛题上限 %.0f s" % (tot, LIMIT_S))
    if tot < 0.6 * TARGET_S:
        problems.append("TOO-SHORT: 计划 %.0f s 短于目标 %.0f s 的六成"
                        % (tot, TARGET_S))
    empty = [s[0] for s in S if not s[2]]
    if empty:
        problems.append("EMPTY-SCENE: %s" % empty)
    return problems, tot, uns


def frame_account(written, meas):
    """编码器数出来的帧数 vs 容器里量出来的帧数 —— 不等就是有一边在说谎。

    这条判据的来历：第一版 encode 在补齐每段尾巴时只加计数器不写帧，sidecar
    于是报 507 s 而容器实测 498 s。时长/体积是赛题的硬指标，必须由**回读**
    决定；把两个数放在一起比，才不至于又变成"自己数给自己看"。
    """
    got = meas.get("frames_measured")
    if written != got:
        return ("FRAMES-MISMATCH: 编码器写了 %d 帧, 容器里 %d 帧 (差 %+d) —— "
                "sidecar 的时长不可信" % (written, got, written - (got or 0)))
    if not meas.get("first_frame_readable"):
        return "UNREADABLE: 成片回读不到第一帧"
    return None


def main(argv):
    os.chdir(ROOT)
    corpus_map = corpus()
    if not corpus_map:
        raise SystemExit("没有可读取的演示数据。")
    S = plan(corpus_map)
    tot = total_seconds(S)
    if "--dry" in argv:
        for i, (t, k, r, s) in enumerate(S):
            print("scene %2d  %-5s %4ds %3d lines  %s" % (i, k, s, len(r), t[:46]))
        print("DRY_TOTAL_S %.0f (上限 %.0f, 目标 %.0f)  语料 %d 份  一屏 %d 行"
              % (tot, LIMIT_S, TARGET_S, len(corpus_map), CAP_LINES))
        return 0

    problems, tot, uns = selfcheck(S, corpus_map)
    if problems:
        for x in problems:
            print("SELF-CHECK-FAIL: " + x)
        print("NOT_REACHED: 未编码, 不落 %s" % OUT_MP4)
        return 1
    if "--check-only" in argv:
        print("DEMO_VIDEO_SELFCHECK_OK %d 段 / %.0f s / 无越界数字" % (len(S), tot))
        return 0

    fonts = pick_fonts()
    glyph = assert_cjk_glyphs()
    glyph["per_scene_char_audit"] = assert_scene_glyphs(S)
    t0 = time.time()
    written = encode(S, fonts, OUT_MP4)
    meas = measure(OUT_MP4)
    size = os.path.getsize(OUT_MP4)
    dur = meas["duration_measured_s"]
    # 时长以容器回读为准；自己数出来的帧数与量出来的不一致就是 bug，不许静默
    acct = frame_account(written, meas)
    if acct:
        os.remove(OUT_MP4)
        raise SystemExit("SELF-CHECK-FAIL: " + acct + "，已删除产物")
    if dur > LIMIT_S:
        os.remove(OUT_MP4)
        raise SystemExit("SELF-CHECK-FAIL: 编码后实测 %.0f s 超上限, 已删除产物" % dur)
    if size > LIMIT_MB * 1024 * 1024:
        os.remove(OUT_MP4)
        raise SystemExit("SELF-CHECK-FAIL: 编码后 %.1f MB 超 100 MB, 已删除产物"
                         % (size / 1048576.0))
    # ---- 解说音轨：合成 -> 装配 -> 混流 -> 从容器回读自证 ------------------
    # 音轨失败时**不许**留一段无声片而 sidecar 说它有声音：audio_block 保持 None,
    # 下面的 not 列表就会重新写上「没有解说音轨」，并把失败原因留在 audio_error 里，
    # 整步以非零退出。`not` 由本函数算出来的状态导出，不是抄一份写死的话。
    audio_block, audio_err = None, None
    if "--no-audio" not in argv:
        import tempfile
        import demo_narration as NR
        wk = tempfile.mkdtemp(prefix="epv32_narr_")
        try:
            titles = [x[0] for x in S]
            secs = [x[3] for x in S]
            audio_block = NR.emit_audio(titles, secs, CAPTIONS, OUT_MP4, wk)
            size = os.path.getsize(OUT_MP4)
            meas = measure(OUT_MP4)
            dur = meas["duration_measured_s"]
            acct = frame_account(written, meas)
            if acct:
                raise AssertionError(acct)
            if size > LIMIT_MB * 1024 * 1024 or dur > LIMIT_S:
                raise AssertionError("混流后 %.0f s / %.1f MB 超上限"
                                     % (dur, size / 1048576.0))
        except Exception as e:
            # 混流已经把 mp4 换掉了。这时候如果只报错不留痕迹，盘上就是一份
            # 「成片是新的、sidecar 是上一份」的错位交付件 —— 所以连产物一起删，
            # 让下一步（demo.sh 或人）必须重出，而不是拿一份与 sidecar 不符的片子交上去。
            audio_err = repr(e)[:300]
            audio_block = None
            if os.path.isfile(OUT_MP4):
                os.remove(OUT_MP4)
            raise SystemExit("SELF-CHECK-FAIL(音轨): %s；已删除 %s，重跑本命令可再出"
                             % (audio_err, OUT_MP4))
        finally:
            import shutil
            shutil.rmtree(wk, ignore_errors=True)
    has_audio = bool(audio_block)
    clock, samples = read_pynq_results()
    resources, wns, whs = read_pynq_implementation()
    out = {
        "what": "PYNQ-Z2 实板输出与仿真结果回放",
        "board": "PYNQ-Z2",
        "board_result": {"clock_mhz": clock, "samples": samples,
                         "resources": resources, "wns_ns": wns, "whs_ns": whs},
        "capture_type": "recorded_output_replay",
        "audio_mode": "synthesized" if has_audio else "silent",
        "audio": audio_block or {"error": audio_err or "本次以 --no-audio 出片"},
        "audio_error": audio_err,
        "file": OUT_MP4.replace("\\", "/"),
        "sha256": sha(OUT_MP4),
        "duration_s": dur, "limit_duration_s": LIMIT_S,
        "size_bytes": size, "limit_size_bytes": int(LIMIT_MB * 1048576),
        "fps": FPS, "resolution": "%dx%d" % (W, H),
        "frames_written": written, "lines_per_screen": CAP_LINES,
        "measured_from_container": meas,
        "how_to_read": ("duration_s 是 cv2 回读容器得到的 frames/fps, "
                        "不是编码器自己数的帧数; 两者不等时本工具删掉产物并退出非零"),
        "codec": ("libx264+aac" if has_audio else "mp4v"),
        "encode_wall_s": round(time.time() - t0, 1),
        "scenes": [{"i": i, "title": t, "kind": k, "seconds": s, "lines": len(r),
                    "caption_chars": len(CAPTIONS.get(t, u""))}
                   for i, (t, k, r, s) in enumerate(S)],
        "number_provenance": {
            "rule": "屏上每个数字必须逐字出现在下列语料里; 白名单只放算式记号; "
                    "成片自己的运行日志不在语料内(它会回显自检造的假数); "
                    "字幕与音轨同源，所以旁白里的数也走同一条判据",
            "corpus_files": sorted(corpus_map),
            "corpus_sha256": {f: sha(f) for f in sorted(corpus_map)},
            "corpus_sha256_is_a_verdict": False,
            "why_not_a_verdict": u"这些归档里带时间戳，每复跑一趟哈希就变；拿它当判据 "
                                 u"会造出一发永远红的门。真正的判据是 key_readings：",
            "key_readings": list(KEY_READINGS),
            "key_readings_count": len(KEY_READINGS),
            "unsourced_numbers_on_screen": len(uns),
        },
        "caption_geometry": {
            "chars_per_line": CAP_GEOM[0] if CAP_GEOM else None,
            "max_lines": CAP_MAX_LINES, "per_page_char_cap": CAP_GEOM[2] if CAP_GEOM else None,
            "measured_with": "PIL ImageFont.getlength(样本串) / 字数, 与实际渲染同字体同字号",
        },
        "narration_allocation": {
            "chars_spoken_total": sum(v.get("chars_used", 0) for v in CAP_STATS.values()),
            "chars_available_total": sum(v.get("chars_total", 0) for v in CAP_STATS.values()),
            "sentences_dropped_for_process_language":
                sum(v.get("sentences_dropped_for_process_language", 0)
                    for v in CAP_STATS.values()),
            "sentences_dropped_by_length":
                sum(v.get("sentences_dropped_by_length", 0) for v in CAP_STATS.values()),
            "pages_cut_mid_sentence": sorted(k for k, v in CAP_STATS.items()
                                             if v.get("mid_sentence_cut")),
            "per_page": CAP_STATS,
        },
        "cjk_font": glyph,
    }
    write_json_atomic(OUT_JSON, out)
    print("DEMO_VIDEO_OK %s  %.0f s  %.1f MB  %d 段  -> %s"
          % (out["resolution"], dur, size / 1048576.0, len(S), OUT_JSON))
    return 0


# --------------------------------------------------------------- 注入自检
def selftest():
    """每条注入必须落在它自己的判据上, 并打印原因里的关键词。"""
    fails = []
    os.chdir(ROOT)
    corpus_map = corpus()
    if not corpus_map:
        print("SELFTEST_HAS_NO_BASELINE: results/demo/ 为空, 请恢复演示输入归档")
        return 1
    # 先给真实产物留指纹：自检只读不写，最后再比一次。
    before = {p: sha(p) for p in (OUT_MP4, OUT_JSON) if os.path.isfile(p)}

    def run(S):
        probs, tot, uns = selfcheck(S, corpus_map)
        return probs, tot, uns

    base = plan(corpus_map)
    probs, tot, uns = run(base)
    if probs:
        print("[selftest] 健康时间轴已红, 无法给注入定级: %s" % probs[:3])
        return 1
    print("[selftest] healthy: %d 段 / %.0f s / 越界数字 %d" % (len(base), tot, len(uns)))

    # 1) 造一个归档里没有的数字 -> 必须被 unsourced 抓住并点名
    S = [list(x) for x in base]
    S[0][2] = S[0][2] + ["加速比 187.421 倍"]
    probs, _t, uns = run([tuple(x) for x in S])
    if not any("DRAWN-NOT-IN-ARCHIVE" in p and "187.421" in p for p in probs):
        fails.append("fake-number: 没抓住造出来的 187.421: %s" % probs[:2])
    else:
        print("[selftest] fake-number   红作为 %s" % probs[0][:80])

    # 2) 超时长 -> 必须报 TOO-LONG 而不是照编
    S = [(t, k, r, 400) for (t, k, r, _s) in base]
    probs, tot2, _ = run(S)
    if not any("TOO-LONG" in p for p in probs):
        fails.append("too-long: %.0f s 竟然没报" % tot2)
    else:
        print("[selftest] too-long      红作为 %s" % [p for p in probs if "TOO-LONG" in p][0][:70])

    # 3) 空段 -> 必须报 EMPTY-SCENE
    S = [list(x) for x in base]
    S[3][2] = []
    probs, _t, _u = run([tuple(x) for x in S])
    if not any("EMPTY-SCENE" in p for p in probs):
        fails.append("empty-scene: 没抓住空段")
    else:
        print("[selftest] empty-scene   红作为 %s" % [p for p in probs if "EMPTY" in p][0][:70])

    # 4) 语料清空 -> 必须拒绝出片 (NO_CORPUS 路径在 main, 这里核判据本身)
    probs, _t, _u = selfcheck(base, {})
    if not any("DRAWN-NOT-IN-ARCHIVE" in p for p in probs):
        fails.append("no-corpus: 语料为空还放绿")
    else:
        print("[selftest] no-corpus     红作为 %s" % probs[0][:80])

    # 5) 打字太慢 -> 必须报 SLOW-REVEAL。把 FILL_FRAC 退回第一版的"整段线性"
    #    形状 (1.0) 就是当时的真实实现, 这条注入演的正是那次事故。
    globals()["FILL_FRAC"] = 1.0
    try:
        probs, _t, _u = run(base)
    finally:
        globals()["FILL_FRAC"] = 0.45
    if not any("SLOW-REVEAL" in p for p in probs):
        fails.append("slow-reveal: 整段线性打字竟然没被抓到")
    else:
        print("[selftest] slow-reveal   红作为 %s"
              % [p for p in probs if "SLOW" in p][0][:80])

    # 6) 帧数账: 编码器数的与容器量出来的不一致, 必须拒绝出片。
    #    两条对照一起放: 一致时不许报红, 差 88 帧时必须报出差多少。
    if frame_account(4982, {"frames_measured": 4982, "first_frame_readable": True}):
        fails.append("frames-equal: 两本账一致却被判红")
    d1 = frame_account(5070, {"frames_measured": 4982, "first_frame_readable": True})
    if not d1 or "FRAMES-MISMATCH" not in d1 or "88" not in d1:
        fails.append("frames-diff: 88 帧的差竟然放绿或没说清 (%r)" % d1)
    else:
        print("[selftest] frames-account  红作为 %s" % d1[:80])
    d2 = frame_account(100, {"frames_measured": 100, "first_frame_readable": False})
    if not d2 or "UNREADABLE" not in d2:
        fails.append("unreadable-frame: 回读不到第一帧却放绿 (%r)" % d2)

    # 7) 副作用: 注入不许碰真实产物
    after = {p: sha(p) for p in (OUT_MP4, OUT_JSON) if os.path.isfile(p)}
    if after != before:
        fails.append("side-effect: 自检改写了 %s"
                     % [p for p in after if before.get(p) != after.get(p)])
    else:
        print("[selftest] side-effect     成片与 sidecar 逐位未变 (%d 份)" % len(after))
    if fails:
        print("[selftest] SELFTEST_FAILED %d case(s)" % len(fails))
        for f in fails:
            print("   " + f)
        return 1
    print("DEMO_VIDEO_SELFTEST_OK: 5 条注入 + 3 条对照各自报出原因")
    return 0


if __name__ == "__main__":
    sys.exit(selftest() if "--selftest" in sys.argv else main(sys.argv[1:]))
