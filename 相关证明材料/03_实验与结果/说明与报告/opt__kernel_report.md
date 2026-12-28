# EPV32 卷积 kernel 枚举报告

## 口径

- 真实 Verilator、同一份 CIFAR-10 训练权重与 24 张测试图；标量 C、EPV、Python 参考逐层逐字节核对。
- 控制臂复现 `EPV_CYC=2271576`、`EPV_INST=1434528`、`lane_efficiency=43.83%`。有效 lane 口径不变，不把 padding 算成有效 MAC。
- PC 窗口计数来自退休指令真轨迹；CPI=EPV_CYC/EPV_INST，scalar glue 为窗口内全部非 EPV 指令。

## 每臂前后指标

| 臂 | EPV cycles | vs control | EPV inst | CPI | LVB | SVB | DOT8 | VMAC4 | scalar glue | lane% | 逐位 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| control16 | 2271576 | 1.000x | 1434528 | 1.584 | 200928 | 4992 | 179712 | 0 | 1031232 | 43.83 | PASS |
| dot4_nhwc | 2335704 | 0.973x | 1503480 | 1.554 | 234624 | 4992 | 179712 | 0 | 1067040 | 43.83 | PASS |
| dot8_nhwc | 1984776 | 1.144x | 1229688 | 1.614 | 212160 | 4992 | 179712 | 0 | 815712 | 43.83 | PASS |
| dot4_oc_major | 2451864 | 0.926x | 1584696 | 1.547 | 234624 | 4992 | 179712 | 0 | 1148256 | 43.83 | PASS |
| dot4_ws_x4 | 2322216 | 0.978x | 1667784 | 1.392 | 110208 | 4992 | 179712 | 0 | 1355760 | 43.83 | PASS |
| vmac_bcast4 | 1743552 | 1.303x | 1176576 | 1.482 | 96384 | 4992 | 0 | 86400 | 885288 | 43.83 | PASS |
| vmac_bcast8 | 1188168 | 1.912x | 748296 | 1.588 | 96384 | 4992 | 0 | 86400 | 500208 | 43.83 | PASS |
| vmac_bcast16 | 888168 | 2.558x | 515496 | 1.723 | 96384 | 4992 | 0 | 86400 | 289008 | 43.83 | PASS |
| vmac_bcast16_pad16 | 1636968 | 1.388x | 914568 | 1.790 | 189696 | 4992 | 0 | 179712 | 478128 | 43.83 | PASS |
| vmac_bcast16_tail | 888072 | 2.558x | 515400 | 1.723 | 96384 | 4992 | 0 | 86400 | 289008 | 43.83 | PASS |
| vmac_joint_space_channel | 10626024 | 0.214x | 8898792 | 1.194 | 141024 | 4992 | 0 | 104832 | 8630784 | 43.83 | PASS |

## 最佳实现

最佳臂：**vmac_bcast16**，EPV_CYC=888168，对控制臂 2.558x，CPI=1.723。
逐层 cycles：L1=377208，L2=501480，pool+FC=9480；一次性权重打包 cycles=38856。
推荐固定模板：`01_设计源码/sw/bench/epv_conv_kernel.h` 的 `epv_pack_conv_weights()` + `epv_conv_pack16()`；4/8 tile 与尾组分别由 `epv_conv_pack4_tiled()`、`epv_conv_pack8_tiled()`、`epv_conv_pack4_tail()` 提供。

## 负结果与原因

- **vmac_bcast16_pad16**：1636968 cycles（control 的 1.388x）。把第一层 3 个真实通道强制补到 16，平白执行三组全零权重/VMAC。
- **dot4_ws_x4**：2322216 cycles（control 的 0.978x）。权重复用降低 LVB，但 4 像素 x 4 OC 的 16 个标量累加器仍落栈，尾组还增加分支。
- **dot4_nhwc**：2335704 cycles（control 的 0.973x）。四个标量累加器消除了大部分 spill，但每个 4-OC 组重复加载同一 activation patch。
- **dot4_oc_major**：2451864 cycles（control 的 0.926x）。只改循环顺序，未减少每条 DOT 的标量 lw/add/sw，输入重用也未变成权重重用。
- **vmac_joint_space_channel**：10626024 cycles（control 的 0.214x）。激活打包计入计时，且 9 个 kernel tap 补成 12 个，LVB/VMAC 与标量 glue 同时增加。

实现期还复现并修掉两个失败形状：int32 bias/mult 偏移误用 4/8/12 字节，导致第 0 组正确而其余组错；4/8 tile 先全图层组后全图，SVB 的 16B 写覆盖下一点已写低通道。两者均由逐字节比对抓住，未降精度或删样本。

## 给 AutoTile 的规则

1. CIN_REAL<=4 且输入按 16B padding 时取 nq=1，用 LW+MVX 广播首个 4B chunk；不要执行补零 channel。
2. CIN_REAL>4 时取 nq=ceil(CIN_REAL/4)，每个 4B chunk 一次 MVX；权重一次性打包为 [OC/4][K][nq][OC%4][4]。
3. COUT>=16 优先 16-OC template（v4..v7 四个累加器）；资源不足时枚举 8/4 tile，不保留 16 个标量累加器。
4. bias/mult 是 int32：第 g 组字节偏移为 16*g、32*g、48*g，不能写 4/8/12。
5. NHWC 输出必须按像素完成该像素所有 tile 后再走下一点；SVB 写满 16B，组间顺序错误会踩下一点。
6. COUT 尾组调用 epv_conv_pack4_tail，biased/mult padded 到 4 lane，目的缓冲保留 EPV_SVB_TAIL=16B。
7. AutoTile 目标函数最小化真实 cycles；LVB/SVB/DOT/VMAC/scalar glue 与 CPI 只作解释，不替代实测。

## 复跑

```bash
python 02_验证与工具/tools/kernel_opt.py
python 02_验证与工具/tools/analyze_kernel.py
```

真归档：`03_实验与结果/results/opt/kernel/runs/*.json`；汇总：`03_实验与结果/results/opt/kernel/summary.json`；分析：`03_实验与结果/results/opt/kernel/analysis.json`。
