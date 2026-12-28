# EPV Profile 计数器实施报告

## 架构接口

CSR `0x7C1..0x7C7` 为只读计数器，`0x7C8` 写 1 清零；EPV 关闭时读回 0。

| CSR | 计数 | 口径 |
|---|---|---|
| 0x7C1 | `mem_words` | LVB/SVB 每个实际消费的 32-bit 字（`word_av`） |
| 0x7C2 | `dot_ops` | 完成 VDOT8 指令数 |
| 0x7C3 | `mac_ops` | 完成 VMAC4 指令数 |
| 0x7C4 | `active_lanes` | DOT/MAC 中乘积非零的 lane 数 |
| 0x7C5 | `total_lanes` | DOT/MAC 执行的物理 lane 数 |
| 0x7C6 | `stall_cycles` | EPV 活跃但未完成的周期 |
| 0x7C7 | `traps` | EPV 非法编码或搬运预检异常次数 |

有效 lane 以“乘积非零”定义，零 padding 与零权重都计入填充；该指标用于成本模型，
不改变任何算术语义。停顿周期是微架构相关量，A16/S4/L4 不要求逐位相同。

## 实测

`03_实验与结果/results/sim/epv_profile.json`：20 个搬运字、DOT/VMAC 各 1 次、有效/总 lane
17/32、停顿 17 拍、异常 1 次，`PROFILE_OK`。同一探针在 48 KiB 同步存储臂读回
20 字、停顿 25 拍，其余架构计数不变。矩阵格覆盖四路负向注入：删成功标记、篡改
lane、清零停顿、清零异常，全部必须报红。

## 顺带修复的真实缺陷

非法 CUSTOM0 编码曾让 `o_busy` 在 `active=0` 时仍为 1，核的 EX stall 又挡住了
精确陷阱入口，仿真 1,000,000 拍只有 135 条退休且 `dbg_trap_cnt=0`。改为
`o_busy=active && !o_done` 后，非法指令当拍陷入。同步 DSE 另抓出 MEM load 地址
被下一条 EX 指令覆盖、背靠背 load 争用数据口，以及同步末字 grant 重复计数三处
缺陷；分别用地址保持+撞口 stall、`word_av` 消费计数修复。完整读数与复跑入口见
`docs/附件A_缺陷与门禁台账.md` 第 33–35 条。

## 边界

计数器为 32-bit 回绕；未测板上真实功耗。profile 目前由独立确定性程序验证，
CIFAR/KWS 的 profile 对照随 DSE 当前代重跑补齐。
