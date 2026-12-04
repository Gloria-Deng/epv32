# DSP-neutral DSE 实施计划

前置：SoC 同步存储稳定，AutoTile 可生成可测 kernel。

## 参数化实验臂

统一参数：`DOT_LANES/REQ_LANES`、`MUL_IMPL`、`VRF_BANKS/VRF_SYNC`，经 SoC→core→EPV 转发；ISA、编码和 vcfg 不变。

| 臂 | 参数 | 目的 |
|---|---|---|
| A16 | 16/4，DSP，1 bank 异步 | 当前控制臂 |
| S4 | 4/1，DSP | 降 DSP，计算批量增加 |
| S1 | 1/1，DSP，`SHARE_MUL=1` | 单乘法器分时复用 |
| L4 | 4/1，LUT，RV32M=LUT | 争取全核 0 DSP |
| B4 | 16/4，DSP，4 bank 同步 VRF | 评估 BRAM/LUT-RAM 与读延迟 trade-off |

所有频率、面积和墙钟必须实测，不填预测值。

## 实现要点

- S1 复用同一 32-bit 有符号乘法实例：8-bit 模式符号扩展、选 lane、快照操作数与部分积；不能把 16-bit 拆分或 8-bit 拼 32-bit 当作真复用。
- LUT 使用显式部分积与符号修正；VREQ4 保留 64-bit 积，以 `#dsp=0` 为验收。
- VRF 现为三异步读和整阵列复位。四 bank 方案必须同步读、去阵列复位、用 valid 掩码维持零读，并匹配端口模板。
- 异步多口、多写源/字节使能、读出门控都会破坏 BRAM 推断；本轮不改 `epv32_ram.v` 或板级存储。

## 仿真

A16、S4、L4 三种配置的指令自检、计数器、卷积和分类仿真见 dse/dse_input.json。
