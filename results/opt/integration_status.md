# EPV32 集成状态（2026-11-28）

## 已有当前归档

- EPV：`results/isco_probe/epv.json` 为 17/17，R/S/E/T/B 五投影全一致；随机差分 13/13；六类关键算术 SAT 证明已归档。
- Kernel：11/11 臂通过，最佳 `vmac_bcast16` 为 888,168 拍，对控制臂 2.558×，24 样本逐层逐字节一致。
- AutoTile：当前 `results/opt/autotile/run.json` 门为 PASS；CIFAR 生成代码 1,966,728 拍，比手写 EPV 快 1.155×；KWS 三向量逐位一致；pytest 21/21。
- KWS：16 样本功能闭环，3.498×；模型未训练，完整精度、误唤醒与板上延迟保持 null。
- Release SoC：同步 48 KiB BRAM 的板级功能门 15/15，完整 TD 已生成比特流；未烧写、未上板。

## 正在收口

1. EPV profile 七类 CSR 计数器与认证矩阵测试。
2. 当前主树 A16/S4/L4 三臂同工具链仿真、P&R 与 Pareto；单 seed 不冒充多 seed 稳健性。
3. DSE 的额外向量口、权重复用与 scratchpad 实验臂，补齐提示词要求的设计空间覆盖。
4. 最终报告、PPT、Demo、矩阵与提交包同代刷新。

## 保持明确的人工边界

物理烧写、UART 实板、能耗、真人出镜/配音、实时麦克风与远程全量训练均未执行；不得写成已完成。
