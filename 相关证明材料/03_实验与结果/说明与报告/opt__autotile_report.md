# EPV-AutoTile 实施报告

## 交付文件

- `02_验证与工具/tools/autotile/`：IR、项目 JSON/头文件适配、严格校验、tiling/Pareto、v0–v7 静态分配、intrinsics C/权重头生成、参考模型、仿真归档与独立门。
- `03_实验与结果/results/opt/autotile/generated/`：CIFAR-10 与 KWS 的可调用 C、API/权重/参考头及逐字节比对台。
- `03_实验与结果/results/opt/autotile/run.json`、`search.json`、`config.json`、`models/*.json`：同代归档；JSON 均经 `02_验证与工具/flow/atomic_json.py`。

## 复跑命令

```bash
python 02_验证与工具/tools/autotile/run.py --input 03_实验与结果/results/bench/cifar10_int8.json --out 03_实验与结果/results/opt/autotile --sim --build-sim
python 02_验证与工具/tools/autotile/gate.py 03_实验与结果/results/opt/autotile/run.json --pytest
```

## 前后指标（Verilator 实测；搜索成本不是周期）

| CIFAR-10，24 张真实测试图 | 周期 | 生成/手写 EPV |
|---|---:|---:|
| 手写标量 C | 44936900 | 19.791× |
| 手写 EPV | 2270592 | 1.000× |
| AutoTile 选中配置 | 1966728 | 0.866× |

搜索覆盖 2450 个候选；Pareto 目标为静态流量/操作估计，`measured=false`，未冒充实测调优。
KWS 1D 可调用接口：37722 周期（3 条确定性向量，不是训练模型精度）。

## 正确性

- CIFAR：标量 C ↔ 手写 EPV ↔ AutoTile ↔ Python 参考，逐层逐字节比较；不一致数 0。
- KWS：Conv1D/ReLU/MaxPool/FC 每层与输出逐字节比较；不一致数 0。

## 未关闭项

- 未烧写、未上板、未做 FPGA 实测；Verilator 存储为单周期理想模型。
- tiling 选择基于静态成本模型；未把候选逐个编译成周期真值。
- KWS 交付的是可调用 1D 编译接口与数值夹具，不是训练后的关键词识别精度。
- 不支持 ONNX（DEPENDENCY_MISSING）；项目模型优先由现有导出 JSON 加真实权重头解析，缺件直接定位失败。
