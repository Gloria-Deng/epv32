# EPV 指令级 ISS↔RTL 轨迹比对

`02_验证与工具/flow/iss_compare_epv.py` 把同一份 ELF 分别喂给 Verilator 与黄金 ISS，逐条比较
R（寄存器写）、S（store）、E（EPV 向量写）、T（精确 trap）、B（SVB 总线拍）五投影。
产物落 `03_实验与结果/results/isco_probe/epv.json`，不覆盖 `03_实验与结果/results/isco/` 下的官方套件归档。

当前验收口径：

- `epv_instructions_seen=17`、`epv_never_compared=[]`、`all_agree=true`；
- 可比对程序要求 R/S/E/T/B 全部一致，分母不以“程序退出码 0”代替；
- `epv_mem_traps` 因黄金 ISS 不建模 PMP/地址映射，按独立精确陷入契约判定；
- 归档中的 `rtl_sha256` 必须等于当前工作树，旧代读数不能作为关闭证据。

早期探针曾暴露四类真实问题：模型 EPV 解码过严、UART 状态口周期模型缺失、
陈旧向量镜像、多拍指令分支计费错误。上述问题均已修复，历史失败读数不再作为
当前结论。逐例字段与当前读数只读 `epv.json`，不在本文手工抄写。

复跑：

```bash
python 02_验证与工具/flow/iss_compare_epv.py
python 02_验证与工具/flow/iss_compare_epv.py --selftest
```

随机差分与形式证明分别见 `03_实验与结果/results/rand_trace/summary.json` 和
`03_实验与结果/results/opt/verify/formal_summary.json`；算术 SAT 的证明范围不扩成整核形式验证。
