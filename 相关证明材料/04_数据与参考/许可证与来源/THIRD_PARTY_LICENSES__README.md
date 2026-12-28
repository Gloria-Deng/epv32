# 第三方组件许可证随包情况

本目录由 `python 02_验证与工具/tools/third_party_licenses.py` 生成，登记表是 `manifest.json`。这里的每一份文本都从本机安装树或随包保存的上游固定快照逐字节复制，
复制后立刻比对两侧 sha256 与字节数；不一致即判 `CORRUPT`，
本机确实没有全文的组件走 `DECLARED_UNAVAILABLE` 并**必须带一句理由** —— 没有任何一份文本是凭记忆写的。

| 组件 | 用途 | 许可证标识 | 状态 | 随包文件 | 字节 | sha256 前 12 位 |
|---|---|---|---|---|---|---|
| yosys | 综合与等价核对 | ISC | COPIED | `04_数据与参考/refs/THIRD_PARTY_LICENSES/yosys/LICENSE` | 777 | 6998b5724d4c |
| verilator | 周期精确仿真台（tb/sim_main.cpp 的宿主） | 随包这份是 LGPL-3.0 全文（上游另列 Artistic-2.0 为可选许可，但本机安装树里只有 LGPL 那一份 → 未随包） | COPIED | `04_数据与参考/refs/THIRD_PARTY_LICENSES/verilator/LICENSE` | 42098 | 996af0513df2 |
| binutils | 交叉汇编与链接（as/ld，rv32im 目标） | GPL 系四份全文（COPYING=GPL-2.0、COPYING3=GPL-3.0 及两份 LGPL 版本），以随包文本为准 | COPIED | `04_数据与参考/refs/THIRD_PARTY_LICENSES/binutils/COPYING` | 18002 | 231f7edcc735 |
| 〃 | 〃 | 〃 | COPIED | `04_数据与参考/refs/THIRD_PARTY_LICENSES/binutils/COPYING3` | 35147 | 8ceb4b9ee5ad |
| 〃 | 〃 | 〃 | COPIED | `04_数据与参考/refs/THIRD_PARTY_LICENSES/binutils/COPYING.LIB` | 25291 | 56bdea73b614 |
| 〃 | 〃 | 〃 | COPIED | `04_数据与参考/refs/THIRD_PARTY_LICENSES/binutils/COPYING3.LIB` | 7639 | a853c2ffec17 |
| gcc | 交叉 C 编译器与 libgcc | GPL-3.0 + GCC Runtime Library Exception 3.1（两份都随包） | COPIED | `04_数据与参考/refs/THIRD_PARTY_LICENSES/gcc/COPYING3` | 35147 | 8ceb4b9ee5ad |
| 〃 | 〃 | 〃 | COPIED | `04_数据与参考/refs/THIRD_PARTY_LICENSES/gcc/COPYING.RUNTIME` | 3324 | 9d6b43ce4d8d |
| mingw-crt | 本机宿主侧运行时（Verilator 产物的 C 运行时） | ZPL-2.1（文件自陈：其中被显著标注为 Public Domain / BSD / LGPL 的部分按各自许可） | COPIED | `04_数据与参考/refs/THIRD_PARTY_LICENSES/mingw-crt/COPYING` | 2326 | 99a696609811 |
| riscv-tests | 官方合规套件（ISA 三套件用例来源） | BSD-3-Clause（UC Berkeley Regents 文本，三条条件齐全） | COPIED | `04_数据与参考/refs/THIRD_PARTY_LICENSES/riscv-tests/LICENSE` | 1402 | 43b730921329 |
| newlib | 裸机 libc（-nostdlib 下仍取它的头与启动件） | newlib/libgloss 多许可文本（BSD 风格、GPL/LGPL 与厂商特款，以随包全文为准） | COPIED | `04_数据与参考/refs/THIRD_PARTY_LICENSES/newlib/COPYING` | 18002 | 231f7edcc735 |
| 〃 | 〃 | 〃 | COPIED | `04_数据与参考/refs/THIRD_PARTY_LICENSES/newlib/COPYING.LIB` | 26527 | a9bdde5616ec |
| 〃 | 〃 | 〃 | COPIED | `04_数据与参考/refs/THIRD_PARTY_LICENSES/newlib/COPYING.LIBGLOSS` | 24378 | 07e9aae8d62d |
| 〃 | 〃 | 〃 | COPIED | `04_数据与参考/refs/THIRD_PARTY_LICENSES/newlib/COPYING.NEWLIB` | 78397 | c52d587ef880 |
| 〃 | 〃 | 〃 | COPIED | `04_数据与参考/refs/THIRD_PARTY_LICENSES/newlib/COPYING3` | 35147 | 8ceb4b9ee5ad |
| 〃 | 〃 | 〃 | COPIED | `04_数据与参考/refs/THIRD_PARTY_LICENSES/newlib/COPYING3.LIB` | 7639 | a853c2ffec17 |
| speech-commands | KWS 的 Speech Commands v0.02 音频数据 | CC-BY-4.0 | COPIED | `04_数据与参考/refs/THIRD_PARTY_LICENSES/speech-commands/CC-BY-4.0.txt` | 18657 | 9ba9550ad484 |

复跑与核验：

```
python 02_验证与工具/tools/third_party_licenses.py            # 收编并自证
python 02_验证与工具/tools/third_party_licenses.py --check     # 只核, 不复写
python 02_验证与工具/tools/third_party_licenses.py --selftest  # 跑 8 条夹具（含双向注入）, 末行 LICENSE_SELFTEST_OK N/N
```
