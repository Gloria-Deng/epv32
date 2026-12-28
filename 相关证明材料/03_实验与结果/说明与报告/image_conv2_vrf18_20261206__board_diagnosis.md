# 18 VRF 首次实板失败诊断

第一次手工 Vivado 构建直接复制 `01_设计源码/rtl/epv32_defs.vh`，遗漏了正式 `02_验证与工具/flow/pynq_z2/build.py` 在生成件顶部添加的：

```verilog
`define EPV_ENABLE_VREQ4_RELU
```

因此位流不含融合 ReLU 指令。表现：

- 18 VRF 位流能运行 8×8 shared 固件（28,900 B）；
- 上传 10×10/12×12 固件后超时，旧固件也失败；
- 降到 25 MHz 仍失败，排除主频/时序；
- 用非融合 `conv2=single` 的 32,992 B 10×10 固件可正常返回 `deer`，证明 VRF 扩展和高位寄存器功能正常；
- 失败集中在使用 `VREQ4.RELU` 的宽 conv2 内核。

修复：在实验位流生成件 `src/epv32_defs.vh` 顶部补回该宏，再重跑 Vivado。正式构建流程已有此步骤，本问题仅影响手工实验构建。
