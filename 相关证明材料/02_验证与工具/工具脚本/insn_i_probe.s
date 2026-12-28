/* insn_i_probe.s -- 验证 GNU as 对 .insn i/r 形式的汇编编码。 */
.text
.globl start
start:

    .insn i 0x0b, 0, x0, x10, 0
    .insn i 0x0b, 0, x0, x10, 72
    .insn i 0x0b, 0, x0, x10, -1

    .insn r 0x0b, 0, 5, x0, x10, x11
