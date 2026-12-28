/* epv_mem_traps.S -- precise LVB/SVB alignment, map and PMP exceptions */
  .section .text
  .global main
  .align 2
main:
  la t0, trap_handler
  csrw mtvec, t0
  li s0, 0

  la t0, buf1
  li t1, 0x11223344
  sw t1, 0(t0)
  li t1, 0x55667788
  sw t1, 4(t0)
  li t1, 0x99aabbcc
  sw t1, 8(t0)
  li t1, 0xddeeff00
  sw t1, 12(t0)
  la t0, buf2
  li t1, 0x0badf00d
  sw t1, 0(t0)
  sw t1, 4(t0)
  sw t1, 8(t0)
  sw t1, 12(t0)

  la t0, buf1
  la t5, buf3
  .insn r 0x0B, 0, 0, x0, t0, x1
  .insn r 0x0B, 1, 0, x0, t5, x1
  la t1, buf3
  lw t2, 0(t1)
  li t3, 0x11223344
  bne t2, t3, fail

  la t0, buf1
  addi t0, t0, 1
trap_lvb_mis:
  .insn r 0x0B, 0, 0, x0, t0, x1
  .insn r 0x0B, 3, 0, t2, x0, x1
  li t3, 0x11223344
  bne t2, t3, fail
  la t0, buf1
  addi t0, t0, 2
trap_svb_mis:
  .insn r 0x0B, 1, 0, x0, t0, x1
  la t1, buf1
  lw t2, 0(t1)
  li t3, 0x11223344
  bne t2, t3, fail

  li t0, 0x70000000
trap_lvb_off:
  .insn r 0x0B, 0, 0, x0, t0, x1
  li t0, 0x70000004
trap_svb_off:
  .insn r 0x0B, 1, 0, x0, t0, x1

  li t0, 0x8003fff4
trap_lvb_bound:
  .insn r 0x0B, 0, 0, x0, t0, x1
  li t0, 0x8003fff4
trap_svb_bound:
  .insn r 0x0B, 1, 0, x0, t0, x1

  la t0, buf1
  addi t0, t0, 4
  srli t0, t0, 2
  csrw pmpaddr0, t0
  la t0, buf2
  addi t0, t0, 8
  srli t0, t0, 2
  csrw pmpaddr1, t0
  li t0, 0x20007fff
  csrw pmpaddr2, t0
  li t0, 0x3fffffff
  csrw pmpaddr3, t0
  li t0, 0x37372325
  csrw pmpcfg0, t0

  la t0, buf1
trap_lvb_pmp_r:
  .insn r 0x0B, 0, 0, x0, t0, x1
  .insn r 0x0B, 3, 0, t2, x0, x1
  li t3, 0x11223344
  bne t2, t3, fail

  la t0, buf1
  .insn r 0x0B, 1, 0, x0, t0, x1

  la t0, buf2
trap_lvb_pmp_ok:
  .insn r 0x0B, 0, 0, x0, t0, x2
  .insn r 0x0B, 3, 0, t2, x0, x2
  li t3, 0x0badf00d
  bne t2, t3, fail
trap_svb_pmp_w:
  .insn r 0x0B, 1, 0, x0, t0, x2
  la t0, buf2
  lw t2, 0(t0)
  li t3, 0x0badf00d
  bne t2, t3, fail

  la t0, buf1
  addi t0, t0, 16
  .insn r 0x0B, 0, 0, x0, t0, x3
  .insn r 0x0B, 1, 0, x0, t0, x3

  li t0, 8
  bne s0, t0, fail
  la t0, trap_causes
  la t1, got_causes
  li t2, 8
1:
  lw t3, 0(t0)
  lw t4, 0(t1)
  bne t3, t4, fail
  addi t0, t0, 4
  addi t1, t1, 4
  addi t2, t2, -1
  bnez t2, 1b
  la t0, trap_tvals
  la t1, got_tvals
  li t2, 8
2:
  lw t3, 0(t0)
  lw t4, 0(t1)
  bne t3, t4, fail
  addi t0, t0, 4
  addi t1, t1, 4
  addi t2, t2, -1
  bnez t2, 2b
  la t0, trap_pcs
  la t1, got_pcs
  li t2, 8
3:
  lw t3, 0(t0)
  lw t4, 0(t1)
  bne t3, t4, fail
  addi t0, t0, 4
  addi t1, t1, 4
  addi t2, t2, -1
  bnez t2, 3b
  li a0, 0
  ret
fail:
  li a0, 255
  ret

  .align 2
trap_handler:
  csrr t0, mcause
  csrr t1, mtval
  csrr t2, mepc
  slli t3, s0, 2
  la t4, got_causes
  add t4, t4, t3
  sw t0, 0(t4)
  la t4, got_tvals
  add t4, t4, t3
  sw t1, 0(t4)
  la t4, got_pcs
  add t4, t4, t3
  sw t2, 0(t4)
  addi s0, s0, 1
  addi t2, t2, 4
  csrw mepc, t2
  mret

  .section .data
  .align 4
buf1: .space 32
buf2: .space 32
buf3: .space 32
  .align 2
got_causes: .space 32
got_tvals:  .space 32
got_pcs:    .space 32
trap_causes:
  .word 5, 7, 5, 7, 5, 7, 5, 7
trap_tvals:
  .word buf1+1, buf1+2, 0x70000000, 0x70000004
  .word 0x8003fff4, 0x8003fff4, buf1, buf2
trap_pcs:
  .word trap_lvb_mis, trap_svb_mis, trap_lvb_off, trap_svb_off
  .word trap_lvb_bound, trap_svb_bound, trap_lvb_pmp_r, trap_svb_pmp_w
