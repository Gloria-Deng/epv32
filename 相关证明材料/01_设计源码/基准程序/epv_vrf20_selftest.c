/* sw/bench/epv_vrf20_selftest.c -- independent VRF20 architectural self-test */
#include "epv32_hw.h"

static int8_t va[16] __attribute__((aligned(16)));
static int8_t vb[16] __attribute__((aligned(16)));
static int8_t vc[16] __attribute__((aligned(16)));
EPV_SVB_HAS_TAIL(va, 0) EPV_SVB_HAS_TAIL(vb, 0) EPV_SVB_HAS_TAIL(vc, 0)

static volatile uint32_t trap_seen;
static volatile uint32_t trap_cause;
static volatile uint32_t trap_mepc;
static volatile uint32_t trap_mtval;
static uint32_t trap_stack[64];
extern void vrf20_trap_vec(void);

__asm__(
  "  .text\n"
  "  .p2align 2\n"
  "  .globl vrf20_trap_vec\n"
  "  .type vrf20_trap_vec, @function\n"
  "vrf20_trap_vec:\n"
  "  csrrw sp, mscratch, sp\n"
  "  sw ra, 0(sp)\n"
  "  sw a0, 4(sp)\n"
  "  sw a1, 8(sp)\n"
  "  sw t0, 12(sp)\n"
  "  sw t1, 16(sp)\n"
  "  csrr t0, mcause\n"
  "  csrr t1, mepc\n"
  "  la a0, trap_seen\n"
  "  lw a1, 0(a0)\n"
  "  addi a1, a1, 1\n"
  "  sw a1, 0(a0)\n"
  "  la a0, trap_cause\n"
  "  sw t0, 0(a0)\n"
  "  la a0, trap_mepc\n"
  "  sw t1, 0(a0)\n"
  "  csrr t0, mtval\n"
  "  la a0, trap_mtval\n"
  "  sw t0, 0(a0)\n"
  "  csrr t0, mcause\n"
  "  li a0, 2\n"
  "  bne t0, a0, 1f\n"
  "  addi t1, t1, 4\n"
  "  csrw mepc, t1\n"
  "1:\n"
  "  lw ra, 0(sp)\n"
  "  lw a0, 4(sp)\n"
  "  lw a1, 8(sp)\n"
  "  lw t0, 12(sp)\n"
  "  lw t1, 16(sp)\n"
  "  csrrw sp, mscratch, sp\n"
  "  mret\n"
  "  .size vrf20_trap_vec, .-vrf20_trap_vec\n"
);

static void arm_trap(void)
{
  uint32_t top = ((uint32_t)(uintptr_t)trap_stack + sizeof(trap_stack) - 32u) & ~7u;
  epv_wr_csr(CSR_MSCRATCH, top);
  epv_wr_csr(CSR_MTVEC, (uint32_t)(uintptr_t)vrf20_trap_vec & ~3u);
  __asm__ volatile ("csrc mstatus, %0" :: "r"(0x88u) : "memory");
}

static uint32_t fails;
static uint32_t first_code;
static void fail(uint32_t code) { fails++; if (!first_code) first_code = code; }

#define BAD_PROBE(name, insn) \
  static void __attribute__((noinline)) name(void) { __asm__ volatile(insn); }
BAD_PROBE(bad_mvx20, ".insn r 0x0B, 2, 0, x20, x0, x0")
BAD_PROBE(bad_mvx31, ".insn r 0x0B, 2, 0, x31, x0, x0")
BAD_PROBE(bad_lvb20, ".insn r 0x0B, 0, 0, x0, x5, x20")
BAD_PROBE(bad_lvb31, ".insn r 0x0B, 0, 0, x0, x5, x31")
BAD_PROBE(bad_svb20, ".insn r 0x0B, 1, 0, x0, x5, x20")
BAD_PROBE(bad_svb31, ".insn r 0x0B, 1, 0, x0, x5, x31")
BAD_PROBE(bad_xmv20, ".insn r 0x0B, 3, 0, x1, x0, x20")
BAD_PROBE(bad_xmv31, ".insn r 0x0B, 3, 0, x1, x0, x31")
BAD_PROBE(bad_add_rd20, ".insn r 0x2B, 0, 3, x20, x18, x19")
BAD_PROBE(bad_add_rd31, ".insn r 0x2B, 0, 3, x31, x18, x19")
BAD_PROBE(bad_add_rs120, ".insn r 0x2B, 0, 3, x18, x20, x19")
BAD_PROBE(bad_add_rs131, ".insn r 0x2B, 0, 3, x18, x31, x19")
BAD_PROBE(bad_add_rs220, ".insn r 0x2B, 0, 3, x18, x19, x20")
BAD_PROBE(bad_add_rs231, ".insn r 0x2B, 0, 3, x18, x19, x31")

static void expect_bad(void (*probe)(void), uint32_t n, uint32_t field,
                       uint32_t opcode, uint32_t code)
{
  uint32_t before = trap_seen;
  probe();
  if (trap_seen != before + 1u) { fail(code); return; }
  if (trap_cause != 2u || !trap_mtval || (trap_mtval & 0x7Fu) != opcode ||
      ((trap_mtval >> field) & 0x1Fu) != n) fail(code + 1u);
}

#ifdef EPV32_PYNQ
int epv32_run_selftest(void)
#else
int main(void)
#endif
{
  int i;
  int32_t dot = 0;
  int32_t got = 0;
  uint32_t ba = (uint32_t)(uintptr_t)va;
  uint32_t bb = (uint32_t)(uintptr_t)vb;
  uint32_t bc = (uint32_t)(uintptr_t)vc;

  for (i = 0; i < 16; i++) {
    va[i] = (int8_t)((i * 37 - 60) & 0xFF);
    vb[i] = (int8_t)((i * 91 + 17) & 0xFF);
    dot += (int32_t)va[i] * (int32_t)vb[i];
  }
  va[0] = -128; vb[0] = -128; va[1] = 127; vb[1] = 127;
  dot = 0;
  for (i = 0; i < 16; i++) dot += (int32_t)va[i] * (int32_t)vb[i];

  epv_puts("VRF20-SELFTEST begin\n");

  epv_mvx(2, 0xCCCCCCCCu);
  epv_mvx(3, 0xDDDDDDDDu);
  epv_lvb(18, 0, ba);
  epv_lvb(19, 0, bb);
  {
    int32_t high_dot;
    epv_vdot8(high_dot, 18, 19);
    if (high_dot != dot) fail(1);
  }
  epv_cfg(VCFG_SAT);
  epv_vadd8(18, 18, 19);
  epv_svb(18, 0, bc);
  for (i = 0; i < 16; i++) {
    int32_t x = va[i], y = vb[i], exp = x + y;
    if (exp > 127) exp = 127;
    if (exp < -128) exp = -128;
    if (vc[i] != exp) { fail(2); break; }
  }
  epv_svb(19, 0, bc);
  for (i = 0; i < 16; i++)
    if (vc[i] != vb[i]) { fail(3); break; }
  epv_xmv(got, 19);
  if ((uint32_t)got != ((uint32_t)(uint8_t)vb[0] |
                        ((uint32_t)(uint8_t)vb[1] << 8) |
                        ((uint32_t)(uint8_t)vb[2] << 16) |
                        ((uint32_t)(uint8_t)vb[3] << 24))) fail(4);
  epv_xmv(got, 2);
  if ((uint32_t)got != 0xCCCCCCCCu) fail(5);
  epv_xmv(got, 3);
  if ((uint32_t)got != 0xDDDDDDDDu) fail(6);

  arm_trap();
  {
    uint32_t base = bc;

    __asm__ volatile ("mv x5, %0" :: "r"(base) : "x5");
    expect_bad(bad_mvx20, 20, 7, 0x0B, 10);
    expect_bad(bad_mvx31, 31, 7, 0x0B, 10);
    expect_bad(bad_lvb20, 20, 20, 0x0B, 12);
    expect_bad(bad_lvb31, 31, 20, 0x0B, 12);
    expect_bad(bad_svb20, 20, 20, 0x0B, 14);
    expect_bad(bad_svb31, 31, 20, 0x0B, 14);
    expect_bad(bad_xmv20, 20, 20, 0x0B, 16);
    expect_bad(bad_xmv31, 31, 20, 0x0B, 16);
    expect_bad(bad_add_rd20, 20, 7, 0x2B, 18);
    expect_bad(bad_add_rd31, 31, 7, 0x2B, 18);
    expect_bad(bad_add_rs120, 20, 15, 0x2B, 20);
    expect_bad(bad_add_rs131, 31, 15, 0x2B, 20);
    expect_bad(bad_add_rs220, 20, 20, 0x2B, 22);
    expect_bad(bad_add_rs231, 31, 20, 0x2B, 22);
  }

  epv_puts("VRF20-SELFTEST fails=");
  epv_putu(fails);
  if (fails) { epv_puts(" first="); epv_putu(first_code); }
  epv_puts("\n");
  int status = fails == 0 ? 0 : (first_code ? (int)first_code : 255);
#ifndef EPV32_PYNQ
  epv_exit(status);
#endif
  return status;
}
