/* VDOT2T illegal-domain and precise-trap test.  A legal GPR-like rd value of
 * 31 must trap for VDOT2T (unlike VDOT8); rs1/vs2 must be 0..7; funct3==0. */
#include "epv32_hw.h"

static volatile uint32_t traps, last_cause, last_tval, last_pc;
static int32_t seed[4] __attribute__((aligned(16))) = {1, -1, 0x12345678, -99};
static int32_t out[4] __attribute__((aligned(16)));
EPV_SVB_HAS_TAIL(seed, 0) EPV_SVB_HAS_TAIL(out, 0)
extern void tmac_trap_handler(void);

__asm__(
  ".section .text\n"
  ".global tmac_trap_handler\n"
  ".align 2\n"
  "tmac_trap_handler:\n"
  "  csrr t0, mcause\n"
  "  csrr t1, mtval\n"
  "  csrr t2, mepc\n"
  "  la t4, traps\n"
  "  lw t3, 0(t4)\n"
  "  addi t3, t3, 1\n"
  "  sw t3, 0(t4)\n"
  "  la t3, last_cause\n"
  "  sw t0, 0(t3)\n"
  "  la t3, last_tval\n"
  "  sw t1, 0(t3)\n"
  "  la t3, last_pc\n"
  "  sw t2, 0(t3)\n"
  "  addi t2, t2, 4\n"
  "  csrw mepc, t2\n"
  "  mret\n");

static void fail(uint32_t code) { epv_exit((int)code); }

int main(void)
{
  traps = 0;
  epv_wr_csr(CSR_MSCRATCH, 0);
  epv_wr_csr(CSR_MTVEC, (uint32_t)(uintptr_t)tmac_trap_handler);
  epv_lvb(3, 0, (uint32_t)(uintptr_t)seed);
  uint32_t marker = 0x55aa33cc;

  /* Only the instruction at each label differs; the shared check follows it. */
  __asm__ volatile(
    "la s4, 1f\n"
    "bad_vd:\n"
    ".insn r 0x2B, 0, 0x0C, x8, x0, x0\n"
    "j 2f\n"
    "1: nop\n"
    "2: nop\n");
  if (traps != 1 || last_cause != 2 || last_tval == 0 || last_pc == 0) fail(1);
  __asm__ volatile(
    "la s4, 3f\n"
    "bad_vs1:\n"
    ".insn r 0x2B, 0, 0x0C, x3, x8, x1\n"
    "j 4f\n"
    "3: nop\n"
    "4: nop\n");
  if (traps != 2 || last_cause != 2 || last_tval == 0 || last_pc == 0) fail(2);
  __asm__ volatile(
    "la s4, 5f\n"
    "bad_vs2:\n"
    ".insn r 0x2B, 0, 0x0C, x3, x0, x8\n"
    "j 6f\n"
    "5: nop\n"
    "6: nop\n");
  if (traps != 3 || last_cause != 2 || last_tval == 0 || last_pc == 0) fail(3);
  __asm__ volatile(
    "la s4, 7f\n"
    "bad_f3:\n"
    ".insn r 0x2B, 1, 0x0C, x3, x0, x1\n"
    "j 8f\n"
    "7: nop\n"
    "8: nop\n");
  if (traps != 4 || last_cause != 2 || last_tval == 0 || last_pc == 0) fail(4);
  __asm__ volatile(
    "la s4, 9f\n"
    "bad_gpr_rd31:\n"
    ".insn r 0x2B, 0, 0x0C, x31, x0, x1\n"
    "j 10f\n"
    "9: nop\n"
    "10: nop\n");
  if (traps != 5 || last_cause != 2 || last_tval == 0 || last_pc == 0) fail(5);
  if (marker != 0x55aa33ccu) fail(6);
  epv_svb(3, 0, (uint32_t)(uintptr_t)out);
  if (out[0] != 1 || out[1] != -1 || out[2] != 0x12345678 || out[3] != -99) fail(7);
  epv_exit(0);
  return 0;
}
