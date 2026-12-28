/* micro_bisect.c -- 计数器写语义与 PMP 强制行为的逐项实测探针。 */
#include "epv32_hw.h"

#define CSR_PMPCFG0        0x3A0
#define CSR_PMPADDR0       0x3B0
#define CSR_PMPADDR1       0x3B1
#define CSR_PMPADDR2       0x3B2
#define CSR_PMPADDR3       0x3B3
#define CSR_MCOUNTINHIBIT  0x320

#define PC_L    0x01u
#define PC_R    0x02u
#define PC_W    0x04u
#define PC_X    0x08u
#define A_OFF   0u
#define A_TOR   1u
#define A_NA4   2u
#define A_NAP   3u

#define CFG(entry, a, lock, r, w, x) \
  ((uint32_t)((((a) << 4u) | ((lock) ? PC_L : 0u) | ((r) ? PC_R : 0u) | \
               ((w) ? PC_W : 0u) | ((x) ? PC_X : 0u)) << ((entry) * 8u)))

#define PMP_CATCHALL 0x2FFFFFFFu
#define PMP_CATCHALL_TOP 0x10000000u

static volatile uint32_t pmp_blk[8] __attribute__((aligned(32)));
static volatile uint32_t pmp_free_box;

static volatile uint32_t pmp_caught[4];
static uint32_t pmp_tstack[64];
extern void pmp_trap_vec(void);
__asm__(
  "  .text\n"
  "  .p2align 2\n"
  "  .globl pmp_trap_vec\n"
  "  .type  pmp_trap_vec, @function\n"
  "pmp_trap_vec:\n"
  "  csrrw sp, mscratch, sp\n"
  "  sw ra,  0(sp)\n"
  "  sw a0,  4(sp)\n"
  "  sw a1,  8(sp)\n"
  "  sw t0, 12(sp)\n"
  "  sw t1, 16(sp)\n"
  "  sw t2, 20(sp)\n"
  "  csrr t0, mcause\n"
  "  csrr t1, mepc\n"
  "  csrr t2, mtval\n"
  "  la   a0, pmp_caught\n"
  "  sw   t0, 0(a0)\n"
  "  sw   t1, 4(a0)\n"
  "  sw   t2, 8(a0)\n"
  "  lw   a1, 12(a0)\n"
  "  addi a1, a1, 1\n"
  "  sw   a1, 12(a0)\n"
  "  li   a1, 5\n"
  "  beq  t0, a1, 1f\n"
  "  li   a1, 7\n"
  "  bne  t0, a1, 2f\n"
  "1:\n"
  "  addi t1, t1, 4\n"
  "  csrw mepc, t1\n"
  "2:\n"
  "  lw ra,  0(sp)\n"
  "  lw a0,  4(sp)\n"
  "  lw a1,  8(sp)\n"
  "  lw t0, 12(sp)\n"
  "  lw t1, 16(sp)\n"
  "  lw t2, 20(sp)\n"
  "  csrrw sp, mscratch, sp\n"
  "  mret\n"
  "  .size pmp_trap_vec, .-pmp_trap_vec\n"
);

static void arm_trap(void)
{
  uint32_t base = (uint32_t)(uintptr_t)pmp_tstack;
  uint32_t top  = (base + sizeof pmp_tstack - 32u) & ~7u;
  uint32_t vec  = (uint32_t)(uintptr_t)pmp_trap_vec & ~3u;
  epv_wr_csr(CSR_MSCRATCH, top);
  epv_wr_csr(CSR_MTVEC, vec);

  __asm__ volatile("csrc mstatus, %0" : : "r"(0x88u) : "memory");
  pmp_caught[0] = pmp_caught[1] = pmp_caught[2] = pmp_caught[3] = 0;
}

static void hx(const char *tag, uint32_t v)
{
  epv_puts(tag); epv_putx(v); epv_putc('\n');
}

static void probe_counters(void)
{
  uint32_t a, b, c;

  epv_puts("[C] counter write semantics\n");

  __asm__ volatile("csrw minstret, x0\n csrr %0, minstret\n"
                   : "=r"(a) : : "memory");
  hx("  C1 csrw minstret,0 -> minstret=", a);
  if (a != 0u) epv_exit(101);

  __asm__ volatile("csrr %0, minstreth\n" : "=r"(b) : : "memory");
  hx("  C2 minstreth=", b);
  if (b != 0u) epv_exit(102);

  __asm__ volatile(
      "  csrw minstreth, x0\n"
      "  li   t0, -1\n"
      "  csrw minstret,  t0\n"
      "  nop\n"
      "  csrr %0, minstret\n"
      "  csrr %1, minstreth\n"
      : "=r"(a), "=r"(b) : : "t0", "memory");
  hx("  C3 lo(want 0)=", a);
  hx("  C3 hi(want 1)=", b);
  if (a != 0u) epv_exit(103);
  if (b != 1u) epv_exit(104);

  __asm__ volatile(
      "  li   t0, -1\n"
      "  csrw minstret,  t0\n"
      "  csrw minstreth, t0\n"
      "  nop\n"
      "  csrr %0, minstret\n"
      "  csrr %1, minstreth\n"
      : "=r"(a), "=r"(b) : : "t0", "memory");
  hx("  C4 lo(want 0)=", a);
  hx("  C4 hi(want 0)=", b);
  if (a != 0u) epv_exit(105);
  if (b != 0u) epv_exit(106);

  __asm__ volatile("csrw minstreth, x0\n csrw minstret, x0\n nop\n"
                   "csrr %0, minstret\n" : "=r"(a) : : "memory");
  __asm__ volatile("li t0, 0x10\n csrw minstreth, t0\n"
                   "csrr %0, minstret\n csrr %1, minstreth\n"
                   : "=r"(b), "=r"(c) : : "t0", "memory");
  hx("  C5 base lo=", a);
  hx("  C5 lo(>=base)=", b);
  hx("  C5 hi(want 0x10)=", c);
  if (c != 0x10u) epv_exit(107);
  if (b < a) epv_exit(108);

  __asm__ volatile("csrw mcycle, x0\n csrr %0, mcycle\n" : "=r"(a) : : "memory");
  __asm__ volatile("csrr %0, mcycle\n" : "=r"(b) : : "memory");
  hx("  C6 mcycle write 0 then read at once=", a);
  hx("  C6 read again=", b);
  if (b <= a) epv_exit(109);

  __asm__ volatile("csrw mcountinhibit, %0" :: "r"(0x4u) : "memory");
  __asm__ volatile("csrr %0, minstret\n nop\n nop\n nop\n csrr %1, minstret\n"
                   : "=r"(a), "=r"(b) : : "memory");
  hx("  C7 IR=1: minstret before=", a);
  hx("  C7 IR=1: after (must equal)=", b);
  if (a != b) epv_exit(110);
  __asm__ volatile("csrw mcountinhibit, %0" :: "r"(0x5u) : "memory");
  __asm__ volatile("csrr %0, mcycle\n nop\n csrr %1, mcycle\n"
                   : "=r"(a), "=r"(b) : : "memory");
  hx("     CY|IR=1: mcycle before=", a);
  hx("     CY|IR=1: after (must equal)=", b);
  if (a != b) epv_exit(111);
  __asm__ volatile("csrw mcountinhibit, x0" :: : "memory");
  __asm__ volatile("csrr %0, mcountinhibit\n" : "=r"(a) : : "memory");
  hx("     readback after clear=", a);
  if (a != 0u) epv_exit(112);
}

static void probe_pmp_warl(void)
{
  uint32_t v;

  epv_puts("[P] PMP registers WARL\n");

  epv_wr_csr(CSR_PMPCFG0, 0u);
  epv_wr_csr(CSR_PMPADDR0, 0xFFFFFFFFu);
  v = epv_rd_csr(CSR_PMPADDR0);
  hx("  P1 pmpaddr0 write all-ones readback=", v);
  if (v != 0x3FFFFFFFu) epv_exit(201);

  epv_wr_csr(CSR_PMPCFG0, 0xFEFEFEFEu);
  v = epv_rd_csr(CSR_PMPCFG0);
  hx("  P2 pmpcfg0 write 0xFEFEFEFE readback=", v);
  if (v != 0x3E3E3E3Eu) epv_exit(202);
  epv_wr_csr(CSR_PMPCFG0, 0u);

  epv_wr_csr(CSR_PMPADDR3, 0x12345678u);
  v = epv_rd_csr(CSR_PMPADDR3);
  hx("  P3 pmpaddr3 readback=", v);
  if (v != 0x12345678u) epv_exit(203);
  epv_wr_csr(CSR_PMPADDR3, 0u);

  epv_puts("  P4 no locked entry: RAM/periph read+write normal (this function is the proof)\n");
}

static void probe_pmp_enforce(void)
{
  uint32_t blk     = (uint32_t)(uintptr_t)&pmp_blk[0];
  uint32_t out_addr = (uint32_t)(uintptr_t)&pmp_blk[4];
  uint32_t free_addr = (uint32_t)(uintptr_t)&pmp_free_box;
  uint32_t v;

  epv_puts("[E] PMP enforcement\n");
  hx("  blk(16B aligned)=", blk);
  hx("  blk+16 (outside region)=", out_addr);
  hx("  free_box=", free_addr);

  epv_wr_csr(CSR_PMPADDR0, free_addr >> 2);
  epv_wr_csr(CSR_PMPCFG0, CFG(0, A_NA4, 0, 1, 0, 1));
  arm_trap();
  pmp_free_box = 0x5A5Au;
  v = pmp_free_box;
  hx("  E1 cause(want 0)=", pmp_caught[0]);
  hx("  E1 free_box=", v);
  if (pmp_caught[0] != 0u) epv_exit(301);
  if (v != 0x5A5Au)        epv_exit(302);
  epv_wr_csr(CSR_PMPCFG0, 0u);
  epv_wr_csr(CSR_PMPADDR0, 0u);

  epv_wr_csr(CSR_PMPADDR1, PMP_CATCHALL);
  epv_wr_csr(CSR_PMPCFG0, CFG(1, A_NAP, 0, 1, 1, 1));

  {
    uint32_t pa0 = (blk >> 2) | 1u;
    hx("  E2 pmpaddr0=", pa0);
    if ((pa0 & 3u) != 1u) epv_exit(320);
    hx("  E2 blk>>2  low 4 bits=", (blk >> 2) & 0xFu);
  }
  epv_wr_csr(CSR_PMPADDR0, (blk >> 2) | 1u);
  epv_wr_csr(CSR_PMPCFG0, CFG(0, A_NAP, 1, 1, 0, 1) |
                          CFG(1, A_NAP, 0, 1, 1, 1));
  arm_trap();
  pmp_blk[0] = 0xDEAD0000u;
  hx("  E2 blk[0] after store cause(want 7)=", pmp_caught[0]);
  hx("  E2 blk[0] value(wantunchanged)=", pmp_blk[0]);
  if (pmp_caught[0] != 7u)   epv_exit(303);
  if (pmp_blk[0] != 0u)      epv_exit(304);
  if (pmp_caught[3] != 1u)   epv_exit(305);

  {
    int i;
    for (i = 1; i < 4; i++) {
      arm_trap();
      pmp_blk[i] = 0u;
      hx("  E2b inside region cause=", pmp_caught[0]);
      hx("  E2b inside region tval=", pmp_caught[2]);
      if (pmp_caught[0] != 7u) epv_exit(306);
      if (pmp_caught[2] != (uint32_t)(uintptr_t)&pmp_blk[i]) epv_exit(307);
      if (pmp_caught[3] != 1u) epv_exit(308);
    }

    arm_trap();
    pmp_blk[4] = 0xBEEF4u;
    hx("  E2b outside region cause(want 0)=", pmp_caught[0]);
    hx("  E2b outside regionvalue=", pmp_blk[4]);
    if (pmp_caught[0] != 0u)      epv_exit(309);
    if (pmp_blk[4] != 0xBEEF4u)   epv_exit(310);
  }

  arm_trap();
  v = pmp_blk[0];
  hx("  E3 inside region load value=", v);
  hx("  E3 inside region load cause(want 0)=", pmp_caught[0]);
  if (pmp_caught[0] != 0u) epv_exit(311);
  if (v != 0u)             epv_exit(312);

  epv_wr_csr(CSR_PMPADDR0, out_addr >> 2);
  v = epv_rd_csr(CSR_PMPADDR0);
  hx("  E4 after lock pmpaddr0 readback=", v);
  hx("  E4 want (unchanged)=", (blk >> 2) | 1u);
  if (v != ((blk >> 2) | 1u)) epv_exit(313);
  epv_wr_csr(CSR_PMPCFG0, CFG(0, A_NAP, 0, 1, 1, 1) | CFG(1, A_NAP, 0, 1, 1, 1));
  v = epv_rd_csr(CSR_PMPCFG0);
  hx("  E4 after trying to clear L cfg0=", v);
  if ((v & 0x3Fu) != 0x3Bu) epv_exit(314);

  arm_trap();
  pmp_free_box = 0x77u;
  v = pmp_free_box;
  hx("  E5 cause(want 0)=", pmp_caught[0]);
  hx("  E5 readback=", v);
  if (pmp_caught[0] != 0u || v != 0x77u) epv_exit(315);
  (void)A_OFF; (void)A_TOR; (void)PMP_CATCHALL_TOP;
}

int main(void)
{
  probe_counters();
  probe_pmp_warl();
  probe_pmp_enforce();
  epv_puts("MICRO_BISECT_OK\n");
  epv_exit(0);
  return 0;
}
