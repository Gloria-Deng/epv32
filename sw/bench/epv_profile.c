/* ============================================================================
 *  epv_profile.c -- EPV profile counters, exercised through architectural CSRs
 *
 *  Counter contract (CSR 0x7C1..0x7C7):
 *    mem_words, dot_ops, mac_ops, nonzero_product_lanes, total_product_lanes,
 *    stall_cycles, epv_traps.  CSR 0x7C8 write 1 clears all counters.
 *
 *  The lane metric is deliberately "nonzero product lanes", not "lanes read":
 *  zero padding and zero weights are exactly the waste this counter must expose.
 *  A16/S4/L4 therefore report the same instruction/lane counts for the same program;
 *  stall_cycles is intentionally microarchitecture-dependent and is not a bitwise metric.
 * ==========================================================================*/
#include "epv32_hw.h"

#define CSR_PROFILE_MEM_WORDS    CSR_EPV_PROFILE_MEM_WORDS
#define CSR_PROFILE_DOT_OPS      CSR_EPV_PROFILE_DOT_OPS
#define CSR_PROFILE_MAC_OPS      CSR_EPV_PROFILE_MAC_OPS
#define CSR_PROFILE_ACTIVE_LANES CSR_EPV_PROFILE_ACTIVE_LANES
#define CSR_PROFILE_TOTAL_LANES  CSR_EPV_PROFILE_TOTAL_LANES
#define CSR_PROFILE_STALL_CYCLES CSR_EPV_PROFILE_STALL_CYCLES
#define CSR_PROFILE_TRAPS        CSR_EPV_PROFILE_TRAPS
#define CSR_PROFILE_RESET        CSR_EPV_PROFILE_RESET

static uint8_t src[16] __attribute__((aligned(4)));
static uint8_t dst[16] __attribute__((aligned(4)));
static int8_t out[32] __attribute__((aligned(4)));
EPV_SVB_HAS_TAIL(out, 16)
volatile uint32_t profile_trap_count;
extern void profile_trap_handler(void);

/* A naked machine trap handler is kept in one top-level asm block so the
 * compiler cannot insert a prologue or allocate vector state around mret. */
__asm__(
  ".section .text\n"
  ".align 2\n"
  ".global profile_trap_handler\n"
"profile_trap_handler:\n"
  "csrr t0, mcause\n"
  "csrr t1, mepc\n"
  "la t2, profile_trap_count\n"
  "lw t3, 0(t2)\n"
  "addi t3, t3, 1\n"
  "sw t3, 0(t2)\n"
  "addi t1, t1, 4\n"
  "csrw mepc, t1\n"
  "mret\n"
);

static uint32_t read_counter(uint32_t csr)
{
  return epv_rd_csr((uint16_t)csr);
}

static void fail(uint32_t code)
{
  epv_puts("PROFILE_FAIL code=");
  epv_putu(code);
  epv_putc('\n');
  epv_exit((int)code);
}

int main(void)
{
  uint32_t bs = (uint32_t)(uintptr_t)src;
  uint32_t bd = (uint32_t)(uintptr_t)dst;
  uint32_t bo = (uint32_t)(uintptr_t)out;
  uint32_t mw, dot, mac, active, total, stalls, traps, sum;
  int i;

  epv_wr_csr((uint16_t)0x305, (uint32_t)(uintptr_t)profile_trap_handler);
  epv_profile_reset();
  if (read_counter(CSR_PROFILE_MEM_WORDS) != 0u) fail(1);

  /* Four LVBs plus one SVB move exactly 20 words. */
  for (i = 0; i < 16; ++i) { src[i] = 1; dst[i] = 1; }
  epv_lvb(1, 0, bs);
  epv_lvb(2, 0, bd);
  epv_vdot8(sum, 1, 2);                 /* 16 nonzero products */
  if (sum != 16u) fail(2);

  for (i = 0; i < 16; ++i) { src[i] = 1; dst[i] = 0; }
  dst[0] = 1;
  epv_lvb(1, 0, bs);
  epv_lvb(2, 0, bd);
  epv_vzero(3);
  epv_vmac4(3, 1, 2);                   /* 1 nonzero product of 16 */
  epv_svb(3, 0, bo);
  if (out[0] != 1 || out[1] != 0 || out[15] != 0) fail(3);

  /* Invalid CUSTOM0 funct3: EPV decode rejects it and the core takes the
   * precise illegal-instruction trap.  The handler skips the 4-byte word. */
  __asm__ volatile (".word 0x0000700B\n");
  if (profile_trap_count != 1u) fail(4);

  mw = read_counter(CSR_PROFILE_MEM_WORDS);
  dot = read_counter(CSR_PROFILE_DOT_OPS);
  mac = read_counter(CSR_PROFILE_MAC_OPS);
  active = read_counter(CSR_PROFILE_ACTIVE_LANES);
  total = read_counter(CSR_PROFILE_TOTAL_LANES);
  stalls = read_counter(CSR_PROFILE_STALL_CYCLES);
  traps = read_counter(CSR_PROFILE_TRAPS);

  epv_puts("PROFILE_MEM_WORDS ");   epv_putu(mw);     epv_putc('\n');
  epv_puts("PROFILE_DOT_OPS ");     epv_putu(dot);    epv_putc('\n');
  epv_puts("PROFILE_MAC_OPS ");     epv_putu(mac);    epv_putc('\n');
  epv_puts("PROFILE_ACTIVE_LANES ");epv_putu(active); epv_putc('\n');
  epv_puts("PROFILE_TOTAL_LANES "); epv_putu(total);  epv_putc('\n');
  epv_puts("PROFILE_STALL_CYCLES ");epv_putu(stalls); epv_putc('\n');
  epv_puts("PROFILE_TRAPS ");       epv_putu(traps);  epv_putc('\n');

  if (mw != 20u) fail(10);
  if (dot != 1u || mac != 1u) fail(11);
  if (active != 17u || total != 32u) fail(12);
  if (stalls == 0u) fail(13);
  if (traps != 1u) fail(14);
  epv_puts("PROFILE_OK\n");
  return 0;
}
