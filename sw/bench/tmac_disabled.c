/* Run only with EPV_TMAC_ENABLE=0: an otherwise legal VDOT2T must trap before
 * touching vd.  Together with tmac_illegal.c this separates decode-domain and
 * parameter-disable behavior. */
#include "epv32_hw.h"
static volatile uint32_t traps;
static int32_t a[4] __attribute__((aligned(16))) = {1, 2, 3, 4};
static int32_t w[4] __attribute__((aligned(16))) = {0, 0, 0, 0};
static int32_t out[4] __attribute__((aligned(16))) = {11, 22, 33, 44};
EPV_SVB_HAS_TAIL(a, 0) EPV_SVB_HAS_TAIL(w, 0) EPV_SVB_HAS_TAIL(out, 0)
extern void tmac_disabled_handler(void);
__asm__(
  ".section .text\n.global tmac_disabled_handler\n.align 2\n"
  "tmac_disabled_handler:\n"
  "  csrr t0, mcause\n"
  "  li t1, 2\n"
  "  bne t0, t1, 1f\n"
  "  la t2, traps\n"
  "  lw t3, 0(t2)\n"
  "  addi t3, t3, 1\n"
  "  sw t3, 0(t2)\n"
  "1:\n"
  "  csrr t2, mepc\n"
  "  addi t2, t2, 4\n"
  "  csrw mepc, t2\n"
  "  mret\n");
int main(void)
{
  traps = 0;
  __asm__ volatile("li s0, 0");
  epv_wr_csr(CSR_MTVEC, (uint32_t)(uintptr_t)tmac_disabled_handler);
  epv_lvb(0, 0, (uint32_t)(uintptr_t)a);
  epv_lvb(1, 0, (uint32_t)(uintptr_t)w);
  epv_lvb(3, 0, (uint32_t)(uintptr_t)out);
  epv_vdot2t(3, 0, 1);
  epv_svb(3, 0, (uint32_t)(uintptr_t)out);
  if (traps != 1 || out[0] != 11 || out[1] != 22 || out[2] != 33 || out[3] != 44)
    epv_exit(1);
  epv_exit(0);
  return 0;
}
