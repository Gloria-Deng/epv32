/* Dedicated VMAC4S check kept outside the production image firmware build. */
#include "epv32_hw.h"

static int8_t va[16];
static int32_t wa[4];
static int32_t wc[4];
EPV_SVB_HAS_TAIL(va, 0) EPV_SVB_HAS_TAIL(wa, 0) EPV_SVB_HAS_TAIL(wc, 0)

int main(void)
{
  for (int i = 0; i < 16; ++i) va[i] = (int8_t)((i * 37 - 60) & 0xFF);
  for (int i = 0; i < 4; ++i) wa[i] = 1000 * (i + 1);
  epv_lvb(0, 0, (uint32_t)(uintptr_t)va);
  epv_lvb(2, 0, (uint32_t)(uintptr_t)wa);
  epv_vmac4s(2, 0x04030201u, 0);
  epv_svb(2, 0, (uint32_t)(uintptr_t)wc);
  for (int i = 0; i < 4; ++i) {
    int32_t expected = wa[i];
    for (int j = 0; j < 4; ++j) expected += (int32_t)va[i * 4 + j] * (j + 1);
    if (wc[i] != expected) {
      epv_puts("EPV-VMAC4S-SELFTEST FAIL\n");
      epv_exit(70 + i);
    }
  }
  epv_puts("EPV-VMAC4S-SELFTEST PASS\n");
  epv_exit(0);
}
