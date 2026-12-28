/* epv_bisect.c -- EPV 通路二分探针：把 16 字节搬运与乘法/归约拆成互不依赖的三段。 */
#include "epv32_hw.h"

static uint8_t  src[16];
static uint8_t  dst[16];
static int32_t  dv[4];
static uint32_t dvb[4];

EPV_SVB_HAS_TAIL(dst, 0) EPV_SVB_HAS_TAIL(dv, 0) EPV_SVB_HAS_TAIL(dvb, 0)

int main(void)
{
  uint32_t bs = (uint32_t)(uintptr_t)src;
  uint32_t bd = (uint32_t)(uintptr_t)dst;
  int i;
  uint32_t sum, exp;

  for (i = 0; i < 16; i++) src[i] = (uint8_t)(0xA0 + i);
  for (i = 0; i < 16; i++) dst[i] = 0x00;
  epv_lvb(0, 0, bs);
  epv_svb(0, 0, bd);
  epv_puts("A: ");
  for (i = 0; i < 16; i++) { epv_putx(dst[i]); epv_putc(' '); }
  epv_puts("\n");
  for (i = 0; i < 16; i++)
    if (dst[i] != src[i]) { epv_puts("A FAIL lane "); epv_putu(i);
                            epv_puts("\n"); epv_exit(100 + i); }
  epv_puts("A OK\n");

  for (i = 0; i < 16; i++) dst[i] = 0;
  epv_lvb(1, 4, bs);
  epv_svb(1, 0, bd);
  epv_puts("A2 got: ");
  for (i = 0; i < 16; i++) { epv_putx(dst[i]); epv_putc(' '); }
  epv_puts("\n");

  for (i = 0; i < 4; i++) dvb[i] = 0xDEADBEEF;
  epv_mvx(2, 0x11223344u);
  epv_svb(2, 0, (uint32_t)(uintptr_t)dvb);
  epv_puts("B: ");
  for (i = 0; i < 4; i++) { epv_putx(dvb[i]); epv_putc(' '); }
  epv_puts("\n");
  for (i = 0; i < 4; i++)
    if (dvb[i] != 0x11223344u) { epv_puts("B FAIL word "); epv_putu(i);
                                 epv_puts("\n"); epv_exit(200 + i); }
  epv_puts("B OK\n");

  for (i = 0; i < 16; i++) { src[i] = 1; dst[i] = 1; }
  epv_lvb(3, 0, (uint32_t)(uintptr_t)src);
  epv_lvb(4, 0, (uint32_t)(uintptr_t)dst);
  epv_vdot8(sum, 3, 4);
  epv_puts("C1 dot(all1,all1)="); epv_puti((int32_t)sum); epv_puts("\n");
  if ((int32_t)sum != 16) { epv_puts("C1 FAIL\n"); epv_exit(301); }

  for (i = 0; i < 16; i++) { src[i] = 0; dst[i] = 0; }
  src[0] = 2; dst[0] = 3;
  epv_lvb(3, 0, (uint32_t)(uintptr_t)src);
  epv_lvb(4, 0, (uint32_t)(uintptr_t)dst);
  epv_vdot8(sum, 3, 4);
  epv_puts("C2 dot(lane0)="); epv_puti((int32_t)sum); epv_puts("\n");
  if ((int32_t)sum != 6) { epv_puts("C2 FAIL\n"); epv_exit(302); }

  for (i = 0; i < 16; i++) { src[i] = 0; dst[i] = 0; }
  src[7] = 5; dst[7] = -6;
  epv_lvb(3, 0, (uint32_t)(uintptr_t)src);
  epv_lvb(4, 0, (uint32_t)(uintptr_t)dst);
  epv_vdot8(sum, 3, 4);
  epv_puts("C3 dot(lane7)="); epv_puti((int32_t)sum); epv_puts(" exp=-30\n");
  if ((int32_t)sum != (uint32_t)(-30)) { epv_puts("C3 FAIL\n"); epv_exit(303); }

  for (i = 0; i < 4; i++) dv[i] = 0;
  for (i = 0; i < 16; i++) { src[i] = 0; dst[i] = 0; }
  src[0] = 4; dst[0] = 5;
  epv_lvb(3, 0, (uint32_t)(uintptr_t)src);
  epv_lvb(4, 0, (uint32_t)(uintptr_t)dst);
  epv_mvx(5, 0);
  epv_vmac4(5, 3, 4);
  epv_svb(5, 0, (uint32_t)(uintptr_t)dv);
  epv_puts("C4 mac4: ");
  for (i = 0; i < 4; i++) { epv_puti(dv[i]); epv_putc(' '); }
  epv_puts(" exp=20 0 0 0\n");
  exp = 20;
  if ((uint32_t)dv[0] != exp || dv[1] || dv[2] || dv[3]) {
    epv_puts("C4 FAIL\n"); epv_exit(304);
  }
  epv_puts("C OK\n");
  epv_exit(0);
  return 0;
}
