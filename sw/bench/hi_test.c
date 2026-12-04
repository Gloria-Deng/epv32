/* 检查跨 32 KiB 地址界线的数组访问以及 16 字节 EPV 存取。 */
#include "epv32_hw.h"

static int pad[6100];                    /* 抬地址: 让 arr 压过 0x80008000 */
static int arr[3200];                    /* 跨 0x80008000 */
static int8_t src[16];
static int8_t dst[16];

int main(void)
{
  unsigned bad = 0;
  for (int i = 0; i < 3200; i++) arr[i] = i * 3 + 7;
  for (int i = 0; i < 3200; i++) {
    int want = i * 3 + 7;
    if (arr[i] != want) { if (bad < 4) { epv_puts("BAD i="); epv_putu(i);
      epv_puts(" got="); epv_puti(arr[i]); epv_puts(" want="); epv_puti(want);
      epv_puts("\r\n"); } bad++; }
  }
  epv_puts("HITEST bad="); epv_putu(bad); epv_puts("\r\n");
  /* 使用 EPV 指令搬运 16 字节并逐项核对。 */
  for (int i = 0; i < 16; i++) src[i] = (int8_t)(i * 17 - 90);
  epv_lvb(0, 0, (uint32_t)(uintptr_t)src);
  epv_svb(0, 0, (uint32_t)(uintptr_t)dst);
  for (int i = 0; i < 16; i++)
    if (dst[i] != src[i]) { epv_puts("EPVBAD i="); epv_putu(i);
      epv_puts(" got="); epv_puti(dst[i]); epv_puts(" want=");
      epv_puti(src[i]); epv_puts("\r\n"); bad++; }
  epv_puts("EPV roundtrip done, bad="); epv_putu(bad); epv_puts("\r\n");
  return bad ? 1 : 0;
}
