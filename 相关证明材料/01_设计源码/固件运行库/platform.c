/* platform.c -- EPV32 裸机运行时支撑：UART 输出、整数打印与 epv_exit，不依赖 newlib。 */
#include "epv32_hw.h"

void epv_putc(char c)
{

  while ((*EPV_UART_STATUS & EPV_STATUS_TX_IDLE) == 0)
    ;
  *EPV_UART_DATA = (uint32_t)(uint8_t)c;
}

void epv_puts(const char *s)
{
  while (*s) {
    if (*s == '\n') epv_putc('\r');
    epv_putc(*s++);
  }
}

void epv_putu(uint32_t v)
{
  char buf[12];
  int i = 0;
  if (v == 0) { epv_putc('0'); return; }
  while (v) { buf[i++] = (char)('0' + (v % 10u)); v /= 10u; }
  while (i) epv_putc(buf[--i]);
}

void epv_puti(int32_t v)
{
  if (v < 0) { epv_putc('-'); epv_putu((uint32_t)(-(int64_t)v)); }
  else       epv_putu((uint32_t)v);
}

void epv_putx(uint32_t v)
{
  static const char h[] = "0123456789abcdef";
  for (int i = 28; i >= 0; i -= 4) epv_putc(h[(v >> i) & 0xFu]);
}

void epv_putu64(uint64_t v)
{
  char buf[21];
  int i = 0;
  if (v == 0) { epv_putc('0'); return; }
  while (v) { buf[i++] = (char)('0' + (int)(v % 10u)); v /= 10u; }
  while (i) epv_putc(buf[--i]);
}

_Noreturn void epv_exit(int code)
{
  *EPV_SYSC_COMMIT = (uint32_t)code;
  for (;;)
    ;
}

void  *_sbrk(int incr) { (void)incr; return (void *)-1; }
int    _write(int fd, const void *b, int n) { (void)fd; (void)b; return n; }
int    _read(int fd, void *b, int n) { (void)fd; (void)b; (void)n; return 0; }
int    _close(int fd) { (void)fd; return 0; }
int    _lseek(int fd, int o, int w) { (void)fd; (void)o; (void)w; return 0; }
void   _exit(int code) { epv_exit(code); }
