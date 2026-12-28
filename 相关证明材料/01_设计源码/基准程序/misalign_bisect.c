/* misalign_bisect.c -- 非对齐访存与非对齐跳转目标的实测探针。 */
#include "epv32_hw.h"

static uint8_t pat[16];
static uint8_t buf[16];

static volatile uint32_t mis_flag;
extern void mis_fn(void);
__asm__(
  "  .text\n"
  "  .p2align 2\n"
  "  .globl mis_fn\n"
  "  .type  mis_fn, @function\n"
  "mis_fn:\n"
  "  li   t0, 0xA11CE\n"
  "  la   a0, mis_flag\n"
  "  sw   t0, 0(a0)\n"
  "  jalr x0, t1, 0\n"
  "  .size mis_fn, .-mis_fn\n"
);

static volatile uint32_t mis_caught[4];
static uint32_t mis_tstack[64];
extern void mis_trap_vec(void);
__asm__(
  "  .text\n"
  "  .p2align 2\n"
  "  .globl mis_trap_vec\n"
  "  .type  mis_trap_vec, @function\n"
  "mis_trap_vec:\n"
  "  csrrw sp, mscratch, sp\n"
  "  sw ra,  0(sp)\n"
  "  sw a0,  4(sp)\n"
  "  sw t0,  8(sp)\n"
  "  sw t1, 12(sp)\n"
  "  sw t2, 16(sp)\n"
  "  csrr t0, mcause\n"
  "  csrr t1, mepc\n"
  "  csrr t2, mtval\n"
  "  la   a0, mis_caught\n"
  "  sw   t0, 0(a0)\n"
  "  sw   t1, 4(a0)\n"
  "  sw   t2, 8(a0)\n"
  "  lw   ra, 12(a0)\n"
  "  addi ra, ra, 1\n"
  "  sw   ra, 12(a0)\n"
  "  bne  t0, x0, 1f\n"
  "  addi t1, t1, 4\n"
  "  csrw mepc, t1\n"
  "1:\n"
  "  lw ra,  0(sp)\n"
  "  lw a0,  4(sp)\n"
  "  lw t0,  8(sp)\n"
  "  lw t1, 12(sp)\n"
  "  lw t2, 16(sp)\n"
  "  csrrw sp, mscratch, sp\n"
  "  mret\n"
  "  .size mis_trap_vec, .-mis_trap_vec\n"
);

static void mis_arm_trap(void)
{

  uint32_t base = (uint32_t)(uintptr_t)mis_tstack;
  uint32_t top  = (base + sizeof mis_tstack - 32u) & ~3u;
  uint32_t vec  = (uint32_t)(uintptr_t)mis_trap_vec & ~3u;
  uint32_t msk  = 0x88u;
  __asm__ volatile("csrw mscratch, %0" : : "r"(top));

  __asm__ volatile("csrw mtvec, %0" : : "r"(vec));

  __asm__ volatile("csrc mstatus, %0" : : "r"(msk) : "memory");
}

static uint32_t ld32(const void *p, uint32_t off)
{
  uint32_t v;
  __asm__ volatile("lw %0, %1(%2)" : "=r"(v) : "I"(0), "r"((const uint8_t *)p + off));
  return v;
}
static uint32_t ld16u(const void *p, uint32_t off)
{
  uint32_t v;
  __asm__ volatile("lhu %0, %1(%2)" : "=r"(v) : "I"(0), "r"((const uint8_t *)p + off));
  return v;
}
static int32_t ld16s(const void *p, uint32_t off)
{
  int32_t v;
  __asm__ volatile("lh %0, %1(%2)" : "=r"(v) : "I"(0), "r"((const uint8_t *)p + off));
  return v;
}
static int32_t ld8s(const void *p, uint32_t off)
{
  int32_t v;
  __asm__ volatile("lb %0, %1(%2)" : "=r"(v) : "I"(0), "r"((const uint8_t *)p + off));
  return v;
}
static void st32(void *p, uint32_t off, uint32_t v)
{
  __asm__ volatile("sw %2, %1(%0)" : : "r"((uint8_t *)p + off), "I"(0), "r"(v) : "memory");
}
static void st16(void *p, uint32_t off, uint32_t v)
{
  __asm__ volatile("sh %2, %1(%0)" : : "r"((uint8_t *)p + off), "I"(0), "r"(v) : "memory");
}

static uint32_t ref16(uint32_t off)
{
  return (uint32_t)pat[off] | ((uint32_t)pat[off + 1] << 8);
}
static uint32_t ref32(uint32_t off)
{
  return (uint32_t)pat[off] | ((uint32_t)pat[off + 1] << 8)
       | ((uint32_t)pat[off + 2] << 16) | ((uint32_t)pat[off + 3] << 24);
}

int main(void)
{
  uint32_t i, got, want, off;

  for (i = 0; i < 16; i++) pat[i] = (uint8_t)i;
  for (i = 0; i < 16; i++) buf[i] = 0xFF;

  epv_puts("A lb/lh/lw\n");
  for (off = 0; off < 4; off++) {
    got = (uint32_t)ld8s(pat, off);
    want = pat[off];
    epv_puts("  lb "); epv_putu(off); epv_putx(got); epv_putx(want); epv_putc('\n');
    if (got != want) epv_exit(100 + off);
  }
  for (off = 0; off < 3; off++) {
    got = ld16u(pat, off); want = ref16(off);
    epv_puts("  lhu "); epv_putu(off); epv_putx(got); epv_putx(want); epv_putc('\n');
    if (got != want) epv_exit(110 + off);
    got = (uint32_t)ld16s(pat, off);
    if (got != want) epv_exit(120 + off);
  }
  for (off = 0; off < 4; off++) {
    got = ld32(pat, off); want = ref32(off);
    epv_puts("  lw "); epv_putu(off); epv_putx(got); epv_putx(want); epv_putc('\n');
    if (got != want) epv_exit(130 + off);
  }

  epv_puts("B sw/sh byte-lane\n");
  for (i = 0; i < 16; i++) buf[i] = 0x00;
  for (off = 0; off < 4; off++) {
    uint32_t v = 0x44332211u + off * 0x01000000u;
    st32(buf, off, v);
    for (i = 0; i < 4; i++) {
      got = buf[off + i]; want = (v >> (8 * i)) & 0xFF;
      if (got != want) {
        epv_puts("  sw fail off="); epv_putu(off); epv_puts(" byte="); epv_putu(i);
        epv_putc(' '); epv_putx(got); epv_putx(want); epv_putc('\n');
        epv_exit(200 + off);
      }
    }
    epv_puts("  sw "); epv_putu(off); epv_putx(buf[off]) ; epv_putc('\n');
  }
  for (off = 0; off < 3; off++) {
    uint32_t v = 0x7766u + off;
    for (i = 0; i < 16; i++) buf[i] = 0x00;
    st16(buf, off, v);
    for (i = 0; i < 2; i++)
      if (buf[off + i] != ((v >> (8 * i)) & 0xFF)) epv_exit(220 + off);

    for (i = 0; i < 16; i++)
      if (i != off && i != off + 1 && buf[i] != 0x00) epv_exit(230 + i);
    epv_puts("  sh "); epv_putu(off); epv_putx(buf[off]); epv_putc('\n');
  }

  for (i = 0; i < 16; i++) buf[i] = 0x5A;
  st32(buf, 3, 0x11223344u);
  if (buf[6] != 0x11u || buf[7] != 0x5Au) {
    epv_puts("  spill boundary wrong "); epv_putx(buf[6]); epv_putx(buf[7]);
    epv_putc('\n'); epv_exit(240);
  }

  epv_puts("C jalr/branch unaligned target\n");
  mis_caught[0] = mis_caught[1] = mis_caught[2] = 0;
  mis_caught[3] = 0;
  mis_flag = 0;
  __asm__ volatile("jalr t1, %0, 0" : : "r"((void *)((uintptr_t)mis_fn | 1))
                   : "t0", "t1", "a0", "memory");
  epv_puts("  C1 flag="); epv_putx(mis_flag);
  epv_puts(" traps="); epv_putu(mis_caught[3]); epv_putc('\n');

  if (mis_flag != 0xA11CEu) epv_exit(301);
  if (mis_caught[3] != 0u)  epv_exit(302);

  mis_arm_trap();
  mis_flag = 0;
  __asm__ volatile("jalr t1, %0, 0" : : "r"((void *)((uintptr_t)mis_fn + 2))
                   : "t0", "t1", "a0", "memory");
  epv_puts("  C2 cause="); epv_putx(mis_caught[0]);
  epv_puts(" tval=");      epv_putx(mis_caught[2]);
  epv_puts(" flag=");      epv_putx(mis_flag);      epv_putc('\n');
  if (mis_caught[0] != 0u)        epv_exit(303);
  if (mis_caught[2] != ((uintptr_t)mis_fn + 2u)) epv_exit(304);
  if (mis_flag != 0u)             epv_exit(305);

  mis_caught[0] = mis_caught[2] = 0;
  __asm__ volatile("beq x0, x0, mis_fn+2\n" : : : "memory");
  epv_puts("  C3 cause="); epv_putx(mis_caught[0]);
  epv_puts(" tval=");      epv_putx(mis_caught[2]);
  epv_puts(" flag=");      epv_putx(mis_flag);      epv_putc('\n');
  if (mis_caught[0] != 0u)        epv_exit(306);
  if (mis_caught[2] != ((uintptr_t)mis_fn + 2u)) epv_exit(307);
  if (mis_flag != 0u)             epv_exit(308);
  if (mis_caught[3] != 2u)        epv_exit(309);

  epv_puts("MISALIGN_BISECT_OK\n");
  epv_exit(0);
}
