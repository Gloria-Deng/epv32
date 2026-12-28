/* epv_fallback.c -- 任务包 4 号: 同一份固件跨两颗核的陷入回退 */
#include "epv32_hw.h"

static uint32_t emul_vcfg;
static uint32_t emul_vrf[8][4];

static volatile uint32_t trap_total;
static uint32_t trap_by_op[18];
static const char *op_names[18] = {
    "LVB", "SVB", "MVX", "XMV", "CFG", "CFGR",
    "VDOT8", "VMAC4", "VADD8", "VREQ4", "VMAX8", "VRELU8",
    "VSRA4", "VZERO", "VPOOL2", "VSUB8", "VMIN8", "VDOT2T",
};

static volatile uint32_t trap_frame[40];

__asm__(
  ".section .text.epv_trap,\"ax\",@progbits\n"
  ".global epv_trap_entry\n"
  ".type epv_trap_entry,@function\n"
  "epv_trap_entry:\n"
  "  csrrw x31, mscratch, x31\n"
  "  sw x1,  4(x31)\n"
  "  sw x2,  8(x31)\n"
  "  sw x3,  12(x31)\n"
  "  sw x4,  16(x31)\n"
  "  sw x5,  20(x31)\n"
  "  sw x6,  24(x31)\n"
  "  sw x7,  28(x31)\n"
  "  sw x8,  32(x31)\n"
  "  sw x9,  36(x31)\n"
  "  sw x10, 40(x31)\n"
  "  sw x11, 44(x31)\n"
  "  sw x12, 48(x31)\n"
  "  sw x13, 52(x31)\n"
  "  sw x14, 56(x31)\n"
  "  sw x15, 60(x31)\n"
  "  sw x16, 64(x31)\n"
  "  sw x17, 68(x31)\n"
  "  sw x18, 72(x31)\n"
  "  sw x19, 76(x31)\n"
  "  sw x20, 80(x31)\n"
  "  sw x21, 84(x31)\n"
  "  sw x22, 88(x31)\n"
  "  sw x23, 92(x31)\n"
  "  sw x24, 96(x31)\n"
  "  sw x25, 100(x31)\n"
  "  sw x26, 104(x31)\n"
  "  sw x27, 108(x31)\n"
  "  sw x28, 112(x31)\n"
  "  sw x29, 116(x31)\n"
  "  sw x30, 120(x31)\n"
  "  csrrw x5, mscratch, x0\n"
  "  sw x5, 124(x31)\n"
  "  csrrw x5, mscratch, x31\n"
  "  csrr x6, mepc\n"
  "  csrr x7, mtval\n"
  "  csrr x8, mcause\n"
  "  sw x6, 128(x31)\n"
  "  sw x7, 132(x31)\n"
  "  sw x8, 136(x31)\n"
  "  mv a0, x31\n"
  "  jal x1, epv_emulate\n"
  "  csrrs x31, mscratch, x0\n"
  "  lw x5, 128(x31)\n"
  "  csrw mepc, x5\n"
  "  lw x1, 4(x31)\n"
  "  lw x2,  8(x31)\n"
  "  lw x3,  12(x31)\n"
  "  lw x4,  16(x31)\n"
  "  lw x5,  20(x31)\n"
  "  lw x6,  24(x31)\n"
  "  lw x7,  28(x31)\n"
  "  lw x8,  32(x31)\n"
  "  lw x9,  36(x31)\n"
  "  lw x10, 40(x31)\n"
  "  lw x11, 44(x31)\n"
  "  lw x12, 48(x31)\n"
  "  lw x13, 52(x31)\n"
  "  lw x14, 56(x31)\n"
  "  lw x15, 60(x31)\n"
  "  lw x16, 64(x31)\n"
  "  lw x17, 68(x31)\n"
  "  lw x18, 72(x31)\n"
  "  lw x19, 76(x31)\n"
  "  lw x20, 80(x31)\n"
  "  lw x21, 84(x31)\n"
  "  lw x22, 88(x31)\n"
  "  lw x23, 92(x31)\n"
  "  lw x24, 96(x31)\n"
  "  lw x25, 100(x31)\n"
  "  lw x26, 104(x31)\n"
  "  lw x27, 108(x31)\n"
  "  lw x28, 112(x31)\n"
  "  lw x29, 116(x31)\n"
  "  lw x30, 120(x31)\n"
  "  lw x31, 124(x31)\n"
  "  mret\n"
  ".size epv_trap_entry, .-epv_trap_entry\n"
  ".previous\n"
);
extern void epv_trap_entry(void);

static uint32_t shift, rb_global;

static uint32_t u32(uint32_t v) { return v; }
static int32_t s32(uint32_t v) { return (int32_t)v; }
static int8_t lane_i8(uint32_t *v, int i) {
  uint32_t w = v[i >> 2];
  return (int8_t)((w >> (8 * (i & 3))) & 0xFF);
}
static uint32_t lane_w(uint32_t *v, int j) { return v[j & 3]; }
static void put_byte(uint32_t *v, int i, uint8_t b) {
  int w = i >> 2, sh = 8 * (i & 3);
  v[w] = (v[w] & ~(0xFFu << sh)) | ((uint32_t)b << sh);
}
static void put_word(uint32_t *v, int j, uint32_t w) { v[j & 3] = w; }
static int8_t sat8_9(int32_t v, int sat) {
  if (sat && v > 127) return 127;
  if (sat && v < -128) return -128;
  return (int8_t)v;
}
static int8_t sat8_64(int64_t v) {
  if (v > 127) return 127;
  if (v < -128) return -128;
  return (int8_t)v;
}

static int classify(uint32_t inst, uint32_t *rd, uint32_t *rs1, uint32_t *rs2)
{
  uint32_t op = inst & 0x7F, f3, f7;
  *rd = (inst >> 7) & 0x1F;
  *rs1 = (inst >> 15) & 0x1F;
  *rs2 = (inst >> 20) & 0x1F;
  if (op == 0x0B) {
    f3 = (inst >> 12) & 7;
    return (f3 < 6) ? (int)f3 : -1;
  }
  if (op == 0x2B) {
    f3 = (inst >> 12) & 7;
    f7 = (inst >> 25) & 0x7F;
    if (f3 != 0 || f7 < 1 || f7 > 12) return -1;
    return (int)(5 + f7);
  }
  return -1;
}

void epv_emulate(volatile uint32_t *fr)
{
  uint32_t mepc = fr[32];
  uint32_t inst = *(volatile uint32_t *)mepc;
  uint32_t rd, rs1f, rs2f;
  int op = classify(inst, &rd, &rs1f, &rs2f);

  if (op < 0) {
    fr[34] = fr[34];
    return;
  }
  trap_total++;
  trap_by_op[op]++;

  uint32_t s1[4], s2[4], val[4];
  for (int i = 0; i < 4; i++) { s1[i] = emul_vrf[rs1f & 7][i]; s2[i] = emul_vrf[rs2f & 7][i]; }
  for (int i = 0; i < 4; i++) val[i] = emul_vrf[rd & 7][i];

  uint32_t s_raw = emul_vcfg & 0xFF;
  uint32_t s = (s_raw > 31) ? 31 : (emul_vcfg & 0x1F);
  int rnd = (emul_vcfg >> 16) & 1;
  int sat = (emul_vcfg >> 17) & 1;
  uint32_t rb = (emul_vcfg >> 8) & 0xFF;
  int8_t rb_signed = (int8_t)rb;
  int wv = 0, xwr = 0;
  uint32_t xres = 0;

  if (op == 0) {
    uint32_t base = fr[rs1f];
    for (int k = 0; k < 4; k++) {
      uint32_t w;
      __builtin_memcpy(&w, (const void *)(uintptr_t)(base + 4 * k), 4);
      val[k] = w;
    }
    wv = 1;
    rd = rs2f & 7;
  } else if (op == 1) {
    uint32_t base = fr[rs1f];
    for (int k = 0; k < 4; k++)
      __builtin_memcpy((void *)(uintptr_t)(base + 4 * k), &emul_vrf[rs2f & 7][k], 4);
  } else if (op == 2) {
      uint32_t g = fr[rs1f];
    val[0] = val[1] = val[2] = val[3] = g;
    wv = 1;
  } else if (op == 3) {
    xres = emul_vrf[rs2f & 7][0];
    xwr = 1;
  } else if (op == 4) {
    emul_vcfg = fr[rs1f] & 0x0003FFFFu;
  } else if (op == 5) {
    xres = emul_vcfg;
    xwr = 1;
  } else {
    uint32_t f7 = op - 5;
    if (f7 == 1) {
      int32_t acc = 0;
      for (int i = 0; i < 16; i++) acc += (int32_t)lane_i8(s1, i) * (int32_t)lane_i8(s2, i);
      xres = (uint32_t)acc; xwr = 1;
    } else if (f7 == 2) {
      for (int j = 0; j < 4; j++) {
        int32_t acc = (int32_t)lane_w(val, j);
        for (int m = 0; m < 4; m++)
          acc += (int32_t)lane_i8(s1, 4 * j + m) * (int32_t)lane_i8(s2, 4 * j + m);
        put_word(val, j, (uint32_t)acc);
      }
      wv = 1;
    } else if (f7 == 3 || f7 == 10) {
      int add = (f7 == 3);
      for (int i = 0; i < 16; i++) {
        int32_t x = lane_i8(s1, i), y = lane_i8(s2, i);
        put_byte(val, i, (uint8_t)sat8_9(add ? x + y : x - y, sat));
      }
      wv = 1;
    } else if (f7 == 4) {
      uint32_t bias = (rnd && s != 0) ? (1u << (s - 1)) : 0;
      for (int g = 0; g < 4; g++) {
        int32_t av = (int32_t)lane_w(s1, g), mv = (int32_t)lane_w(s2, g);
        int64_t prd = (int64_t)av * (int64_t)mv;
        int64_t hi = (prd + ((int64_t)1 << 30)) >> 31;
        int64_t sh = (hi + (int64_t)bias) >> s;
        put_byte(val, g, (uint8_t)sat8_64(sh + rb_signed));
      }
      wv = 1;
    } else if (f7 == 5 || f7 == 11) {
      int want_max = (f7 == 5);
      for (int i = 0; i < 16; i++) {
        int8_t x = lane_i8(s1, i), y = lane_i8(s2, i);
        int8_t pick = ((x > y) == want_max) ? x : y;
        put_byte(val, i, (uint8_t)pick);
      }
      wv = 1;
    } else if (f7 == 6) {
      for (int i = 0; i < 16; i++) {
        int8_t x = lane_i8(s1, i);
        put_byte(val, i, (uint8_t)(x < 0 ? 0 : x));
      }
      wv = 1;
    } else if (f7 == 7) {
      uint32_t bias = (rnd && s != 0) ? (1u << (s - 1)) : 0;
      for (int g = 0; g < 4; g++)
        put_word(val, g, (uint32_t)(((int64_t)(int32_t)lane_w(s1, g) + (int64_t)bias) >> s));
      wv = 1;
    } else if (f7 == 8) {
      val[0] = val[1] = val[2] = val[3] = 0;
      wv = 1;
    } else if (f7 == 9) {
      for (int g = 0; g < 8; g++) {
        int8_t p = lane_i8(s1, 2 * g), q = lane_i8(s1, 2 * g + 1);
        put_byte(val, g, (uint8_t)((p > q) ? p : q));
      }
      wv = 1;
    } else if (f7 == 12) {
      for (int k = 0; k < 4; k++) {
        int32_t dot = 0;
        for (int i = 0; i < 16; i++) {
          uint32_t code = (s2[k] >> (2 * i)) & 3;
          int32_t w = (code == 0) ? -1 : ((code == 2) ? 1 : 0);
          dot += (int32_t)lane_i8(s1, i) * w;
        }
        put_word(val, k, lane_w(val, k) + (uint32_t)dot);
      }
      wv = 1;
    }
  }

  if (wv) for (int i = 0; i < 4; i++) emul_vrf[rd & 7][i] = val[i];
  if (xwr && (rd & 31)) fr[rd & 31] = xres;
  fr[32] = mepc + 4;
}

#define CIN      16
#define COUT      4
#define KSIZE     9
#define PIX      64

static int8_t  act[PIX * KSIZE * CIN];
static int8_t  wgt[COUT][KSIZE * CIN];
static int32_t bias[COUT];
static int32_t mult[COUT];
static int32_t acc_stage[COUT];
static int32_t mult_stage[COUT];
EPV_SVB_BUF(out_epv, PIX * COUT)
static int8_t  out_ref[PIX * COUT];

static uint32_t vcfg_expect;

static void conv_epv(void)
{
  for (int p = 0; p < PIX; p++) {
    const int8_t *a = &act[p * KSIZE * CIN];
    int32_t acc0 = bias[0], acc1 = bias[1], acc2 = bias[2], acc3 = bias[3];
    for (int k = 0; k < KSIZE; k++) {
      int32_t r;
      epv_lvb(0, (uint32_t)k * CIN, (uint32_t)(uintptr_t)a);
      epv_lvb(1, 0, (uint32_t)(uintptr_t)&wgt[0][0] + (uint32_t)k * CIN);
      epv_vdot8(r, 0, 1); acc0 += r;
      epv_lvb(2, 0, (uint32_t)(uintptr_t)&wgt[1][0] + (uint32_t)k * CIN);
      epv_vdot8(r, 0, 2); acc1 += r;
      epv_lvb(3, 0, (uint32_t)(uintptr_t)&wgt[2][0] + (uint32_t)k * CIN);
      epv_vdot8(r, 0, 3); acc2 += r;
      epv_lvb(4, 0, (uint32_t)(uintptr_t)&wgt[3][0] + (uint32_t)k * CIN);
      epv_vdot8(r, 0, 4); acc3 += r;
    }
    acc_stage[0] = acc0; acc_stage[1] = acc1;
    acc_stage[2] = acc2; acc_stage[3] = acc3;
    mult_stage[0] = mult[0]; mult_stage[1] = mult[1];
    mult_stage[2] = mult[2]; mult_stage[3] = mult[3];
    epv_lvb(5, 0, (uint32_t)(uintptr_t)acc_stage);
    epv_lvb(6, 0, (uint32_t)(uintptr_t)mult_stage);
    epv_vreq4(7, 5, 6);
    {
      uint32_t wd = (uint32_t)(uintptr_t)&out_epv[p * COUT];
      epv_svb(7, 0, wd);
    }
  }
}

static int8_t requant(int32_t acc, int32_t m, uint32_t shift, int8_t rb)
{
  int64_t prd = (int64_t)acc * (int64_t)m;
  int64_t hi = (prd + ((int64_t)1 << 30)) >> 31;
  int64_t rnd = (int64_t)1 << (shift - 1);
  int64_t v = (hi + rnd) >> shift;
  v += rb;
  if (v > 127) return 127;
  if (v < -128) return -128;
  return (int8_t)v;
}

static void conv_ref(void)
{
  for (int p = 0; p < PIX; p++) {
    for (int co = 0; co < COUT; co++) {
      int32_t acc = bias[co];
      for (int k = 0; k < KSIZE; k++)
        for (int c = 0; c < CIN; c++)
          acc += (int32_t)act[p * KSIZE * CIN + k * CIN + c]
               * (int32_t)wgt[co][k * CIN + c];
      out_ref[p * COUT + co] = requant(acc, mult[co], shift, rb_global);
    }
  }
}

int main(void)
{
  int fails = 0;

  __asm__ volatile ("csrw mtvec, %0" :: "r"((uintptr_t)&epv_trap_entry));
  __asm__ volatile ("csrw mscratch, %0" :: "r"((uintptr_t)&trap_frame[0]));

#ifdef EPV32_FALLBACK_SELFTEST
  extern int epv32_run_selftest(void);
  extern int epv32_run_tmac_directed(void);
  fails += epv32_run_selftest() != 0;
  int ternary_bad = epv32_run_tmac_directed();
  epv_puts("TMAC_DIRECTED="); epv_putu((uint32_t)(ternary_bad != 0)); epv_putc('\n');
  fails += ternary_bad != 0;
#endif

  shift = 7; rb_global = -13;
  for (int i = 0; i < PIX * KSIZE * CIN; i++)
    act[i] = (int8_t)((i * 31 + 61) & 0xFF);
  for (int co = 0; co < COUT; co++)
    for (int i = 0; i < KSIZE * CIN; i++)
      wgt[co][i] = (int8_t)((i * 13 + co * 29 - 77) & 0xFF);
  for (int co = 0; co < COUT; co++) { bias[co] = 1000 * (co + 1); mult[co] = 0x40000000u + co; }
  vcfg_expect = VCFG_S(shift) | VCFG_RND | VCFG_RB(rb_global & 0xFF);

  epv_puts("EPV-FALLBACK begin\r\n");
  epv_cfg(vcfg_expect);
  { uint32_t back; epv_cfgr(back);
    if (back != vcfg_expect) { epv_puts("CFG-READBACK BAD\r\n"); fails++; } }

  conv_ref();
#ifdef EPV32_PYNQ
  uint64_t start = epv_rd_cycle();
#endif
  conv_epv();
#ifdef EPV32_PYNQ
  uint64_t elapsed = epv_rd_cycle() - start;
  epv_puts("CONV cycles="); epv_putu64(elapsed); epv_puts("\r\n");
  const char hex[] = "0123456789abcdef";
  epv_puts("OUT_HEX=");
  for (int i = 0; i < PIX * COUT; ++i) {
    uint8_t value = (uint8_t)out_epv[i];
    epv_putc(hex[value >> 4]);
    epv_putc(hex[value & 15]);
  }
  epv_puts("\r\n");
#endif

  for (int i = 0; i < PIX * COUT; i++)
    if (out_epv[i] != out_ref[i]) { if (fails < 4) {
      epv_puts("MISMATCH i="); epv_putu(i); epv_puts(" got="); epv_puti(out_epv[i]);
      epv_puts(" want="); epv_puti(out_ref[i]); epv_puts("\r\n"); } fails++; }
  epv_puts("CONV fails="); epv_putu(fails); epv_puts("\r\n");

  epv_puts("TRAPS total="); epv_putu(trap_total); epv_puts("\r\n");
  for (int i = 0; i < 18; i++) {
    epv_puts("COV "); epv_puts(op_names[i]); epv_puts("="); epv_putu(trap_by_op[i]);
    epv_puts("\r\n");
  }
  epv_exit(fails ? 1 : 0);
  return 0;
}
