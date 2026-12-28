/* nn_bench.c -- INT8 卷积累加内核：标量 C 基线与 EPV 实现逐位比对并计时。 */
#include "epv32_hw.h"

#define CIN      16
#define COUT      4
#define KSIZE     9
#define PIX      64

static int8_t  act[PIX * KSIZE * CIN];
static int8_t  wgt[COUT][KSIZE * CIN];
static int32_t bias[COUT];
static int32_t mult[COUT];
static int     shift;
static int8_t  zero_point;

EPV_SVB_BUF(out_ref, PIX * COUT)
EPV_SVB_BUF(out_epv, PIX * COUT)

static uint32_t mismatches;

static int8_t requant_ref(int32_t acc, int32_t m, int s, int rnd, int8_t rb)
{
  int64_t p   = (int64_t)acc * (int64_t)m;
  int64_t hi  = (p + ((int64_t)1 << 30)) >> 31;
  int64_t t   = hi;
  if (rnd && s > 0) t += ((int64_t)1 << (s - 1));

  int64_t sh;
  if (s <= 0) sh = t;
  else if (t >= 0) sh = t >> s;
  else sh = -((((-t) >> s) + (((-t) & (((int64_t)1 << s) - 1)) ? 1 : 0)));
  sh += rb;
  if (sh > 127)  return 127;
  if (sh < -128) return -128;
  return (int8_t)sh;
}

static void conv_ref(void)
{
  for (int p = 0; p < PIX; p++) {
    const int8_t *a = &act[p * KSIZE * CIN];
    for (int oc = 0; oc < COUT; oc++) {
      int32_t acc = bias[oc];
      const int8_t *w = &wgt[oc][0];
      for (int k = 0; k < KSIZE; k++) {
        for (int ic = 0; ic < CIN; ic++)
          acc += (int32_t)a[k*CIN + ic] * (int32_t)w[k*CIN + ic];
      }
      out_ref[p*COUT + oc] = requant_ref(acc, mult[oc], shift, 1, zero_point);
    }
  }
}

static int32_t acc_stage[4] __attribute__((aligned(4)));
static int32_t mult_stage[4] __attribute__((aligned(4)));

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

static uint32_t lfsr;
static int8_t rnd8(void)
{
  lfsr ^= lfsr << 13; lfsr ^= lfsr >> 17; lfsr ^= lfsr << 5;
  return (int8_t)(lfsr & 0xFF);
}

static void fill(void)
{
  lfsr = 0x12345678u;
  for (unsigned i = 0; i < sizeof act; i++) act[i] = rnd8();
  for (unsigned i = 0; i < sizeof wgt; i++) ((int8_t *)wgt)[i] = rnd8();
  for (int oc = 0; oc < COUT; oc++) {
    bias[oc] = (int32_t)(rnd8() & 0x7F) - 64;

    static const int32_t mv[4] = { 0x40000000, 0x20000000, -0x30000000, -0x20000000 };
    mult[oc] = mv[oc];
  }
  shift = 6;
  zero_point = 3;
}

static int cmp_out(void)
{
  int bad = 0;
  for (int i = 0; i < PIX * COUT; i++)
    if (out_ref[i] != out_epv[i]) { bad++; if (mismatches == 0) {
        epv_puts("MISMATCH idx="); epv_putu((uint32_t)i);
        epv_puts(" ref="); epv_puti(out_ref[i]);
        epv_puts(" epv="); epv_puti(out_epv[i]); epv_puts("\n"); } }
  mismatches += (uint32_t)bad;
  return bad;
}

static uint64_t c0, i0, c1, i1, c2, i2;

int main(void)
{
  fill();

  epv_cfg(VCFG_S(shift) | VCFG_RND | VCFG_RB(zero_point));
  { uint32_t back = 0; epv_cfgr(back);
    if (back != (VCFG_S(shift) | VCFG_RND | VCFG_RB(zero_point))) {
      epv_puts("CFG RO FAIL\n"); epv_exit(200); } }

  conv_ref(); conv_epv();

  c0 = epv_rd_cycle(); i0 = epv_rd_instret();
  conv_ref();
  c1 = epv_rd_cycle(); i1 = epv_rd_instret();
  conv_epv();
  c2 = epv_rd_cycle(); i2 = epv_rd_instret();

  {
    uint64_t ref_cyc = c1 - c0, epv_cyc = c2 - c1;
    uint64_t ref_in  = i1 - i0,  epv_in  = i2 - i1;
    int bad = cmp_out();
    epv_puts("MACS ");  epv_putu((uint32_t)(PIX * COUT * KSIZE * CIN));
    epv_puts("\nREF_CYC ");   epv_putu64(ref_cyc);
    epv_puts("\nREF_INST ");  epv_putu64(ref_in);
    epv_puts("\nEPV_CYC ");   epv_putu64(epv_cyc);
    epv_puts("\nEPV_INST ");  epv_putu64(epv_in);

    epv_puts("\nSPEEDUP_X1000 ");
    epv_putu((uint32_t)(epv_cyc ? (ref_cyc * 1000ull) / epv_cyc : 0));
    epv_puts("\nCYC_PER_MAC_REF_X100 ");
    epv_putu((uint32_t)((ref_cyc * 100ull) / (PIX * COUT * KSIZE * CIN)));
    epv_puts("\nCYC_PER_MAC_EPV_X100 ");
    epv_putu((uint32_t)((epv_cyc * 100ull) / (PIX * COUT * KSIZE * CIN)));
    epv_puts("\nMISMATCH ");  epv_putu((uint32_t)bad);
    epv_puts("\n");
    if (bad) epv_exit(100 + (bad > 150 ? 150 : bad));
    epv_exit(0);
  }
  return 0;
}
