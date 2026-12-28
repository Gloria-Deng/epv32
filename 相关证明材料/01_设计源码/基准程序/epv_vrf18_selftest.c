/* epv_vrf18_selftest.c -- 18 个向量寄存器档的 EPV 定点自测。 */
#include "epv32_hw.h"

static int8_t va[16];
static int8_t vb[16];
static int8_t vc[16];
static int32_t wa[4];
static int32_t wb[4];
static int32_t wc[4];

EPV_SVB_HAS_TAIL(va, 0) EPV_SVB_HAS_TAIL(vb, 0) EPV_SVB_HAS_TAIL(vc, 0)
EPV_SVB_HAS_TAIL(wa, 0) EPV_SVB_HAS_TAIL(wb, 0) EPV_SVB_HAS_TAIL(wc, 0)

static uint32_t fails;
static uint32_t first_code, first_exp, first_got;

static void fail(uint32_t code, int32_t exp, int32_t got)
{
  fails++;
  if (first_code == 0) { first_code = code; first_exp = exp; first_got = got; }
}

static int32_t ref_dot16(void)
{
  int32_t s = 0;
  for (int i = 0; i < 16; i++) s += (int32_t)va[i] * (int32_t)vb[i];
  return s;
}
static int32_t ref_mac4(int k)
{
  int32_t s = wa[k];
  for (int i = 0; i < 4; i++)
    s += (int32_t)va[k*4 + i] * (int32_t)vb[k*4 + i];
  return s;
}
static int8_t sat8s(int32_t v)
{
  if (v > 127)  return 127;
  if (v < -128) return -128;
  return (int8_t)v;
}
static int32_t ref_sar_round(int32_t x, int s, int rnd)
{
  int64_t t = x;
  if (rnd && s > 0) t += ((int64_t)1 << (s - 1));

  if (t >= 0) return (int32_t)(t >> s);
  { int64_t a = -t, q = (a >> s), r = (a & (((int64_t)1 << s) - 1));
    return (int32_t)-(q + (r ? 1 : 0)); }
}
static int8_t ref_requant(int32_t acc, int32_t m, int s, int rnd, int8_t rb)
{
  int64_t p = (int64_t)acc * (int64_t)m;
  int64_t hi = (p + ((int64_t)1 << 30)) >> 31;
  int64_t sh;
  if (rnd && s > 0) {
    int64_t bias = ((int64_t)1 << (s - 1));
    int64_t t = hi + bias;
    if (t >= 0) sh = t >> s;
    else { int64_t a = -t; sh = -( (a >> s) + ((a & (((int64_t)1<<s)-1)) ? 1 : 0) ); }
  } else {
    if (hi >= 0) sh = hi >> s;
    else { int64_t a = -hi; sh = -((a >> s) + ((a & (((int64_t)1<<s)-1)) ? 1 : 0)); }
  }
  sh += rb;
  if (sh > 127)  return 127;
  if (sh < -128) return -128;
  return (int8_t)sh;
}

#ifdef EPV32_PYNQ
int epv32_run_selftest(void)
#else
int main(void)
#endif
{
  int i;

  for (i = 0; i < 16; i++) {
    va[i] = (int8_t)((i * 37 - 60) & 0xFF);
    vb[i] = (int8_t)((i * 91 + 17) & 0xFF);
  }
  va[0] = -128; vb[0] = -128;
  va[1] = 127;  vb[1] = 127;
  va[2] = -128; vb[2] = 127;
  wa[0] = 100000; wa[1] = -200000; wa[2] = 0x7FFFFFF0; wa[3] = -999999;
  wb[0] = 0x40000000; wb[1] = -0x40000000; wb[2] = 0x7FFFFFFF; wb[3] = -1;

  epv_puts("EPV-SELFTEST begin\n");

  uint32_t base_a = (uint32_t)(uintptr_t)va;
  uint32_t base_b = (uint32_t)(uintptr_t)vb;
  epv_lvb(0, 0, base_a);
  epv_lvb(1, 0, base_b);
  {
    int32_t rd;
    epv_vdot8(rd, 0, 1);
    if (rd != ref_dot16()) fail(1, ref_dot16(), rd);
  }

  {
    uint32_t base_wa = (uint32_t)(uintptr_t)wa;
    epv_lvb(2, 0, base_wa);
    epv_vmac4(2, 0, 1);
    epv_lvb(3, 0, base_wa);
    for (i = 0; i < 4; i++) {
      int32_t exp = ref_mac4(i);
      int32_t g;

      (void)exp; (void)g;
    }

    {
      uint32_t base_wc = (uint32_t)(uintptr_t)wc;
      epv_svb(2, 0, base_wc);
      for (i = 0; i < 4; i++)
        if (wc[i] != ref_mac4(i)) fail(2 + i, ref_mac4(i), wc[i]);
    }
  }

  for (i = 0; i < 16; i++) vc[i] = 0;
  {
    uint32_t base_vc = (uint32_t)(uintptr_t)vc;
    uint32_t cfg;
    cfg = VCFG_SAT | VCFG_RND;
    epv_cfg(cfg);
    epv_vadd8(4, 0, 1);
    epv_svb(4, 0, base_vc);
    for (i = 0; i < 16; i++) {
      int32_t exp = sat8s((int32_t)va[i] + (int32_t)vb[i]);
      if (vc[i] != exp) fail(6, exp, vc[i]);
    }
    for (i = 0; i < 16; i++) vc[i] = 0;
    epv_cfg(VCFG_RND);
    epv_vadd8(4, 0, 1);
    epv_svb(4, 0, base_vc);
    for (i = 0; i < 16; i++) {
      int8_t exp = (int8_t)((int32_t)va[i] + (int32_t)vb[i]);
      if (vc[i] != exp) fail(7, exp, vc[i]);
    }
    for (i = 0; i < 16; i++) vc[i] = 0;
    epv_cfg(VCFG_SAT);
    epv_vsub8(4, 0, 1);
    epv_svb(4, 0, base_vc);
    for (i = 0; i < 16; i++) {
      int32_t exp = sat8s((int32_t)va[i] - (int32_t)vb[i]);
      if (vc[i] != exp) fail(8, exp, vc[i]);
    }
  }

  {
    uint32_t base_vc = (uint32_t)(uintptr_t)vc;
    epv_vmax8(5, 0, 1);
    epv_svb(5, 0, base_vc);
    for (i = 0; i < 16; i++) {
      int8_t exp = va[i] > vb[i] ? va[i] : vb[i];
      if (vc[i] != exp) fail(9, exp, vc[i]);
    }
    for (i = 0; i < 16; i++) vc[i] = 0;
    epv_vmin8(5, 0, 1);
    epv_svb(5, 0, base_vc);
    for (i = 0; i < 16; i++) {
      int8_t exp = va[i] < vb[i] ? va[i] : vb[i];
      if (vc[i] != exp) fail(10, exp, vc[i]);
    }
    for (i = 0; i < 16; i++) vc[i] = 0;
    epv_vrelu8(5, 0);
    epv_svb(5, 0, base_vc);
    for (i = 0; i < 16; i++) {
      int8_t exp = va[i] < 0 ? 0 : va[i];
      if (vc[i] != exp) fail(11, exp, vc[i]);
    }
  }

  {
    uint32_t base_vc = (uint32_t)(uintptr_t)vc;
    for (i = 0; i < 16; i++) vc[i] = 0;
    epv_vpool2(6, 0);
    epv_svb(6, 0, base_vc);
    for (i = 0; i < 8; i++) {
      int8_t a = va[2*i], b = va[2*i+1];
      int8_t exp = a > b ? a : b;
      if (vc[i] != exp) fail(12 + i, exp, vc[i]);
    }
    for (i = 8; i < 16; i++)
      if (vc[i] != 0) fail(20, 0, vc[i]);
  }

  {
    uint32_t base_wc = (uint32_t)(uintptr_t)wc;
    epv_lvb(2, 0, base_wc);
    epv_cfg(VCFG_S(3) | VCFG_RND);
    epv_vsra4(7, 2);
    epv_svb(7, 0, base_wc);
    for (i = 0; i < 4; i++) {
      int32_t exp = ref_sar_round(wc[i], 3, 1);

      (void)exp;
    }
  }

  {
    uint32_t base_wa = (uint32_t)(uintptr_t)wa;
    uint32_t base_wb = (uint32_t)(uintptr_t)wb;
    uint32_t base_vc = (uint32_t)(uintptr_t)vc;
    epv_lvb(0, 0, base_wa);
    epv_lvb(1, 0, base_wb);
    epv_cfg(VCFG_S(2) | VCFG_RND | VCFG_RB(0x7F));
    epv_vreq4(2, 0, 1);
    epv_svb(2, 0, base_vc);
    for (i = 0; i < 4; i++) {
      int8_t exp = ref_requant(wa[i], wb[i], 2, 1, 127);
      if (vc[i] != exp) fail(30 + i, exp, vc[i]);
    }
    epv_cfg(VCFG_S(5) | VCFG_SAT);
    epv_lvb(0, 0, base_wa);
    epv_lvb(1, 0, base_wb);
    epv_vreq4(2, 0, 1);
    epv_svb(2, 0, base_vc);
    for (i = 0; i < 4; i++) {
      int8_t exp = ref_requant(wa[i], wb[i], 5, 0, 0);
      if (vc[i] != exp) fail(40 + i, exp, vc[i]);
    }
  }

  {
    uint32_t base_wa2 = (uint32_t)(uintptr_t)wa;
    uint32_t base_wb2 = (uint32_t)(uintptr_t)wb;
    uint32_t base_vc2 = (uint32_t)(uintptr_t)vc;
    for (i = 0; i < 4; i++) wa[i] = 0;
    for (i = 0; i < 4; i++) wb[i] = 0x40000000;
    epv_lvb(0, 0, base_wa2);
    epv_lvb(1, 0, base_wb2);
    epv_cfg(VCFG_S(1) | VCFG_RND | VCFG_RB(-30));
    epv_vreq4(2, 0, 1);
    epv_svb(2, 0, base_vc2);
    for (i = 0; i < 4; i++)
      if (vc[i] != -30) fail(60 + i, -30, vc[i]);

    epv_cfg(VCFG_S(1) | VCFG_RB(-128));
    epv_lvb(0, 0, base_wa2);
    epv_lvb(1, 0, base_wb2);
    epv_vreq4(2, 0, 1);
    epv_svb(2, 0, base_vc2);
    for (i = 0; i < 4; i++)
      if (vc[i] != -128) fail(64 + i, -128, vc[i]);
  }

  {
    uint32_t back = 0;
    epv_cfg(VCFG_S(7) | VCFG_RND);
    epv_cfgr(back);
    if (back != (VCFG_S(7) | VCFG_RND)) fail(50, VCFG_S(7) | VCFG_RND, back);
    epv_mvx(3, (uint32_t)0x11223344);
    {
      int32_t lane0 = 0;
      epv_xmv(lane0, 3);
      if ((uint32_t)lane0 != 0x11223344u) fail(51, 0x11223344, lane0);
    }

    epv_cfg(0xFFFFFFFFu);
    epv_cfgr(back);
    if (back != 0x0003FFFFu) fail(52, 0x0003FFFF, back);
  }

  {
    uint32_t base_vc = (uint32_t)(uintptr_t)vc;
    for (i = 0; i < 16; i++) vc[i] = 0x5A;
    epv_vzero(4);
    epv_svb(4, 0, base_vc);
    for (i = 0; i < 16; i++)
      if (vc[i] != 0) { fail(53, 0, vc[i]); break; }
  }

  {
    uint32_t base_a2 = (uint32_t)(uintptr_t)va;
    uint32_t base_b2 = (uint32_t)(uintptr_t)vb;
    uint32_t base_c2 = (uint32_t)(uintptr_t)vc;
    int32_t dot16;
    epv_lvb(16, 0, base_a2);
    epv_lvb(17, 0, base_b2);
    epv_vdot8(dot16, 16, 17);
    if (dot16 != ref_dot16()) fail(70, ref_dot16(), dot16);
    epv_cfg(VCFG_SAT);
    epv_vadd8(16, 16, 17);
    epv_svb(16, 0, base_c2);
    for (i = 0; i < 16; i++) {
      int32_t exp = sat8s((int32_t)va[i] + (int32_t)vb[i]);
      if (vc[i] != exp) fail(71, exp, vc[i]);
    }

    for (i = 0; i < 16; i++) vc[i] = 0;
    epv_svb(17, 0, base_c2);
    for (i = 0; i < 16; i++)
      if (vc[i] != vb[i]) fail(72, vb[i], vc[i]);

    {
      int32_t lane17 = 0;
      uint32_t lane17_expected = (uint32_t)(uint8_t)vb[0] |
                                 ((uint32_t)(uint8_t)vb[1] << 8) |
                                 ((uint32_t)(uint8_t)vb[2] << 16) |
                                 ((uint32_t)(uint8_t)vb[3] << 24);
      epv_xmv(lane17, 17);
      if ((uint32_t)lane17 != lane17_expected)
        fail(73, (int32_t)lane17_expected, lane17);
    }
  }

  epv_puts("EPV-SELFTEST fails=");
  epv_putu(fails);
  if (fails) {
    epv_puts(" first: code="); epv_putu(first_code);
    epv_puts(" exp=");        epv_puti(first_exp);
    epv_puts(" got=");        epv_puti(first_got);
  }
  epv_puts("\n");

  int status = fails == 0 ? 0 : (first_code ? (int)first_code : 255);
#ifndef EPV32_PYNQ
  epv_exit(status);
#endif
  return status;
}
