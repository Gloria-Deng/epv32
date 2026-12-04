/* ============================================================================
 *  epv_directed.c -- directed edge coverage for all 17 EPV instructions
 *
 *  This program is consumed by flow/iss_compare_epv.py.  It is deliberately
 *  self-checking, but the acceptance gate is the E/R/S/B/T retirement diff,
 *  not this program's final zero.  In particular, vector-only instructions are
 *  compared through the E projection (vd + 128-bit result + post-vcfg).
 * ==========================================================================*/
#include "epv32_hw.h"

static int8_t  a[16] __attribute__((aligned(16)));
static int8_t  b[16] __attribute__((aligned(16)));
static int8_t  c[16] __attribute__((aligned(16)));
static int8_t  d[16] __attribute__((aligned(16)));
static int32_t wa[4] __attribute__((aligned(16)));
static int32_t wb[4] __attribute__((aligned(16)));
static int32_t wc[4] __attribute__((aligned(16)));
static int32_t wd[4] __attribute__((aligned(16)));
EPV_SVB_HAS_TAIL(a, 0) EPV_SVB_HAS_TAIL(b, 0) EPV_SVB_HAS_TAIL(c, 0)
EPV_SVB_HAS_TAIL(d, 0) EPV_SVB_HAS_TAIL(wa, 0) EPV_SVB_HAS_TAIL(wb, 0)
EPV_SVB_HAS_TAIL(wc, 0) EPV_SVB_HAS_TAIL(wd, 0)

static uint32_t fails, first_code;

static void fail(uint32_t code) { fails++; if (!first_code) first_code = code; }

static int8_t sat8(int32_t x)
{
  if (x > 127) return 127;
  if (x < -128) return -128;
  return (int8_t)x;
}

static int32_t sar64(int64_t x, unsigned s)
{
  if (x >= 0) return (int32_t)(x >> s);
  uint64_t u = (uint64_t)(-(x + 1)) + 1;
  uint64_t q = u >> s;
  uint64_t r = u & ((UINT64_C(1) << s) - 1);
  return (int32_t)(-(int64_t)(q + (r != 0)));
}

static int8_t req_ref(int32_t acc, int32_t m, unsigned s, int rnd, int8_t rb)
{
  int64_t p = (int64_t)acc * (int64_t)m;
  int64_t hi = sar64(p + (INT64_C(1) << 30), 31);
  int64_t bias = (rnd && s) ? (INT64_C(1) << (s - 1)) : 0;
  return sat8((int32_t)(sar64(hi + bias, s) + rb));
}

static void check8(uint32_t code, const int8_t *got, const int8_t *exp)
{
  for (int i = 0; i < 16; ++i) if (got[i] != exp[i]) { fail(code + i); break; }
}

static void checkw(uint32_t code, const int32_t *got, const int32_t *exp)
{
  for (int i = 0; i < 4; ++i) if (got[i] != exp[i]) { fail(code + i); break; }
}

#define LOADV(v, p) epv_lvb(v, 0, (uint32_t)(uintptr_t)(p))
#define SAVEV(v, p) epv_svb(v, 0, (uint32_t)(uintptr_t)(p))

int main(void)
{
  /* ---- LVB/SVB: aligned 16B, adjacent transfers, and immediate readback ---- */
  for (int i = 0; i < 16; ++i) {
    a[i] = (int8_t)(i * 29 + 3);
    b[i] = (int8_t)(i * -47 + 11);
  }
  a[0] = -128; a[1] = 127; b[0] = -1; b[1] = 1;
  LOADV(0, a);
  SAVEV(0, c);                 /* back-to-back LVB -> SVB */
  LOADV(1, c);
  SAVEV(1, d);                 /* back-to-back LVB -> SVB again */
  check8(1, c, a); check8(2, d, a);
  LOADV(2, d);
  SAVEV(2, c);
  check8(3, c, a);

  /* ---- MVX/XMV: broadcast 0/-1/INT_MIN and a mixed word ---- */
  const uint32_t seeds[] = {0u, 0xffffffffu, 0x80000000u, 0x11223344u};
  for (int k = 0; k < 4; ++k) {
    uint32_t x;
    epv_mvx(3, seeds[k]);
    epv_xmv(x, 3);
    if (x != seeds[k]) fail(10 + k);
    SAVEV(3, wc);
    for (int j = 0; j < 4; ++j) if ((uint32_t)wc[j] != seeds[k]) fail(20 + k);
  }

  /* ---- CFG/CFGR: reserved bits masked; S>31 saturates to 31 ---- */
  uint32_t cfg;
  epv_cfg(0xffffffffu); epv_cfgr(cfg);
  if (cfg != 0x0003ffffu) fail(30);
  epv_cfg(VCFG_S(0) | VCFG_RB(-1)); epv_cfgr(cfg);
  if (cfg != (VCFG_S(0) | VCFG_RB(-1))) fail(31);

  /* ---- VADD8/VSUB8: signed extrema, SAT on/off (wrap) ---- */
  const int8_t xa[16] = {-128,-128,127,127,-1,0,1,126,-128,127,-1,1,0,42,-42,7};
  const int8_t xb[16] = {-1,1,-1,1,1,-1,127,1,127,-128,1,-1,-128,85,-85,9};
  for (int i = 0; i < 16; ++i) { a[i] = xa[i]; b[i] = xb[i]; }
  LOADV(0, a); LOADV(1, b);
  for (int sat = 0; sat <= 1; ++sat) {
    int8_t exp[16];
    epv_cfg(sat ? VCFG_SAT : 0);
    epv_vadd8(4, 0, 1); SAVEV(4, c);
    for (int i = 0; i < 16; ++i)
      exp[i] = sat ? sat8((int)xa[i] + xb[i]) : (int8_t)((int)xa[i] + xb[i]);
    check8(sat ? 40 : 44, c, exp);
    epv_vsub8(5, 0, 1); SAVEV(5, d);
    for (int i = 0; i < 16; ++i)
      exp[i] = sat ? sat8((int)xa[i] - xb[i]) : (int8_t)((int)xa[i] - xb[i]);
    check8(sat ? 48 : 52, d, exp);
  }

  /* ---- VMAX8/VMIN8/VRELU8/VPOOL2, including ties and high-half zero ---- */
  int8_t exp[16];
  epv_vmax8(6, 0, 1); SAVEV(6, c);
  epv_vmin8(7, 0, 1); SAVEV(7, d);
  for (int i = 0; i < 16; ++i) {
    exp[i] = xa[i] > xb[i] ? xa[i] : xb[i];
    if (c[i] != exp[i]) { fail(60 + i); break; }
    exp[i] = xa[i] < xb[i] ? xa[i] : xb[i];
    if (d[i] != exp[i]) { fail(70 + i); break; }
  }
  epv_vrelu8(6, 0); SAVEV(6, c);
  for (int i = 0; i < 16; ++i) if (c[i] != (xa[i] < 0 ? 0 : xa[i])) { fail(80+i); break; }
  epv_vpool2(7, 0); SAVEV(7, d);
  for (int i = 0; i < 8; ++i)
    if (d[i] != (xa[2*i] > xa[2*i+1] ? xa[2*i] : xa[2*i+1])) { fail(90+i); break; }
  for (int i = 8; i < 16; ++i) if (d[i] != 0) { fail(95); break; }

  /* ---- VSRA4: shift 0/1/31, RND 0/1, negative values and S>31 clamp ---- */
  const int32_t sx[4] = {(int32_t)0x80000000, -3, 3, (int32_t)0x7fffffff};
  for (int i = 0; i < 4; ++i) wa[i] = sx[i];
  LOADV(2, wa);
  const unsigned shifts[] = {0, 1, 31, 63};
  for (int k = 0; k < 4; ++k) for (int rnd = 0; rnd <= 1; ++rnd) {
    unsigned s = shifts[k] > 31 ? 31 : shifts[k];
    int32_t er[4];
    epv_cfg(VCFG_S(shifts[k]) | (rnd ? VCFG_RND : 0));
    epv_vsra4(3, 2); SAVEV(3, wc);
    for (int j = 0; j < 4; ++j) {
      int64_t t = sx[j] + ((rnd && s) ? (INT64_C(1) << (s-1)) : 0);
      er[j] = sar64(t, s);
    }
    checkw(100 + k*2 + rnd, wc, er);
  }

  /* ---- VREQ4: negative zero-point, S=0/31, rounding and saturation ---- */
  const int32_t acc[4] = {(int32_t)0x80000000, -123456789, 123456789, (int32_t)0x7fffffff};
  const int32_t mul[4] = {-1, (int32_t)0x40000000, -0x40000000, (int32_t)0x7fffffff};
  for (int i = 0; i < 4; ++i) { wa[i] = acc[i]; wb[i] = mul[i]; }
  LOADV(0, wa); LOADV(1, wb);
  const int8_t rbs[] = {-128, -30, -1, 0, 127};
  const unsigned rsh[] = {0, 1, 31, 63, 63};
  for (int k = 0; k < 5; ++k) for (int rnd = 0; rnd <= 1; ++rnd) {
    unsigned s = rsh[k] > 31 ? 31 : rsh[k];
    int8_t er[16] = {0};
    epv_cfg(VCFG_S(rsh[k]) | VCFG_RB(rbs[k]) | (rnd ? VCFG_RND : 0));
    epv_vreq4(2, 0, 1); SAVEV(2, c);
    for (int j = 0; j < 4; ++j) er[j] = req_ref(acc[j], mul[j], s, rnd, rbs[k]);
    check8(140 + k*2 + rnd, c, er);
  }

  /* ---- VMAC4 and VDOT8: accumulating extrema and 16-lane reduction ---- */
  for (int i = 0; i < 16; ++i) { a[i] = (i & 1) ? -128 : 127; b[i] = (i & 1) ? 127 : -128; }
  wa[0] = (int32_t)0x7ffffff0; wa[1] = (int32_t)0x80000010;
  wa[2] = -1; wa[3] = 0x12345678;
  LOADV(0, a); LOADV(1, b); LOADV(4, wa);
  epv_vmac4(4, 0, 1); SAVEV(4, wc);
  for (int j = 0; j < 4; ++j) {
    int32_t e = wa[j];
    for (int m = 0; m < 4; ++m) e = (int32_t)((uint32_t)e + (uint32_t)((int)a[4*j+m] * (int)b[4*j+m]));
    if (wc[j] != e) fail(170 + j);
  }
  uint32_t dot; epv_vdot8(dot, 0, 1);
  int32_t de = 0; for (int i = 0; i < 16; ++i) de += (int)a[i] * (int)b[i];
  if (dot != (uint32_t)de) fail(180);

  /* ---- VZERO plus a back-to-back dependency chain ---- */
  epv_cfg(0);
  epv_vzero(5);
  epv_vadd8(6, 5, 1);
  epv_vsub8(7, 6, 0);
  epv_vmax8(5, 7, 1);
  epv_vmin8(6, 5, 0);
  SAVEV(6, d);
  for (int i = 0; i < 16; ++i) {
    int8_t z = 0;
    int8_t add = (int8_t)(z + b[i]);
    int8_t sub = (int8_t)(add - a[i]);
    int8_t mx = sub > b[i] ? sub : b[i];
    int8_t mn = mx < a[i] ? mx : a[i];
    if (d[i] != mn) { fail(190 + i); break; }
  }

  epv_exit(fails ? (int)(first_code ? first_code : 255) : 0);
  return 0;
}
