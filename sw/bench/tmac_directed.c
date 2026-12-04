/* Directed/random VDOT2T coverage: four ternary dot16 groups accumulating into
 * vd.  The C reference deliberately mirrors the packed layout, not the RTL. */
#include "epv32_hw.h"

static volatile int8_t a[16] __attribute__((aligned(16)));
static volatile uint32_t w[16] __attribute__((aligned(16)));
static int32_t seed[4] __attribute__((aligned(16)));
static int32_t out[4] __attribute__((aligned(16)));
EPV_SVB_HAS_TAIL(a, 0) EPV_SVB_HAS_TAIL(w, 0)
EPV_SVB_HAS_TAIL(seed, 0) EPV_SVB_HAS_TAIL(out, 0)

static uint32_t fails, first_code;
static void fail(uint32_t code) { ++fails; if (!first_code) first_code = code; }

static void reference(int32_t r[4])
{
  for (int k = 0; k < 4; ++k) {
    int32_t dot = 0;
    for (int i = 0; i < 16; ++i) {
      int code = (w[k] >> (2*i)) & 3;
      int tw = code == 0 ? -1 : (code == 2 ? 1 : 0);
      dot += (int32_t)a[i] * tw;
    }
    r[k] = (int32_t)((uint32_t)seed[k] + (uint32_t)dot);
  }
}

#define LOADV(v, p) do { uint32_t _p = (uint32_t)(uintptr_t)(p); \
  switch (v) { \
    case 0: epv_lvb(0, 0, _p); break; case 1: epv_lvb(1, 0, _p); break; \
    case 2: epv_lvb(2, 0, _p); break; case 3: epv_lvb(3, 0, _p); break; \
    case 4: epv_lvb(4, 0, _p); break; case 5: epv_lvb(5, 0, _p); break; \
    case 6: epv_lvb(6, 0, _p); break; default: epv_lvb(7, 0, _p); break; \
  } \
} while (0)
#define SAVEV(v, p) do { uint32_t _p = (uint32_t)(uintptr_t)(p); \
  switch (v) { \
    case 0: epv_svb(0, 0, _p); break; case 1: epv_svb(1, 0, _p); break; \
    case 2: epv_svb(2, 0, _p); break; case 3: epv_svb(3, 0, _p); break; \
    case 4: epv_svb(4, 0, _p); break; case 5: epv_svb(5, 0, _p); break; \
    case 6: epv_svb(6, 0, _p); break; default: epv_svb(7, 0, _p); break; \
  } \
} while (0)
#define RUN(v) do { \
  switch (v) { \
    case 0: epv_vdot2t(0, 0, 1); break; \
    case 1: epv_vdot2t(1, 0, 1); break; \
    case 2: epv_vdot2t(2, 0, 1); break; \
    case 3: epv_vdot2t(3, 0, 1); break; \
    case 4: epv_vdot2t(4, 0, 1); break; \
    case 5: epv_vdot2t(5, 0, 1); break; \
    case 6: epv_vdot2t(6, 0, 1); break; \
    default: epv_vdot2t(7, 0, 1); break; \
  } \
} while (0)

static uint32_t rng = 0x32ac9173u;
static uint32_t next(void)
{
  rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng;
}

static void one(uint32_t code, int vd, int repeat)
{
  int32_t exp[4];
  LOADV(0, a); LOADV(1, w); LOADV(vd, seed);
  epv_cfg(repeat == 2 ? (VCFG_SAT | VCFG_RND | VCFG_RB(-128)) : 0);
  reference(exp);
  for (int n = 0; n < repeat; ++n) {
    RUN(vd);
    if (n + 1 < repeat) {
      for (int k = 0; k < 4; ++k) {
        int32_t dot = (int32_t)((uint32_t)exp[k] - (uint32_t)seed[k]);
        exp[k] = (int32_t)((uint32_t)exp[k] + (uint32_t)dot);
      }
    }
  }
  SAVEV(vd, out);
  for (int k = 0; k < 4; ++k) if (out[k] != exp[k]) {
    if (code >= 1000) {
      epv_puts("TMAC mismatch code="); epv_putu(code);
      epv_puts(" lane="); epv_putu(k);
      epv_puts(" exp="); epv_putx((uint32_t)exp[k]);
      epv_puts(" got="); epv_putx((uint32_t)out[k]); epv_puts("\n");
    }
    fail(code+k); break;
  }
}

#ifdef EPV32_FALLBACK_SELFTEST
int epv32_run_tmac_directed(void)
#else
int main(void)
#endif
{
  const uint32_t pats[5] = {0u, 0x55555555u, 0xaaaaaaaau, 0xffffffffu, 0xe4e4e4e4u};
  for (int p = 0; p < 5; ++p) {
    for (int i = 0; i < 16; ++i) {
      a[i] = p == 0 ? -128 : (p == 1 ? 127 : (int8_t)(i*29-73));
      for (int j = 0; j < 4; ++j) w[i] = pats[p];
    }
    seed[0] = 0x7ffffff0; seed[1] = (int32_t)0x80000010;
    seed[2] = -1; seed[3] = 0x12345678;
    one(100 + 10*p, 5 + (p % 3), 2);   /* wrap, all patterns, destinations 5..7 */
  }
  for (int i = 0; i < 16; ++i) a[i] = -128;
  for (int i = 0; i < 16; ++i) w[i] = 0xffffffffu;  /* zero skip at INT8_MIN */
  seed[0] = 0x7fffffff; seed[1] = (int32_t)0x80000000; seed[2] = -1; seed[3] = 1;
  one(200, 5, 1);
  for (int n = 0; n < 256; ++n) {
    for (int i = 0; i < 16; ++i) a[i] = (int8_t)next();
    for (int i = 0; i < 16; ++i) w[i] = next();
    for (int k = 0; k < 4; ++k) seed[k] = (int32_t)next();
    if (n == 0) { a[0] = -128; a[1] = 127; w[0] = 0xffffffffu; }
    if (n == 1) { a[0] = -128; a[1] = 127; w[0] = 0; }
    one(1000 + n, 2 + (n % 6), 1);
  }
  /* Explicit all-register back-to-back dependency and alias coverage. */
  for (int i = 0; i < 16; ++i) { a[i] = (int8_t)(i*17+1); w[i] = next(); }
  seed[0] = 7; seed[1] = -11; seed[2] = 0x12345678; seed[3] = -99;
  LOADV(0, a); LOADV(1, w);
  for (int v = 0; v < 8; ++v) { LOADV(v, seed); RUN(v); }
  int result = fails ? (int)(first_code ? first_code : 255) : 0;
#ifdef EPV32_FALLBACK_SELFTEST
  return result;
#else
  epv_exit(result);
  return 0;
#endif
}
