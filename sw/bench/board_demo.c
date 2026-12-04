/* PYNQ-Z2 CIFAR-10 INT8 演示，依次比较 EPV、标量 C 与软件模拟输出。 */
#include "epv32_hw.h"
#include "cifar_int8.h"

#ifdef EPV32_PYNQ_AUTOTILE
#include "autotile_cifar10_int8.c"
#include "autotile_cifar10_int8_inputs.h"
#endif

int epv32_run_selftest(void);

#define KPIX   (9 * CIF_CIN)
#define ACT0_N (CIF_H0 * CIF_W0 * CIF_CIN)
#define L1_N   (CIF_H1 * CIF_W1 * CIF_COUT)
#define L2_N   (CIF_H2 * CIF_W2 * CIF_COUT)
#define RGB_N  (CIF_H0 * CIF_W0 * 3)

#ifdef EPV32_PYNQ_CIFAR_QUADRANTS
#include "cifar_quadrants.h"
#define POOL_N       CIF_QUAD_FEATURES
#define FC_WEIGHTS   cif_quad_wf
#define FC_BIAS      cif_quad_bf
#define FC_MULT      cif_quad_mf
#define FC_SHIFT     CIF_QUAD_SF
#define FC_EXPECTED  cif_quad_expect_logits
#else
#define POOL_N       CIF_CIN
#define FC_WEIGHTS   cif_wf
#define FC_BIAS      cif_bf
#define FC_MULT      cif_mf
#define FC_SHIFT     CIF_SF
#define FC_EXPECTED  cif_expect_logits
#endif

#ifdef EPV32_PYNQ_LIVE_IMAGE
enum { IMAGE_COMPARE = 30, IMAGE_CLASSIFY = 31 };
#define HOST_RGB ((const int8_t *)(EPV_RAM_BASE + 48u * 1024u - 512u))
#endif

#ifdef EPV32_PYNQ_CONTINUOUS_IMAGE
#define IMAGE_REQUEST  (*(volatile uint32_t *)0x90020018u)
#define IMAGE_COMPLETE (*(volatile uint32_t *)0x9002001cu)
#define IMAGE_RESULT   ((volatile uint32_t *)0x90020020u)
#endif

static int8_t act0[ACT0_N] __attribute__((aligned(4)));
EPV_SVB_BUF(l1r, L1_N) EPV_SVB_BUF(l1e, L1_N) EPV_SVB_BUF(l1m, L1_N)
EPV_SVB_BUF(l2r, L2_N) EPV_SVB_BUF(l2e, L2_N) EPV_SVB_BUF(l2m, L2_N)
EPV_SVB_BUF(pfr, POOL_N) EPV_SVB_BUF(pfe, POOL_N) EPV_SVB_BUF(pfm, POOL_N)
EPV_SVB_BUF(lgr, CIF_CIN) EPV_SVB_BUF(lge, CIF_CIN) EPV_SVB_BUF(lgm, CIF_CIN)
#ifdef EPV32_PYNQ_AUTOTILE
#ifdef EPV32_PYNQ_PAIRED_CONV
_Alignas(4) EPV_SVB_BUF(l1a, L1_N)
_Alignas(4) EPV_SVB_BUF(l2a, L2_N)
#else
EPV_SVB_BUF(l1a, L1_N) EPV_SVB_BUF(l2a, L2_N)
#endif
EPV_SVB_BUF(pfa, POOL_N) EPV_SVB_BUF(lga, CIF_CIN)
#endif

static int32_t acc_stage[CIF_CIN] __attribute__((aligned(4)));
static int32_t mult_stage[CIF_CIN] __attribute__((aligned(4)));

/* ------------------------------------------------- C 模拟器 (任务包 4 号改) */
static uint32_t emul_vcfg;
static uint32_t emul_vrf[8][4];

static int8_t lane_i8(uint32_t *v, int i) {
  return (int8_t)((v[i >> 2] >> (8 * (i & 3))) & 0xFF);
}
static uint32_t lane_w(uint32_t *v, int j) { return v[j & 3]; }
static void put_byte(uint32_t *v, int i, uint8_t b) {
  int w = i >> 2, sh = 8 * (i & 3);
  v[w] = (v[w] & ~(0xFFu << sh)) | ((uint32_t)b << sh);
}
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

static void emul_lvb(int vd, uint32_t base) {
  for (int k = 0; k < 4; k++)
    __builtin_memcpy(&emul_vrf[vd & 7][k], (const void *)(uintptr_t)(base + 4 * k), 4);
}
static void emul_svb(int vs, uint32_t base) {
  for (int k = 0; k < 4; k++)
    __builtin_memcpy((void *)(uintptr_t)(base + 4 * k), &emul_vrf[vs & 7][k], 4);
}
static void emul_cfg(uint32_t v) { emul_vcfg = v & 0x0003FFFFu; }
static void emul_vdot8(int32_t *rd, int vs1, int vs2) {
  int32_t acc = 0;
  for (int i = 0; i < 16; i++)
    acc += (int32_t)lane_i8(emul_vrf[vs1 & 7], i) * (int32_t)lane_i8(emul_vrf[vs2 & 7], i);
  *rd = acc;
}
static void emul_vreq4(int vd, int vs1, int vs2) {
  uint32_t s_raw = emul_vcfg & 0xFF;
  uint32_t s = (s_raw > 31) ? 31 : (emul_vcfg & 0x1F);
  int rnd = (emul_vcfg >> 16) & 1;
  uint32_t rb = (emul_vcfg >> 8) & 0xFF;
  int8_t rb_signed = (int8_t)rb;
  uint32_t bias = (rnd && s != 0) ? (1u << (s - 1)) : 0;
  for (int g = 0; g < 4; g++) {
    int32_t av = (int32_t)lane_w(emul_vrf[vs1 & 7], g);
    int32_t mv = (int32_t)lane_w(emul_vrf[vs2 & 7], g);
    int64_t prd = (int64_t)av * (int64_t)mv;
    int64_t hi = (prd + ((int64_t)1 << 30)) >> 31;
    int64_t sh = (hi + (int64_t)bias) >> s;
    put_byte(emul_vrf[vd & 7], g, (uint8_t)sat8_64(sh + rb_signed));
  }
}
static void emul_vrelu8(int vd, int vs1) {
  for (int i = 0; i < 16; i++) {
    int8_t x = lane_i8(emul_vrf[vs1 & 7], i);
    put_byte(emul_vrf[vd & 7], i, (uint8_t)(x < 0 ? 0 : x));
  }
}
static void emul_vmax8(int vd, int vs1, int vs2) {
  for (int i = 0; i < 16; i++) {
    int8_t x = lane_i8(emul_vrf[vs1 & 7], i), y = lane_i8(emul_vrf[vs2 & 7], i);
    put_byte(emul_vrf[vd & 7], i, (uint8_t)((x > y) ? x : y));
  }
}

/* ------------------------------------------------------------ 标量参考 */
/* 与 nn_cifar.c 同一 requant: 负数按远离零舍入, s<=0 不移位 */
static int8_t requant(int64_t acc, int32_t m, int s, int8_t rb) {
  int64_t t = ((acc * (int64_t)m) + ((int64_t)1 << 30)) >> 31;
  int64_t sh;
  if (s > 0) t += ((int64_t)1 << (s - 1));
  if (s <= 0) sh = t;
  else if (t >= 0) sh = t >> s;
  else sh = -((((-t) >> s) + (((-t) & (((int64_t)1 << s) - 1)) ? 1 : 0)));
  sh += rb;
  if (sh > 127)  return 127;
  if (sh < -128) return -128;
  return (int8_t)sh;
}
static int8_t relu8(int8_t v) { return (v < 0) ? 0 : v; }

static void conv_ref(const int8_t *in, int iw, int oh, int ow,
                     const int8_t *wg, const int32_t *bias,
                     const int32_t *mult, int shift, int8_t *out)
{
  for (int y = 0; y < oh; y++)
    for (int x = 0; x < ow; x++)
      for (int oc = 0; oc < CIF_COUT; oc++) {
        int32_t acc = bias[oc];
        for (int k = 0; k < 9; k++) {
          const int8_t *a = in + ((y + k / 3) * iw + (x + k % 3)) * CIF_CIN;
          const int8_t *w = wg + (long)oc * KPIX + k * CIF_CIN;
          for (int c = 0; c < CIF_CIN; c++) acc += (int32_t)a[c] * (int32_t)w[c];
        }
        out[(y * ow + x) * CIF_COUT + oc] =
          relu8(requant(acc, mult[oc], shift, (int8_t)CIF_RB));
      }
}

#if defined(EPV32_PYNQ_CIFAR_QUADRANTS) && POOL_N == 8 * CIF_COUT
static void pool_region_means(const int8_t *l2, int8_t *out)
{
  for (int q = 0; q < 4; ++q) {
    const int8_t *top = l2 + ((q / 2) * 2 * CIF_W2 + (q % 2) * 2) * CIF_COUT;
    const int8_t *bottom = top + CIF_W2 * CIF_COUT;
    for (int c = 0; c < CIF_COUT; ++c) {
      int sum = top[c] + top[CIF_COUT + c] + bottom[c] + bottom[CIF_COUT + c];
      out[(q + 4) * CIF_COUT + c] = (int8_t)((sum + 2) >> 2);
    }
  }
}
#endif

static void pool_ref(const int8_t *l2, int8_t *out) {
#ifdef EPV32_PYNQ_CIFAR_QUADRANTS
  for (int q = 0; q < 4; q++) {
    const int8_t *base = l2 + ((q / 2) * 2 * CIF_W2 + (q % 2) * 2) * CIF_COUT;
    for (int c = 0; c < CIF_COUT; c++) {
      int8_t m = base[c];
      for (int y = 0; y < 2; y++)
        for (int x = 0; x < 2; x++) {
          int8_t value = base[(y * CIF_W2 + x) * CIF_COUT + c];
          if (value > m) m = value;
        }
      out[q * CIF_COUT + c] = m;
    }
  }
#if POOL_N == 8 * CIF_COUT
  pool_region_means(l2, out);
#endif
#else
  for (int c = 0; c < CIF_CIN; c++) {
    int8_t m = l2[c];
    for (int p = 1; p < CIF_H2 * CIF_W2; p++)
      if (l2[p * CIF_CIN + c] > m) m = l2[p * CIF_CIN + c];
    out[c] = m;
  }
#endif
}
static void fc_ref(const int8_t *p, int8_t *logits) {
  for (int j = 0; j < CIF_NCLS; j++) {
    int64_t acc = FC_BIAS[j];
    for (int c = 0; c < POOL_N; c++)
      acc += (int32_t)p[c] * (int32_t)FC_WEIGHTS[j * POOL_N + c];
    logits[j] = requant(acc, FC_MULT[j], FC_SHIFT, (int8_t)CIF_RB);
  }
}

/* ------------------------------------------------------------ EPV 硬件路径 */
static void conv_epv(const int8_t *in, int iw, int oh, int ow,
                     const int8_t *wg, const int32_t *bias,
                     const int32_t *mult, int shift, int8_t *out)
{
  epv_cfg(VCFG_S(shift) | VCFG_RND | VCFG_RB(CIF_RB));
  for (int y = 0; y < oh; y++)
    for (int x = 0; x < ow; x++) {
      int32_t acc[CIF_COUT];
      const int8_t *base = in + (y * iw + x) * CIF_CIN;
      for (int oc = 0; oc < CIF_COUT; oc++) acc[oc] = bias[oc];
      for (int k = 0; k < 9; k++) {
        epv_lvb(0, (uint32_t)(((k / 3) * iw + (k % 3)) * CIF_CIN),
                (uint32_t)(uintptr_t)base);
        for (int oc = 0; oc < CIF_COUT; oc++) {
          epv_lvb(1, (uint32_t)(k * CIF_CIN),
                  (uint32_t)(uintptr_t)(wg + (long)oc * KPIX));
          register int32_t rv asm("t0");
          __asm__ volatile(".insn r 0x2B, 0, 1, %0, x0, x1" : "=r"(rv));
          acc[oc] += rv;
        }
      }
      for (int g = 0; g < CIF_COUT / 4; g++) {
        acc_stage[0] = acc[g * 4];     mult_stage[0] = mult[g * 4];
        acc_stage[1] = acc[g * 4 + 1]; mult_stage[1] = mult[g * 4 + 1];
        acc_stage[2] = acc[g * 4 + 2]; mult_stage[2] = mult[g * 4 + 2];
        acc_stage[3] = acc[g * 4 + 3]; mult_stage[3] = mult[g * 4 + 3];
        epv_lvb(5, 0, (uint32_t)(uintptr_t)acc_stage);
        epv_lvb(6, 0, (uint32_t)(uintptr_t)mult_stage);
        epv_vreq4(7, 5, 6);
        epv_vrelu8(7, 7);
        epv_svb(7, 0, (uint32_t)(uintptr_t)(out + ((y * ow + x) * CIF_COUT
                                                   + g * 4)));
      }
    }
}

#define PBLK(p0, p1, p2, p3, FIRST)                                       \
  do {                                                                    \
    epv_lvb(0, (uint32_t)((p0) * CIF_CIN), (uint32_t)(uintptr_t)base);     \
    epv_lvb(1, (uint32_t)((p1) * CIF_CIN), (uint32_t)(uintptr_t)base);     \
    epv_lvb(2, (uint32_t)((p2) * CIF_CIN), (uint32_t)(uintptr_t)base);     \
    epv_lvb(3, (uint32_t)((p3) * CIF_CIN), (uint32_t)(uintptr_t)base);     \
    epv_vmax8(4, 0, 1); epv_vmax8(5, 2, 3); epv_vmax8(6, 4, 5);            \
    if (FIRST) epv_vmax8(7, 6, 6); else epv_vmax8(7, 7, 6);                \
  } while (0)

static void pool_epv(const int8_t *l2, int8_t *out) {
#ifdef EPV32_PYNQ_CIFAR_QUADRANTS
  for (int q = 0; q < 4; q++) {
    const int8_t *base = l2 + ((q / 2) * 2 * CIF_W2 + (q % 2) * 2) * CIF_COUT;
    epv_lvb(0, 0, (uint32_t)(uintptr_t)base);
    epv_lvb(1, CIF_COUT, (uint32_t)(uintptr_t)base);
    epv_lvb(2, CIF_W2 * CIF_COUT, (uint32_t)(uintptr_t)base);
    epv_lvb(3, (CIF_W2 + 1) * CIF_COUT, (uint32_t)(uintptr_t)base);
    epv_vmax8(4, 0, 1); epv_vmax8(5, 2, 3); epv_vmax8(6, 4, 5);
    epv_svb(6, q * CIF_COUT, (uint32_t)(uintptr_t)out);
  }
#if POOL_N == 8 * CIF_COUT
  pool_region_means(l2, out);
#endif
#else
  if (CIF_H2 * CIF_W2 != 16) {
    pool_ref(l2, out);
    return;
  }
  const int8_t *base = l2;
  PBLK(0, 1, 2, 3, 1);
  PBLK(4, 5, 6, 7, 0);
  PBLK(8, 9, 10, 11, 0);
  PBLK(12, 13, 14, 15, 0);
  epv_svb(7, 0, (uint32_t)(uintptr_t)out);
#endif
}

static void fc_epv(const int8_t *p, int8_t *logits) {
  epv_lvb(0, 0, (uint32_t)(uintptr_t)p);
#ifdef EPV32_PYNQ_CIFAR_QUADRANTS
  epv_lvb(2, CIF_COUT, (uint32_t)(uintptr_t)p);
  epv_lvb(3, 2 * CIF_COUT, (uint32_t)(uintptr_t)p);
  epv_lvb(4, 3 * CIF_COUT, (uint32_t)(uintptr_t)p);
#endif
  epv_cfg(VCFG_S(FC_SHIFT) | VCFG_RND | VCFG_RB(CIF_RB));
  for (int j = 0; j < CIF_NCLS; j++) {
    const int8_t *weights = FC_WEIGHTS + j * POOL_N;
#ifdef EPV32_PYNQ_CIFAR_QUADRANTS
    int32_t first, second, third, fourth;
    epv_lvb(1, 0, (uint32_t)(uintptr_t)weights);
    epv_vdot8(first, 0, 1);
    epv_lvb(1, CIF_COUT, (uint32_t)(uintptr_t)weights);
    epv_vdot8(second, 2, 1);
    epv_lvb(1, 2 * CIF_COUT, (uint32_t)(uintptr_t)weights);
    epv_vdot8(third, 3, 1);
    epv_lvb(1, 3 * CIF_COUT, (uint32_t)(uintptr_t)weights);
    epv_vdot8(fourth, 4, 1);
    int32_t sum = first + second + third + fourth + FC_BIAS[j];
#if POOL_N == 8 * CIF_COUT
    for (int offset = 4 * CIF_COUT; offset < POOL_N; offset += CIF_COUT) {
      int32_t dot;
      epv_lvb(5, offset, (uint32_t)(uintptr_t)p);
      epv_lvb(1, offset, (uint32_t)(uintptr_t)weights);
      epv_vdot8(dot, 5, 1);
      sum += dot;
    }
#endif
    acc_stage[j] = sum;
#else
    register int32_t rv asm("t0");
    epv_lvb(1, 0, (uint32_t)(uintptr_t)weights);
    epv_vdot8(rv, 0, 1);
    acc_stage[j] = rv + FC_BIAS[j];
#endif
    mult_stage[j] = FC_MULT[j];
  }
  for (int g = 0; g < (CIF_NCLS + 3) / 4; g++) {
    epv_lvb(5, (uint32_t)(g * 16), (uint32_t)(uintptr_t)acc_stage);
    epv_lvb(6, (uint32_t)(g * 16), (uint32_t)(uintptr_t)mult_stage);
    epv_vreq4(7, 5, 6);
    epv_svb(7, 0, (uint32_t)(uintptr_t)(logits + g * 4));
  }
}

/* ------------------------------------------------------------ 软件模拟路径 */
static void conv_emul(const int8_t *in, int iw, int oh, int ow,
                      const int8_t *wg, const int32_t *bias,
                      const int32_t *mult, int shift, int8_t *out)
{
  emul_cfg(VCFG_S(shift) | VCFG_RND | VCFG_RB(CIF_RB));
  for (int y = 0; y < oh; y++)
    for (int x = 0; x < ow; x++) {
      int32_t acc[CIF_COUT];
      const int8_t *base = in + (y * iw + x) * CIF_CIN;
      for (int oc = 0; oc < CIF_COUT; oc++) acc[oc] = bias[oc];
      for (int k = 0; k < 9; k++) {
        emul_lvb(0, (uint32_t)(uintptr_t)(base + ((k / 3) * iw + (k % 3)) * CIF_CIN));
        for (int oc = 0; oc < CIF_COUT; oc++) {
          emul_lvb(1, (uint32_t)(uintptr_t)(wg + (long)oc * KPIX + k * CIF_CIN));
          int32_t rv;
          emul_vdot8(&rv, 0, 1);
          acc[oc] += rv;
        }
      }
      for (int g = 0; g < CIF_COUT / 4; g++) {
        acc_stage[0] = acc[g * 4];     mult_stage[0] = mult[g * 4];
        acc_stage[1] = acc[g * 4 + 1]; mult_stage[1] = mult[g * 4 + 1];
        acc_stage[2] = acc[g * 4 + 2]; mult_stage[2] = mult[g * 4 + 2];
        acc_stage[3] = acc[g * 4 + 3]; mult_stage[3] = mult[g * 4 + 3];
        emul_lvb(5, (uint32_t)(uintptr_t)acc_stage);
        emul_lvb(6, (uint32_t)(uintptr_t)mult_stage);
        emul_vreq4(7, 5, 6);
        emul_vrelu8(7, 7);
        emul_svb(7, (uint32_t)(uintptr_t)(out + ((y * ow + x) * CIF_COUT
                                                 + g * 4)));
      }
    }
}

static void pool_emul(const int8_t *l2, int8_t *out) {
#ifdef EPV32_PYNQ_CIFAR_QUADRANTS
  for (int q = 0; q < 4; q++) {
    const int8_t *base = l2 + ((q / 2) * 2 * CIF_W2 + (q % 2) * 2) * CIF_COUT;
    emul_lvb(0, (uint32_t)(uintptr_t)base);
    emul_lvb(1, (uint32_t)(uintptr_t)(base + CIF_COUT));
    emul_lvb(2, (uint32_t)(uintptr_t)(base + CIF_W2 * CIF_COUT));
    emul_lvb(3, (uint32_t)(uintptr_t)(base + (CIF_W2 + 1) * CIF_COUT));
    emul_vmax8(4, 0, 1); emul_vmax8(5, 2, 3); emul_vmax8(6, 4, 5);
    emul_svb(6, (uint32_t)(uintptr_t)(out + q * CIF_COUT));
  }
#if POOL_N == 8 * CIF_COUT
  pool_region_means(l2, out);
#endif
#else
  const int8_t *base = l2;
  for (int p = 0; p < CIF_H2 * CIF_W2; p += 4) {
    emul_lvb(0, (uint32_t)(uintptr_t)(base + p * CIF_CIN));
    emul_lvb(1, (uint32_t)(uintptr_t)(base + (p + 1) * CIF_CIN));
    emul_lvb(2, (uint32_t)(uintptr_t)(base + (p + 2) * CIF_CIN));
    emul_lvb(3, (uint32_t)(uintptr_t)(base + (p + 3) * CIF_CIN));
    emul_vmax8(4, 0, 1); emul_vmax8(5, 2, 3); emul_vmax8(6, 4, 5);
    if (p == 0) emul_vmax8(7, 6, 6); else emul_vmax8(7, 7, 6);
  }
  emul_svb(7, (uint32_t)(uintptr_t)out);
#endif
}

static void fc_emul(const int8_t *p, int8_t *logits) {
#ifndef EPV32_PYNQ_CIFAR_QUADRANTS
  emul_lvb(0, (uint32_t)(uintptr_t)p);
#endif
  emul_cfg(VCFG_S(FC_SHIFT) | VCFG_RND | VCFG_RB(CIF_RB));
  for (int j = 0; j < CIF_NCLS; j++) {
    int32_t rv;
    const int8_t *weights = FC_WEIGHTS + j * POOL_N;
#ifdef EPV32_PYNQ_CIFAR_QUADRANTS
    int32_t acc = FC_BIAS[j];
    for (int offset = 0; offset < POOL_N; offset += CIF_COUT) {
      emul_lvb(0, (uint32_t)(uintptr_t)(p + offset));
      emul_lvb(1, (uint32_t)(uintptr_t)(weights + offset));
      emul_vdot8(&rv, 0, 1);
      acc += rv;
    }
    acc_stage[j] = acc;
#else
    emul_lvb(1, (uint32_t)(uintptr_t)weights);
    emul_vdot8(&rv, 0, 1);
    acc_stage[j] = rv + FC_BIAS[j];
#endif
    mult_stage[j] = FC_MULT[j];
  }
  for (int g = 0; g < (CIF_NCLS + 3) / 4; g++) {
    emul_lvb(5, (uint32_t)(uintptr_t)(acc_stage + g * 4));
    emul_lvb(6, (uint32_t)(uintptr_t)(mult_stage + g * 4));
    emul_vreq4(7, 5, 6);
    emul_svb(7, (uint32_t)(uintptr_t)(logits + g * 4));
  }
}

/* ------------------------------------------------------------ 主流程 */
static uint64_t mc0;
static uint32_t cyc;

static void t_start(void) { mc0 = epv_rd_cycle(); }
static void t_end(void)   { cyc = (uint32_t)(epv_rd_cycle() - mc0); }

static int argmax8(const int8_t *v, int n) {
  int best = 0;
  for (int i = 1; i < n; i++) if (v[i] > v[best]) best = i;
  return best;
}

static void run_mode(int mode)
{
  const char *name = (mode == 0) ? "EPV" : (mode == 1) ? "SCALAR" : "EMUL";
  t_start();
  if (mode == 0) {
    conv_epv(act0, CIF_W0, CIF_H1, CIF_W1, cif_w1, cif_b1, cif_m1, CIF_S1, l1e);
    conv_epv(l1e, CIF_W1, CIF_H2, CIF_W2, cif_w2, cif_b2, cif_m2, CIF_S2, l2e);
    pool_epv(l2e, pfe);
    fc_epv(pfe, lge);
  } else if (mode == 1) {
    conv_ref(act0, CIF_W0, CIF_H1, CIF_W1, cif_w1, cif_b1, cif_m1, CIF_S1, l1r);
    conv_ref(l1r, CIF_W1, CIF_H2, CIF_W2, cif_w2, cif_b2, cif_m2, CIF_S2, l2r);
    pool_ref(l2r, pfr);
    fc_ref(pfr, lgr);
  } else {
    conv_emul(act0, CIF_W0, CIF_H1, CIF_W1, cif_w1, cif_b1, cif_m1, CIF_S1, l1m);
    conv_emul(l1m, CIF_W1, CIF_H2, CIF_W2, cif_w2, cif_b2, cif_m2, CIF_S2, l2m);
    pool_emul(l2m, pfm);
    fc_emul(pfm, lgm);
  }
  t_end();

  const int8_t *lg = (mode == 0) ? lge : (mode == 1) ? lgr : lgm;
  int top = argmax8(lg, CIF_NCLS);

  epv_puts("MODE "); epv_puts(name);
  epv_puts(" cycles="); epv_putu(cyc);
  epv_puts(" top1="); epv_putu((uint32_t)top);
  epv_puts(" logits3="); epv_puti(lg[0]); epv_putc(' ');
  epv_puti(lg[1]); epv_putc(' '); epv_puti(lg[2]);
  epv_puts("\r\n");
}

#ifdef EPV32_PYNQ_AUTOTILE
static int diff_bytes(const int8_t *actual, const int8_t *expected, int size)
{
  int count = 0;
  for (int i = 0; i < size; ++i) count += actual[i] != expected[i];
  return count;
}

#ifdef EPV32_PYNQ_LIVE_IMAGE
#ifdef EPV32_PYNQ_PROFILE_CONVOLUTION
struct convolution_counts { uint32_t words, macs, stalls; };

static struct convolution_counts read_convolution_counts(void)
{
  return (struct convolution_counts){epv_rd_csr(CSR_EPV_PROFILE_MEM_WORDS),
                                     epv_rd_csr(CSR_EPV_PROFILE_MAC_OPS),
                                     epv_rd_csr(CSR_EPV_PROFILE_STALL_CYCLES)};
}

static void print_word(uint32_t word)
{
  for (int shift = 0; shift < 32; shift += 8) epv_putc((char)(word >> shift));
}
#endif

static void print_compact_result(uint32_t l1, uint32_t l2, uint32_t pool_fc)
{
  const uint32_t layers[] = {l1, l2, pool_fc};
#ifdef EPV32_PYNQ_CONTINUOUS_IMAGE
  for (int layer = 0; layer < 3; ++layer) IMAGE_RESULT[layer] = layers[layer];
  for (int offset = 0; offset < CIF_NCLS; offset += 4) {
    uint32_t word = 0;
    for (int byte = 0; byte < 4 && offset + byte < CIF_NCLS; ++byte)
      word |= (uint32_t)(uint8_t)lga[offset + byte] << (8 * byte);
    IMAGE_RESULT[3 + offset / 4] = word;
  }
#else
#ifdef EPV32_PYNQ_PROFILE_CONVOLUTION
  epv_puts("EPV\x02");
#else
  epv_puts("EPV\x01");
#endif
  for (int layer = 0; layer < 3; ++layer) {
    for (int shift = 0; shift < 32; shift += 8)
      epv_putc((char)(layers[layer] >> shift));
  }
  for (int i = 0; i < CIF_NCLS; ++i) epv_putc((char)lga[i]);
#endif
}
#endif

static int run_autotile(const int8_t *input, int compare)
{
#ifdef EPV32_PYNQ_PROFILE_CONVOLUTION
  epv_profile_reset();
#endif
  const uint64_t start = epv_rd_cycle();
  at_cifar10_int8_op_conv1(input, l1a);
  const uint64_t end_l1 = epv_rd_cycle();
#ifdef EPV32_PYNQ_PROFILE_CONVOLUTION
  const struct convolution_counts counts1 = read_convolution_counts();
  const uint64_t start_l2 = epv_rd_cycle();
#else
  const uint64_t start_l2 = end_l1;
#endif
  at_cifar10_int8_op_conv2(l1a, l2a);
  const uint64_t end_l2 = epv_rd_cycle();
#ifdef EPV32_PYNQ_PROFILE_CONVOLUTION
  const struct convolution_counts counts2 = read_convolution_counts();
  const uint64_t start_pool = epv_rd_cycle();
#else
  const uint64_t start_pool = end_l2;
#endif
  pool_epv(l2a, pfa);
  fc_epv(pfa, lga);
  const uint64_t end = epv_rd_cycle();

#ifdef EPV32_PYNQ_LIVE_IMAGE
  if (!compare) {
    print_compact_result((uint32_t)(end_l1 - start), (uint32_t)(end_l2 - start_l2),
                         (uint32_t)(end - start_pool));
#ifdef EPV32_PYNQ_PROFILE_CONVOLUTION
    print_word(counts1.words);
    print_word(counts1.macs);
    print_word(counts1.stalls);
    print_word(counts2.words - counts1.words);
    print_word(counts2.macs - counts1.macs);
    print_word(counts2.stalls - counts1.stalls);
#endif
    return 1;
  }
#endif
  epv_puts("MODE AUTOTILE cycles="); epv_putu((uint32_t)(end - start));
  epv_puts(" top1="); epv_putu((uint32_t)argmax8(lga, CIF_NCLS));
  epv_puts("\nAUTOTILE_LAYERS l1="); epv_putu((uint32_t)(end_l1 - start));
  epv_puts(" l2="); epv_putu((uint32_t)(end_l2 - start_l2));
  epv_puts(" pool_fc="); epv_putu((uint32_t)(end - start_pool)); epv_puts("\n");
  if (!compare) return 1;

  int diff_l1 = diff_bytes(l1a, l1r, L1_N);
  int diff_l2 = diff_bytes(l2a, l2r, L2_N);
  int diff_pool = diff_bytes(pfa, pfr, POOL_N);
  int diff_logits = diff_bytes(lga, lgr, CIF_NCLS);
  int differences = diff_l1 + diff_l2 + diff_pool + diff_logits;
  epv_puts("AUTOTILE_DIFF="); epv_putu((uint32_t)differences); epv_puts("\n");
  if (differences) {
    epv_puts("AUTOTILE_DIFF_LAYERS l1="); epv_putu((uint32_t)diff_l1);
    epv_puts(" l2="); epv_putu((uint32_t)diff_l2);
    epv_puts(" pool="); epv_putu((uint32_t)diff_pool);
    epv_puts(" logits="); epv_putu((uint32_t)diff_logits); epv_puts("\n");
  }
  return differences == 0;
}

#ifdef EPV32_PYNQ_COMPARE_FUSION
static void relu_in_place(int8_t *data, int size)
{
  for (int offset = 0; offset < size; offset += 16) {
    epv_lvb(0, offset, data);
    epv_vrelu8(1, 0);
    epv_svb(1, offset, data);
  }
}

static int run_autotile_unfused(const int8_t *input)
{
  const uint64_t start = epv_rd_cycle();
  at_cifar10_int8_op_conv1_without_relu(input, l1a);
  relu_in_place(l1a, L1_N);
  const uint64_t end_l1 = epv_rd_cycle();
  at_cifar10_int8_op_conv2_without_relu(l1a, l2a);
  relu_in_place(l2a, L2_N);
  const uint64_t end_l2 = epv_rd_cycle();
  pool_epv(l2a, pfa);
  fc_epv(pfa, lga);
  const uint64_t end = epv_rd_cycle();

  epv_puts("MODE AUTOTILE_UNFUSED cycles="); epv_putu((uint32_t)(end - start));
  epv_puts(" top1="); epv_putu((uint32_t)argmax8(lga, CIF_NCLS));
  epv_puts("\nAUTOTILE_UNFUSED_LAYERS l1="); epv_putu((uint32_t)(end_l1 - start));
  epv_puts(" l2="); epv_putu((uint32_t)(end_l2 - end_l1));
  epv_puts(" pool_fc="); epv_putu((uint32_t)(end - end_l2));
  int diff_l1 = diff_bytes(l1a, l1r, L1_N);
  int diff_l2 = diff_bytes(l2a, l2r, L2_N);
  int diff_pool = diff_bytes(pfa, pfr, POOL_N);
  int diff_logits = diff_bytes(lga, lgr, CIF_NCLS);
  int differences = diff_l1 + diff_l2 + diff_pool + diff_logits;
  epv_puts("\nAUTOTILE_UNFUSED_DIFF="); epv_putu((uint32_t)differences); epv_puts("\n");
  if (differences) {
    epv_puts("AUTOTILE_UNFUSED_DIFF_LAYERS l1="); epv_putu((uint32_t)diff_l1);
    epv_puts(" l2="); epv_putu((uint32_t)diff_l2);
    epv_puts(" pool="); epv_putu((uint32_t)diff_pool);
    epv_puts(" logits="); epv_putu((uint32_t)diff_logits); epv_puts("\n");
  }
  return differences == 0;
}
#endif
#endif

static void print_logits(const int8_t *scores)
{
  epv_puts("LOGITS=");
  for (int j = 0; j < CIF_NCLS; j++) {
    if (j) epv_putc(' ');
    epv_puti(scores[j]);
  }
  epv_puts("\n");
}

int main(void)
{
  const uint32_t sample = *EPV_SYSC_GPIO;
  const int builtin = sample < CIF_NSIM;
#ifdef EPV32_PYNQ_LIVE_IMAGE
  if (sample == IMAGE_CLASSIFY) {
#ifdef EPV32_PYNQ_CONTINUOUS_IMAGE
    uint32_t completed = 0;
    for (;;) {
      const uint32_t requested = IMAGE_REQUEST;
      if (requested == completed) continue;
      run_autotile(HOST_RGB, 0);
      IMAGE_COMPLETE = requested;
      completed = requested;
    }
#else
    run_autotile(HOST_RGB, 0);
    return 0;
#endif
  }
  if (!builtin && sample != IMAGE_COMPARE) epv_exit(2);
#else
  if (!builtin) epv_exit(2);
#endif
  epv_puts("EPV32 PYNQ-Z2: CIFAR-10 INT8\n");
  epv_puts("SYSID="); epv_putx(*EPV_SYSC_SYSID); epv_puts("\n");
  int status = epv32_run_selftest();
  if (status) epv_exit(status);

  if (builtin) {
    epv_puts("SAMPLE="); epv_putu(sample);
    epv_puts(" LABEL="); epv_putu((uint32_t)cif_lbl[sample]); epv_puts("\n");
  }
#ifdef EPV32_PYNQ_AUTOTILE
#ifdef EPV32_PYNQ_LIVE_IMAGE
  const int8_t *rgb = builtin ? board_rgb + sample * RGB_N : HOST_RGB;
#else
  const int8_t *rgb = board_rgb + sample * RGB_N;
#endif
  for (int p = 0; p < CIF_H0 * CIF_W0; ++p)
    for (int c = 0; c < CIF_CIN; ++c)
      act0[p * CIF_CIN + c] = c < 3 ? rgb[p * 3 + c] : 0;
#else
  for (int i = 0; i < ACT0_N; i++) act0[i] = cif_img[sample * ACT0_N + i];
#endif
  /* 依次运行三种模式，再逐项比较分类分数。 */
  for (int m = 0; m < 3; m++) run_mode(m);
  int autotile_ok = 1;
#ifdef EPV32_PYNQ_AUTOTILE
#ifdef EPV32_PYNQ_PADDED_AUTOTILE
  autotile_ok = run_autotile(act0, 1);
#else
  autotile_ok = run_autotile(rgb, 1);
#ifdef EPV32_PYNQ_COMPARE_FUSION
  if (!run_autotile_unfused(rgb)) autotile_ok = 0;
#endif
#endif
#endif
  { int eq01 = 1, eq02 = 1;
    for (int j = 0; j < CIF_NCLS; j++) {
      if (lge[j] != lgr[j]) eq01 = 0;
      if (lge[j] != lgm[j]) eq02 = 0;
    }
    epv_puts("EQ01="); epv_putu((uint32_t)eq01);
    epv_puts(" EQ02="); epv_putu((uint32_t)eq02);
    epv_puts("\r\n");
    print_logits(lge);
    int ref_ok = 1;
    if (builtin) {
      for (int j = 0; j < CIF_NCLS; j++)
        if (lge[j] != FC_EXPECTED[sample * CIF_NCLS + j]) ref_ok = 0;
      epv_puts("REF_OK="); epv_putu((uint32_t)ref_ok); epv_puts("\n");
    }
    return (eq01 && eq02 && ref_ok && autotile_ok) ? 0 : 1;
  }
}
