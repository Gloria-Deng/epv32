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
#define REGION_H     (CIF_H2 / 2)
#define REGION_W     (CIF_W2 / 2)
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
#ifdef EPV32_PYNQ_ADAPTIVE_IMAGE
#if CIF_H0 > 8
#ifndef EPV32_IMAGE10_BALANCED_MARGIN
#define EPV32_IMAGE10_BALANCED_MARGIN 5
#endif
#define IMAGE_MARGIN_STRING_INNER(x) #x
#define IMAGE_MARGIN_STRING(x) IMAGE_MARGIN_STRING_INNER(x)
enum { IMAGE_CLASSIFY_BALANCED = 29, IMAGE_BALANCED_MARGIN = EPV32_IMAGE10_BALANCED_MARGIN };
static const char image10_balanced_protocol[] __attribute__((used)) =
    "EPV32_IMAGE10_MARGIN" IMAGE_MARGIN_STRING(EPV32_IMAGE10_BALANCED_MARGIN) "_V1";
#ifdef EPV32_IMAGE10_SECONDARY_Q16
#include "image_replay_weights.h"
#if IMAGE_REPLAY_FC_SHIFT != FC_SHIFT
#define EPV32_PASS_SPECIFIC_FC_SHIFT
#endif
const char epv32_image10_secondary_protocol[] __attribute__((used)) =
    "EPV32_IMAGE10_SECONDARY" IMAGE_MARGIN_STRING(EPV32_IMAGE10_SECONDARY_Q16) "_V1";
#endif
#else
enum { IMAGE_CLASSIFY_BALANCED = 29, IMAGE_BALANCED_MARGIN = 8 };
#endif
#define IMAGE_ADAPTIVE_FLAG (1u << 31)
static const char image_balanced_protocol[] __attribute__((used)) = "EPV32_IMAGE_BALANCED_V1";

#define IMAGE_EXT_RESULT ((volatile uint32_t *)(EPV_RAM_BASE + 48u * 1024u - 64u))
#ifndef IMAGE_MIRROR_MARGIN
#define IMAGE_MIRROR_MARGIN 2
#endif
#endif

#ifdef EPV32_RESIDENT_IMAGE
#define IMAGE_BUFFER(name, size) static EPV_SVB_BUF(name, size)
#else
#define IMAGE_BUFFER(name, size) EPV_SVB_BUF(name, size)
#endif
static int8_t act0[ACT0_N] __attribute__((aligned(4)));
#if CIF_H0 == 12 && defined(EPV32_PYNQ_AUTOTILE)
IMAGE_BUFFER(l1r, L1_N)
IMAGE_BUFFER(l2r, L2_N)
IMAGE_BUFFER(pfr, POOL_N)

#define l1e l1a
#define l2e l2a
#define pfe pfa
#define l1m l1a
#define l2m l2a
#define pfm pfa
#else
IMAGE_BUFFER(l1r, L1_N) IMAGE_BUFFER(l1e, L1_N) IMAGE_BUFFER(l1m, L1_N)
IMAGE_BUFFER(l2r, L2_N) _Alignas(4) IMAGE_BUFFER(l2e, L2_N) IMAGE_BUFFER(l2m, L2_N)
IMAGE_BUFFER(pfr, POOL_N) _Alignas(4) IMAGE_BUFFER(pfe, POOL_N) IMAGE_BUFFER(pfm, POOL_N)
#endif
IMAGE_BUFFER(lgr, CIF_CIN) IMAGE_BUFFER(lge, CIF_CIN) IMAGE_BUFFER(lgm, CIF_CIN)
#ifdef EPV32_PYNQ_AUTOTILE
#if defined(EPV32_PYNQ_PAIRED_CONV) || CIF_H0 == 12
_Alignas(4) IMAGE_BUFFER(l1a, L1_N)
#else
IMAGE_BUFFER(l1a, L1_N)
#endif
_Alignas(4) IMAGE_BUFFER(l2a, L2_N)
_Alignas(4) IMAGE_BUFFER(pfa, POOL_N) IMAGE_BUFFER(lga, CIF_CIN)
#endif
#undef IMAGE_BUFFER

static int32_t acc_stage[CIF_CIN] __attribute__((aligned(4)));
static int32_t mult_stage[CIF_CIN] __attribute__((aligned(4)));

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
    const int8_t *base = l2 + ((q / 2) * REGION_H * CIF_W2 + (q % 2) * REGION_W) * CIF_COUT;
    for (int c = 0; c < CIF_COUT; ++c) {
      int sum = 0;
      for (int y = 0; y < REGION_H; ++y)
        for (int x = 0; x < REGION_W; ++x)
          sum += base[(y * CIF_W2 + x) * CIF_COUT + c];
      out[(q + 4) * CIF_COUT + c] = (int8_t)((sum + REGION_H * REGION_W / 2) / (REGION_H * REGION_W));
    }
  }
}
#endif

static void pool_ref(const int8_t *l2, int8_t *out) {
#ifdef EPV32_PYNQ_CIFAR_QUADRANTS
  for (int q = 0; q < 4; q++) {
    const int8_t *base = l2 + ((q / 2) * REGION_H * CIF_W2 + (q % 2) * REGION_W) * CIF_COUT;
    for (int c = 0; c < CIF_COUT; c++) {
      int8_t m = base[c];
      for (int y = 0; y < REGION_H; y++)
        for (int x = 0; x < REGION_W; x++) {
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

#if defined(EPV32_PYNQ_CIFAR_QUADRANTS) && POOL_N == 8 * CIF_COUT && REGION_H == 2 && REGION_W == 2
static void pool_epv_region_mean(const int8_t *top, int8_t *out)
{
  const int8_t *bottom = top + CIF_W2 * CIF_COUT;
  const uint32_t sign = 0x80808080u;
  const uint32_t mask = 0x00ff00ffu;
  const uint32_t rounding = 0x00020002u;
  for (int c = 0; c < CIF_COUT; c += 4) {
    uint32_t top_left, top_right, bottom_left, bottom_right;
    __builtin_memcpy(&top_left, __builtin_assume_aligned(top + c, 4), sizeof(top_left));
    __builtin_memcpy(&top_right, __builtin_assume_aligned(top + CIF_COUT + c, 4), sizeof(top_right));
    __builtin_memcpy(&bottom_left, __builtin_assume_aligned(bottom + c, 4), sizeof(bottom_left));
    __builtin_memcpy(&bottom_right, __builtin_assume_aligned(bottom + CIF_COUT + c, 4), sizeof(bottom_right));

    top_left ^= sign;
    top_right ^= sign;
    bottom_left ^= sign;
    bottom_right ^= sign;
    uint32_t even = (top_left & mask) + (top_right & mask)
                    + (bottom_left & mask) + (bottom_right & mask) + rounding;
    uint32_t odd = ((top_left >> 8) & mask) + ((top_right >> 8) & mask)
                   + ((bottom_left >> 8) & mask) + ((bottom_right >> 8) & mask) + rounding;
    uint32_t mean = (((even >> 2) & mask) | (((odd >> 2) & mask) << 8)) ^ sign;
    __builtin_memcpy(__builtin_assume_aligned(out + c, 4), &mean, sizeof(mean));
  }
}
#elif defined(EPV32_PYNQ_CIFAR_QUADRANTS) && POOL_N == 8 * CIF_COUT && REGION_H == REGION_W && (REGION_H == 3 || REGION_H == 4)
static inline uint32_t pool_word(const int8_t *ptr)
{
  uint32_t word;
  __builtin_memcpy(&word, __builtin_assume_aligned(ptr, 4), sizeof(word));
  return word;
}

#if REGION_H == 3
static inline uint32_t pool_mean9(uint32_t sum)
{

  return (sum * 3641u) >> 15;
}

static void pool_epv_region_mean(const int8_t *top, int8_t *out)
{
  const int row = CIF_W2 * CIF_COUT;
  const uint32_t mask = 0x00ff00ffu;
  const uint32_t rounding = 0x00040004u;
  for (int c = 0; c < CIF_COUT; c += 4) {
    const int8_t *src = top + c;

    uint32_t top_pair = pool_word(src) + pool_word(src + CIF_COUT);
    uint32_t middle_pair = pool_word(src + row) + pool_word(src + row + CIF_COUT);
    uint32_t bottom_pair = pool_word(src + 2 * row) + pool_word(src + 2 * row + CIF_COUT);
    uint32_t right_pair = pool_word(src + 2 * CIF_COUT) + pool_word(src + row + 2 * CIF_COUT);
    uint32_t last = pool_word(src + 2 * row + 2 * CIF_COUT);
    uint32_t even = (top_pair & mask) + (middle_pair & mask) + (bottom_pair & mask)
                  + (right_pair & mask) + (last & mask) + rounding;
    uint32_t odd = ((top_pair >> 8) & mask) + ((middle_pair >> 8) & mask) + ((bottom_pair >> 8) & mask)
                 + ((right_pair >> 8) & mask) + ((last >> 8) & mask) + rounding;
    uint32_t mean = pool_mean9(even & 0xffffu) | (pool_mean9(odd & 0xffffu) << 8)
                  | (pool_mean9(even >> 16) << 16) | (pool_mean9(odd >> 16) << 24);
    __builtin_memcpy(__builtin_assume_aligned(out + c, 4), &mean, sizeof(mean));
  }
}
#else
static void pool_epv_region_mean(const int8_t *top, int8_t *out)
{
  const uint32_t mask = 0x00ff00ffu;
  for (int c = 0; c < CIF_COUT; c += 4) {
    uint32_t even = 0x00080008u, odd = 0x00080008u;
    for (int y = 0; y < 4; ++y) {
      const int8_t *row = top + y * CIF_W2 * CIF_COUT + c;

      uint32_t left = pool_word(row) + pool_word(row + CIF_COUT);
      uint32_t right = pool_word(row + 2 * CIF_COUT) + pool_word(row + 3 * CIF_COUT);
      even += (left & mask) + (right & mask);
      odd += ((left >> 8) & mask) + ((right >> 8) & mask);
    }
    uint32_t mean = ((even >> 4) & mask) | (((odd >> 4) & mask) << 8);
    __builtin_memcpy(__builtin_assume_aligned(out + c, 4), &mean, sizeof(mean));
  }
}
#endif
#endif

static void pool_epv(const int8_t *l2, int8_t *out) {
#ifdef EPV32_PYNQ_CIFAR_QUADRANTS
  for (int q = 0; q < 4; q++) {
    const int8_t *base = l2 + ((q / 2) * REGION_H * CIF_W2 + (q % 2) * REGION_W) * CIF_COUT;
#if REGION_H == 2 && REGION_W == 2
    epv_lvb(0, 0, (uint32_t)(uintptr_t)base);
    epv_lvb(1, CIF_COUT, (uint32_t)(uintptr_t)base);
    epv_lvb(2, CIF_W2 * CIF_COUT, (uint32_t)(uintptr_t)base);
    epv_lvb(3, (CIF_W2 + 1) * CIF_COUT, (uint32_t)(uintptr_t)base);
    epv_vmax8(4, 0, 1); epv_vmax8(5, 2, 3); epv_vmax8(6, 4, 5);
    epv_svb(6, q * CIF_COUT, (uint32_t)(uintptr_t)out);
#if POOL_N == 8 * CIF_COUT
    pool_epv_region_mean(base, out + (q + 4) * CIF_COUT);
#endif
#elif REGION_H == 3 && REGION_W == 3 && POOL_N == 8 * CIF_COUT
    epv_lvb(6, 0, (uintptr_t)base);
    epv_lvb(0, CIF_COUT, (uintptr_t)base);
    epv_lvb(1, 2 * CIF_COUT, (uintptr_t)base);
    epv_vmax8(6, 6, 0);
    epv_vmax8(6, 6, 1);
    for (int y = 1; y < 3; ++y) {
      const int8_t *row = base + y * CIF_W2 * CIF_COUT;
      epv_lvb(0, 0, (uintptr_t)row);
      epv_lvb(1, CIF_COUT, (uintptr_t)row);
      epv_lvb(2, 2 * CIF_COUT, (uintptr_t)row);
      epv_vmax8(6, 6, 0);
      epv_vmax8(6, 6, 1);
      epv_vmax8(6, 6, 2);
    }
    epv_svb(6, q * CIF_COUT, (uintptr_t)out);
    pool_epv_region_mean(base, out + (q + 4) * CIF_COUT);
#else
    epv_lvb(6, 0, (uintptr_t)base);
    for (int y = 0; y < REGION_H; ++y)
      for (int x = (y == 0); x < REGION_W; ++x) {
        epv_lvb(0, (y * CIF_W2 + x) * CIF_COUT, (uintptr_t)base);
        epv_vmax8(6, 6, 0);
      }
    epv_svb(6, q * CIF_COUT, (uintptr_t)out);
#if REGION_H == 4 && REGION_W == 4 && POOL_N == 8 * CIF_COUT
    pool_epv_region_mean(base, out + (q + 4) * CIF_COUT);
#endif
#endif
  }
#if POOL_N == 8 * CIF_COUT && !(REGION_H == REGION_W && (REGION_H == 2 || REGION_H == 3 || REGION_H == 4))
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

#ifdef CIF_PET_SOURCES
static void amend_pet_scores(const int8_t *pooled, int8_t *scores)
{
  const int cat = 3, dog = 5;
  const int best_pet = scores[cat] >= scores[dog] ? scores[cat] : scores[dog];
  int possible = -129;
  if ((CIF_PET_SOURCES & (1 << 2)) && scores[2] > possible) possible = scores[2];
  if ((CIF_PET_SOURCES & (1 << 4)) && scores[4] > possible) possible = scores[4];
  if ((CIF_PET_SOURCES & (1 << 6)) && scores[6] > possible) possible = scores[6];
  if ((CIF_PET_SOURCES & (1 << 7)) && scores[7] > possible) possible = scores[7];
  if (possible < best_pet || possible - best_pet > CIF_PET_DISTANCE)
    return;

  int best = 0;
  for (int label = 1; label < CIF_NCLS; ++label)
    if (scores[label] > scores[best]) best = label;
  if (!((CIF_PET_SOURCES >> best) & 1))
    return;

  int32_t cat_vote = cif_pet_bias[0], dog_vote = cif_pet_bias[1];
  const uint32_t weights = (uint32_t)(uintptr_t)cif_pet_weights;
  for (int i = 0; i < POOL_N; i += 16) {
    int32_t dot;
    epv_lvb(0, i, (uint32_t)(uintptr_t)pooled);
    epv_lvb(1, i, weights);
    epv_vdot8(dot, 0, 1);
    cat_vote += dot;
    epv_lvb(1, POOL_N + i, weights);
    epv_vdot8(dot, 0, 1);
    dog_vote += dot;
  }
  acc_stage[0] = cat_vote;
  acc_stage[1] = dog_vote;
  mult_stage[0] = cif_pet_multiplier[0];
  mult_stage[1] = cif_pet_multiplier[1];
  epv_cfg(VCFG_S(CIF_PET_SHIFT) | VCFG_RND | VCFG_RB(CIF_RB));
  epv_lvb(0, 0, (uint32_t)(uintptr_t)acc_stage);
  epv_lvb(1, 0, (uint32_t)(uintptr_t)mult_stage);
  epv_vreq4(2, 0, 1);
  _Alignas(4) int8_t votes[16];
  epv_svb(2, 0, (uint32_t)(uintptr_t)votes);
  const int pet = votes[0] >= votes[1] ? 0 : 1;
  if (votes[pet] > scores[best] + CIF_PET_LEAD &&
      votes[pet] - votes[1-pet] >= CIF_PET_SEPARATION)
    scores[pet == 0 ? cat : dog] = votes[pet];
}
#endif

#ifdef EPV32_IMAGE10_SECONDARY_Q16
#define FC_ACTIVE_WEIGHTS fc_weights
#define FC_ACTIVE_BIAS fc_bias
#define FC_ACTIVE_MULT fc_mult
static __attribute__((noipa)) void fc_epv_with_weights(const int8_t *p, int8_t *logits,
    const int8_t *fc_weights, const int32_t *fc_bias, const int32_t *fc_mult) {
#else
#define FC_ACTIVE_WEIGHTS FC_WEIGHTS
#define FC_ACTIVE_BIAS FC_BIAS
#define FC_ACTIVE_MULT FC_MULT
static void fc_epv(const int8_t *p, int8_t *logits) {
#endif
  epv_lvb(0, 0, (uint32_t)(uintptr_t)p);
#ifdef EPV32_PYNQ_CIFAR_QUADRANTS
  epv_lvb(2, CIF_COUT, (uint32_t)(uintptr_t)p);
  epv_lvb(3, 2 * CIF_COUT, (uint32_t)(uintptr_t)p);
  epv_lvb(4, 3 * CIF_COUT, (uint32_t)(uintptr_t)p);
#if POOL_N == 8 * CIF_COUT

  epv_lvb(5, 4 * CIF_COUT, (uint32_t)(uintptr_t)p);
  epv_lvb(6, 5 * CIF_COUT, (uint32_t)(uintptr_t)p);
#ifdef EPV32_REUSE_CLASSIFIER_INPUT
  epv_lvb(7, 6 * CIF_COUT, (uint32_t)(uintptr_t)p);
#endif
#endif
#endif
#ifndef EPV32_PASS_SPECIFIC_FC_SHIFT
  epv_cfg(VCFG_S(FC_SHIFT) | VCFG_RND | VCFG_RB(CIF_RB));
#endif
  for (int j = 0; j < CIF_NCLS; j++) {
    const int8_t *weights = FC_ACTIVE_WEIGHTS + j * POOL_N;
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
    int32_t sum = first + second + third + fourth + FC_ACTIVE_BIAS[j];
#if POOL_N == 8 * CIF_COUT
    int32_t mean_first, mean_second;
    epv_lvb(1, 4 * CIF_COUT, (uint32_t)(uintptr_t)weights);
    epv_vdot8(mean_first, 5, 1);
    epv_lvb(1, 5 * CIF_COUT, (uint32_t)(uintptr_t)weights);
    epv_vdot8(mean_second, 6, 1);
    sum += mean_first + mean_second;
#ifdef EPV32_REUSE_CLASSIFIER_INPUT
    int32_t mean_third;
    epv_lvb(1, 6 * CIF_COUT, (uint32_t)(uintptr_t)weights);
    epv_vdot8(mean_third, 7, 1);
    sum += mean_third;
#else
    for (int offset = 6 * CIF_COUT; offset < POOL_N; offset += CIF_COUT) {
      int32_t dot;
      epv_lvb(7, offset, (uint32_t)(uintptr_t)p);
      epv_lvb(1, offset, (uint32_t)(uintptr_t)weights);
      epv_vdot8(dot, 7, 1);
      sum += dot;
    }
#endif
#endif
    acc_stage[j] = sum;
#else
    register int32_t rv asm("t0");
    epv_lvb(1, 0, (uint32_t)(uintptr_t)weights);
    epv_vdot8(rv, 0, 1);
    acc_stage[j] = rv + FC_ACTIVE_BIAS[j];
#endif
    mult_stage[j] = FC_ACTIVE_MULT[j];
  }
#if POOL_N == 8 * CIF_COUT && defined(EPV32_REUSE_CLASSIFIER_INPUT)

  epv_lvb(0, 7 * CIF_COUT, (uint32_t)(uintptr_t)p);
  for (int j = 0; j < CIF_NCLS; ++j) {
    int32_t dot;
    epv_lvb(1, 7 * CIF_COUT, (uint32_t)(uintptr_t)(FC_ACTIVE_WEIGHTS + j * POOL_N));
    epv_vdot8(dot, 0, 1);
    acc_stage[j] += dot;
  }
#endif
  for (int g = 0; g < (CIF_NCLS + 3) / 4; g++) {
    epv_lvb(5, (uint32_t)(g * 16), (uint32_t)(uintptr_t)acc_stage);
    epv_lvb(6, (uint32_t)(g * 16), (uint32_t)(uintptr_t)mult_stage);
    epv_vreq4(7, 5, 6);
    epv_svb(7, 0, (uint32_t)(uintptr_t)(logits + g * 4));
  }
}
#undef FC_ACTIVE_WEIGHTS
#undef FC_ACTIVE_BIAS
#undef FC_ACTIVE_MULT
#ifdef EPV32_IMAGE10_SECONDARY_Q16
static void fc_epv(const int8_t *p, int8_t *logits) {
#ifdef EPV32_PASS_SPECIFIC_FC_SHIFT
  epv_cfg(VCFG_S(FC_SHIFT) | VCFG_RND | VCFG_RB(CIF_RB));
#endif
  fc_epv_with_weights(p, logits, FC_WEIGHTS, FC_BIAS, FC_MULT);
}
#endif

#ifdef CIF_PAIR_CLASSES
static void refine_animal_pair(const int8_t *pooled, int8_t *scores)
{
  int first = cif_pair_classes[0], second = cif_pair_classes[1];
  if (scores[second] > scores[first]) {
    int tmp = first;
    first = second;
    second = tmp;
  }
  for (int i = 2; i < CIF_PAIR_CLASSES; ++i) {
    int label = cif_pair_classes[i];
    if (scores[label] > scores[first]) {
      second = first;
      first = label;
    } else if (scores[label] > scores[second]) {
      second = label;
    }
  }
  int gap = scores[first] - scores[second];
  int row = (int)cif_pair_lookup[first * CIF_NCLS + second] - 1;
  if (row < 0 || gap == 0 || gap > cif_pair_margin[row])
    return;

  for (int label = 0; label < CIF_NCLS; ++label) {
    if (!((CIF_PAIR_CLASS_MASK >> label) & 1) &&
        (scores[label] > scores[second] || (scores[label] == scores[second] && label < second)))
      return;
  }

  int32_t vote = cif_pair_bias[row];
  uint32_t weights = (uint32_t)(uintptr_t)(cif_pair_weights + row * POOL_N);
  for (int offset = 0; offset < POOL_N; offset += 16) {
    int32_t dot;
    epv_lvb(0, offset, (uint32_t)(uintptr_t)pooled);
    epv_lvb(1, offset, weights);
    epv_vdot8(dot, 0, 1);
    vote += dot;
  }
  if ((first < second && vote > cif_pair_upper[row]) ||
      (first > second && vote < -cif_pair_lower[row])) {
    int8_t saved = scores[first];
    scores[first] = scores[second];
    scores[second] = saved;
  }
}
#endif

static inline void classify_epv(const int8_t *pooled, int8_t *scores)
{
  fc_epv(pooled, scores);
#ifdef CIF_PET_SOURCES
  amend_pet_scores(pooled, scores);
#endif
#ifdef CIF_PAIR_CLASSES
  refine_animal_pair(pooled, scores);
#endif
}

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
    const int8_t *base = l2 + ((q / 2) * REGION_H * CIF_W2 + (q % 2) * REGION_W) * CIF_COUT;
#if REGION_H == 2 && REGION_W == 2
    emul_lvb(0, (uint32_t)(uintptr_t)base);
    emul_lvb(1, (uint32_t)(uintptr_t)(base + CIF_COUT));
    emul_lvb(2, (uint32_t)(uintptr_t)(base + CIF_W2 * CIF_COUT));
    emul_lvb(3, (uint32_t)(uintptr_t)(base + (CIF_W2 + 1) * CIF_COUT));
    emul_vmax8(4, 0, 1); emul_vmax8(5, 2, 3); emul_vmax8(6, 4, 5);
#else
    emul_lvb(6, (uint32_t)(uintptr_t)base);
    for (int y = 0; y < REGION_H; ++y)
      for (int x = (y == 0); x < REGION_W; ++x) {
        emul_lvb(0, (uint32_t)(uintptr_t)(base + (y * CIF_W2 + x) * CIF_COUT));
        emul_vmax8(6, 6, 0);
      }
#endif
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
    classify_epv(pfe, lge);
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

#ifdef EPV32_PYNQ_CONTINUOUS_IMAGE
static void write_image_pass(const uint32_t layers[3])
{
  for (int layer = 0; layer < 3; ++layer) IMAGE_RESULT[layer] = layers[layer];
  for (int offset = 0; offset < CIF_NCLS; offset += 4) {
    uint32_t word = 0;
    for (int byte = 0; byte < 4 && offset + byte < CIF_NCLS; ++byte)
      word |= (uint32_t)(uint8_t)lga[offset + byte] << (8 * byte);
    IMAGE_RESULT[3 + offset / 4] = word;
  }
}
#endif

static void print_compact_result(uint32_t l1, uint32_t l2, uint32_t pool_fc)
{
  const uint32_t layers[] = {l1, l2, pool_fc};
#ifdef EPV32_PYNQ_CONTINUOUS_IMAGE
  write_image_pass(layers);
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

#ifdef EPV32_PYNQ_ADAPTIVE_IMAGE
#ifdef EPV32_IMAGE10_SECONDARY_Q16
static void infer_image(const int8_t *rgb, uint32_t layers[3], int use_secondary)
#else
static void infer_image(const int8_t *rgb, uint32_t layers[3])
#endif
{
  const uint64_t start = epv_rd_cycle();
#ifdef EPV32_IMAGE10_SECONDARY_Q16
  at_cifar10_int8_op_conv1_with_weights(rgb, l1a,
      use_secondary ? image_replay_conv1_weights : at_cifar10_int8_w_conv1,
      use_secondary ? image_replay_conv1_bias : at_cifar10_int8_b_conv1,
      use_secondary ? image_replay_conv1_mult : at_cifar10_int8_m_conv1);
#else
  at_cifar10_int8_op_conv1(rgb, l1a);
#endif
  const uint64_t end_l1 = epv_rd_cycle();
#ifdef EPV32_IMAGE10_SECONDARY_Q16
  at_cifar10_int8_op_conv2_with_weights(l1a, l2a,
      use_secondary ? image_replay_conv2_weights : at_cifar10_int8_w_conv2,
      use_secondary ? image_replay_conv2_bias : at_cifar10_int8_b_conv2,
      use_secondary ? image_replay_conv2_mult : at_cifar10_int8_m_conv2);
#else
  at_cifar10_int8_op_conv2(l1a, l2a);
#endif
  const uint64_t end_l2 = epv_rd_cycle();
  pool_epv(l2a, pfa);
#ifdef EPV32_IMAGE10_SECONDARY_Q16
#ifdef EPV32_PASS_SPECIFIC_FC_SHIFT
  epv_cfg(VCFG_S(use_secondary ? IMAGE_REPLAY_FC_SHIFT : FC_SHIFT) | VCFG_RND | VCFG_RB(CIF_RB));
#endif
  fc_epv_with_weights(pfa, lga,
      use_secondary ? image_replay_fc_weights : FC_WEIGHTS,
      use_secondary ? image_replay_fc_bias : FC_BIAS,
      use_secondary ? image_replay_fc_mult : FC_MULT);
#else
  classify_epv(pfa, lga);
#endif
  const uint64_t end = epv_rd_cycle();
  layers[0] = (uint32_t)(end_l1 - start);
  layers[1] = (uint32_t)(end_l2 - end_l1);
  layers[2] = (uint32_t)(end - end_l2);
}

static void run_adaptive_image(int mirror_margin)
{
  const uint64_t start = epv_rd_cycle();
  uint32_t layers[3], mirror_cycles = 0;
  int16_t scores[CIF_NCLS];
  int highest = -129, second = -129;
#ifdef EPV32_IMAGE10_SECONDARY_Q16
  const int use_secondary = mirror_margin == IMAGE_BALANCED_MARGIN;
  infer_image(HOST_RGB, layers, 0);
#else
  infer_image(HOST_RGB, layers);
#endif
  write_image_pass(layers);
  for (int i = 0; i < CIF_NCLS; ++i) {
    const int value = lga[i];
    scores[i] = value;
    if (value >= highest) {
      second = highest;
      highest = value;
    } else if (value > second) {
      second = value;
    }
  }

  const int margin = highest - second;
  const int mirror = margin <= mirror_margin;
  if (mirror) {
    _Alignas(4) int8_t flipped[RGB_N];
#ifdef EPV32_IMAGE8_FLIP_WORDS
    _Static_assert(CIF_H0 == 8 && CIF_W0 == 8, "four-pixel RGB groups require 8x8");

#define EPV_UNROLL_N(n) _Pragma(#n)
#define EPV_RGB_UNROLL(n) EPV_UNROLL_N(GCC unroll n)
    EPV_RGB_UNROLL(EPV32_IMAGE8_FLIP_WORDS)
    for (int x = 0; x < 64; x += 4) {
      const int8_t *p = __builtin_assume_aligned(HOST_RGB + x * 3, 4);
      int8_t *dest = __builtin_assume_aligned(flipped + (x ^ 4) * 3, 4);
      uint32_t a, b, c, d, e, f;
      __builtin_memcpy(&a, p, 4);
      __builtin_memcpy(&b, p + 4, 4);
      __builtin_memcpy(&c, p + 8, 4);
      d = (c >> 8) | ((b >> 16) << 24);
      e = (b >> 24) | ((c & 255) << 8) | ((a >> 24) << 16) | (b << 24);
      f = ((b >> 8) & 255) | (a << 8);
      __builtin_memcpy(dest, &d, 4);
      __builtin_memcpy(dest + 4, &e, 4);
      __builtin_memcpy(dest + 8, &f, 4);
    }
#undef EPV_RGB_UNROLL
#undef EPV_UNROLL_N
#else
    for (int y = 0; y < CIF_H0; ++y) {
      const int8_t *row = HOST_RGB + y * CIF_W0 * 3;
      for (int x = 0; x < CIF_W0; ++x)
        __builtin_memcpy(flipped + (y * CIF_W0 + x) * 3, row + (CIF_W0 - 1 - x) * 3, 3);
    }
#endif
#ifdef EPV32_IMAGE10_SECONDARY_Q16
    infer_image(flipped, layers, use_secondary);
    mirror_cycles = layers[0] + layers[1] + layers[2];
    for (int i = 0; i < CIF_NCLS; ++i) {
      const int value = lga[i];

      scores[i] += use_secondary ? (value * EPV32_IMAGE10_SECONDARY_Q16 + 32768) >> 16 : value;
    }
#else
    infer_image(flipped, layers);
    mirror_cycles = layers[0] + layers[1] + layers[2];
    for (int i = 0; i < CIF_NCLS; ++i) scores[i] += lga[i];
#endif
  }
#ifdef EPV32_IMAGE10_SECONDARY_Q16

  uint32_t prediction = 0;
  if (use_secondary) {
    for (int i = 1; i < CIF_NCLS; ++i)
      if (scores[i] > scores[prediction]) prediction = i;
    ++prediction;
  }
  IMAGE_EXT_RESULT[0] = (uint32_t)(1 + mirror) | ((uint32_t)margin << 8) | (prediction << 16);
#else
  IMAGE_EXT_RESULT[0] = (uint32_t)(1 + mirror) | ((uint32_t)margin << 8);
#endif
  IMAGE_EXT_RESULT[1] = mirror_cycles;
  for (int i = 0; i < CIF_NCLS; i += 2)
    IMAGE_EXT_RESULT[3 + i / 2] = (uint16_t)scores[i] | ((uint32_t)(uint16_t)scores[i + 1] << 16);
  IMAGE_EXT_RESULT[2] = (uint32_t)(epv_rd_cycle() - start);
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
  classify_epv(pfa, lga);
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
  classify_epv(pfa, lga);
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

#ifdef EPV32_RESIDENT_IMAGE
void EPV32_RESIDENT_IMAGE(int mirror_margin)
{
  run_adaptive_image(mirror_margin);
}
#else
int main(void)
{
  const uint32_t sample = *EPV_SYSC_GPIO;
  const int builtin = sample < CIF_NSIM;
#ifdef EPV32_PYNQ_LIVE_IMAGE
  if (sample == IMAGE_CLASSIFY
#ifdef EPV32_PYNQ_ADAPTIVE_IMAGE
      || sample == IMAGE_CLASSIFY_BALANCED
#endif
  ) {
#ifdef EPV32_PYNQ_CONTINUOUS_IMAGE
    uint32_t completed = 0;
    for (;;) {
      const uint32_t requested = IMAGE_REQUEST;
      if (requested == completed) continue;
#ifdef EPV32_PYNQ_ADAPTIVE_IMAGE
      int mirror_margin = -1;
      if (requested & IMAGE_ADAPTIVE_FLAG)
        mirror_margin = *EPV_SYSC_GPIO == IMAGE_CLASSIFY_BALANCED ? IMAGE_BALANCED_MARGIN : IMAGE_MIRROR_MARGIN;
      run_adaptive_image(mirror_margin);
#else
      run_autotile(HOST_RGB, 0);
#endif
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
#endif
