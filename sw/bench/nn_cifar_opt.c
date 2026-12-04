/* Enumerable CIFAR convolution-kernel experiments.
 * The control source is included unchanged (except main renaming) so every arm
 * shares the exact same 24 images, trained weights, scalar reference, pool and
 * FC implementation.  KERNEL_ARM is selected by tools/kernel_opt.py. */
#define main cifar_control_main
#include "nn_cifar.c"
#undef main
#include "epv_conv_kernel.h"
#include "cifar_ref_bytes.h"

#ifndef KERNEL_ARM
#define KERNEL_ARM 0
#endif

#define ARM_DOT4       1
#define ARM_DOT8       2
#define ARM_OCM4       3
#define ARM_WS4        4
#define ARM_BCAST4     5
#define ARM_BCAST8     6
#define ARM_BCAST16    7
#define ARM_BCAST_PAD  8
#define ARM_TAIL_PROBE 9
#define ARM_JOINT4     10

#if KERNEL_ARM == ARM_DOT4
#define ARM_NAME "dot4_nhwc"
#elif KERNEL_ARM == ARM_DOT8
#define ARM_NAME "dot8_nhwc"
#elif KERNEL_ARM == ARM_OCM4
#define ARM_NAME "dot4_oc_major"
#elif KERNEL_ARM == ARM_WS4
#define ARM_NAME "dot4_ws_x4"
#elif KERNEL_ARM == ARM_BCAST4
#define ARM_NAME "vmac_bcast4"
#elif KERNEL_ARM == ARM_BCAST8
#define ARM_NAME "vmac_bcast8"
#elif KERNEL_ARM == ARM_BCAST16
#define ARM_NAME "vmac_bcast16"
#elif KERNEL_ARM == ARM_BCAST_PAD
#define ARM_NAME "vmac_bcast16_pad16"
#elif KERNEL_ARM == ARM_TAIL_PROBE
#define ARM_NAME "vmac_bcast16_tail"
#elif KERNEL_ARM == ARM_JOINT4
#define ARM_NAME "vmac_joint_space_channel"
#else
#define ARM_NAME "control16"
#endif

static int selected_cin_real;
static uint64_t epv_cyc_l1, epv_cyc_l2, epv_cyc_tail;
static uint64_t epv_ins_l1, epv_ins_l2, epv_ins_tail;
static uint64_t pack_cyc, pack_ins;
static uint32_t mismatch_l1, mismatch_l2, mismatch_pool, mismatch_logits;
static uint32_t py_bytes_l1, py_bytes_l2, py_bytes_pool, py_bytes_logits;
static uint32_t py_opt_l1, py_opt_l2, py_opt_pool, py_opt_logits;
static uint32_t tail_probe_mismatch;

static int8_t w1p[4 * 16 * 3 * 16] __attribute__((aligned(4)));
static int8_t w2p[4 * 16 * 3 * 16] __attribute__((aligned(4)));
static int8_t joint_act[CIF_H1 * CIF_W1 * 16 * 3 * 16] __attribute__((aligned(4)));

#define DOT_INTO(accv)                                                     \
  do {                                                                     \
    register int32_t rv asm("t0");                                         \
    __asm__ volatile(".insn r 0x2B, 0, 1, %0, x0, x1" : "=r"(rv));         \
    accv += rv;                                                            \
  } while (0)

#define DOT_INTO_V(accv, vv)                                               \
  do {                                                                     \
    register int32_t rv asm("t0");                                         \
    __asm__ volatile(".insn r 0x2B, 0, 1, %0, x0, x" #vv : "=r"(rv));      \
    accv += rv;                                                            \
  } while (0)

#define DOT4_ACC(base, g)                                                   \
  do {                                                                     \
    int32_t a0 = bias[(g) * 4], a1 = bias[(g) * 4 + 1];                    \
    int32_t a2 = bias[(g) * 4 + 2], a3 = bias[(g) * 4 + 3];                \
    for (int k = 0; k < 9; k++) {                                          \
      epv_lvb(0, (uint32_t)(((k / 3) * iw + (k % 3)) * CIF_CIN),          \
              (uint32_t)(uintptr_t)(base));                                \
      epv_lvb(1, (uint32_t)(k * CIF_CIN),                                  \
              (uint32_t)(uintptr_t)(wg + (long)((g) * 4 + 0) * KPIX));    \
      DOT_INTO(a0);                                                        \
      epv_lvb(1, (uint32_t)(k * CIF_CIN),                                  \
              (uint32_t)(uintptr_t)(wg + (long)((g) * 4 + 1) * KPIX));    \
      DOT_INTO(a1);                                                        \
      epv_lvb(1, (uint32_t)(k * CIF_CIN),                                  \
              (uint32_t)(uintptr_t)(wg + (long)((g) * 4 + 2) * KPIX));    \
      DOT_INTO(a2);                                                        \
      epv_lvb(1, (uint32_t)(k * CIF_CIN),                                  \
              (uint32_t)(uintptr_t)(wg + (long)((g) * 4 + 3) * KPIX));    \
      DOT_INTO(a3);                                                        \
    }                                                                      \
    acc_stage[0] = a0; acc_stage[1] = a1;                                   \
    acc_stage[2] = a2; acc_stage[3] = a3;                                   \
    mult_stage[0] = mult[(g) * 4]; mult_stage[1] = mult[(g) * 4 + 1];      \
    mult_stage[2] = mult[(g) * 4 + 2]; mult_stage[3] = mult[(g) * 4 + 3];  \
    epv_lvb(5, 0, (uint32_t)(uintptr_t)acc_stage);                          \
    epv_lvb(6, 0, (uint32_t)(uintptr_t)mult_stage);                         \
    epv_vreq4(7, 5, 6); epv_vrelu8(7, 7);                                  \
  } while (0)

#define DOT4_PIXEL(base, g)                                                \
  do {                                                                     \
    DOT4_ACC(base, g);                                                     \
    epv_svb(7, 0, (uint32_t)(uintptr_t)(out + (y * ow + x) * CIF_COUT      \
                                      + (g) * 4));                         \
  } while (0)

static void conv_dot4(const int8_t *in, int iw, int oh, int ow,
                      const int8_t *wg, const int32_t *bias,
                      const int32_t *mult, int shift, int8_t *out)
{
  epv_cfg(VCFG_S(shift) | VCFG_RND | VCFG_RB(CIF_RB));
  for (int y = 0; y < oh; y++)
    for (int x = 0; x < ow; x++) {
      const int8_t *base = in + (y * iw + x) * CIF_CIN;
      for (int g = 0; g < CIF_COUT / 4; g++) DOT4_PIXEL(base, g);
    }
}

static int8_t ocm_scratch[16] __attribute__((aligned(4)));

static void conv_ocm4(const int8_t *in, int iw, int oh, int ow,
                      const int8_t *wg, const int32_t *bias,
                      const int32_t *mult, int shift, int8_t *out)
{
  epv_cfg(VCFG_S(shift) | VCFG_RND | VCFG_RB(CIF_RB));
  for (int g = 0; g < CIF_COUT / 4; g++)
    for (int y = 0; y < oh; y++)
      for (int x = 0; x < ow; x++) {
        const int8_t *base = in + (y * iw + x) * CIF_CIN;
        DOT4_ACC(base, g);
        /* SVB 固定写 16B；组优先时先落 scratch，再只拷本组 4B，避免踩掉
         * 同一点后续组或下一点已写的低通道。代价计入本臂，不隐藏。 */
        epv_svb(7, 0, (uint32_t)(uintptr_t)ocm_scratch);
        for (int j = 0; j < 4; j++)
          out[(y * ow + x) * CIF_COUT + g * 4 + j] = ocm_scratch[j];
      }
}

static void conv_dot8(const int8_t *in, int iw, int oh, int ow,
                      const int8_t *wg, const int32_t *bias,
                      const int32_t *mult, int shift, int8_t *out)
{
  epv_cfg(VCFG_S(shift) | VCFG_RND | VCFG_RB(CIF_RB));
  for (int y = 0; y < oh; y++)
    for (int x = 0; x < ow; x++) {
      const int8_t *base = in + (y * iw + x) * CIF_CIN;
      for (int g = 0; g < CIF_COUT; g += 8) {
        int32_t a0 = bias[g], a1 = bias[g + 1], a2 = bias[g + 2];
        int32_t a3 = bias[g + 3], a4 = bias[g + 4], a5 = bias[g + 5];
        int32_t a6 = bias[g + 6], a7 = bias[g + 7];
        for (int k = 0; k < 9; k++) {
          epv_lvb(0, (uint32_t)(((k / 3) * iw + (k % 3)) * CIF_CIN),
                  (uint32_t)(uintptr_t)base);
#define DOT8_ONE(oc, accv)                                                 \
          epv_lvb(1, (uint32_t)(k * CIF_CIN),                              \
                  (uint32_t)(uintptr_t)(wg + (long)(g + (oc)) * KPIX));   \
          DOT_INTO(accv)
          DOT8_ONE(0, a0); DOT8_ONE(1, a1); DOT8_ONE(2, a2); DOT8_ONE(3, a3);
          DOT8_ONE(4, a4); DOT8_ONE(5, a5); DOT8_ONE(6, a6); DOT8_ONE(7, a7);
#undef DOT8_ONE
        }
        acc_stage[0] = a0; acc_stage[1] = a1; acc_stage[2] = a2; acc_stage[3] = a3;
        acc_stage[4] = a4; acc_stage[5] = a5; acc_stage[6] = a6; acc_stage[7] = a7;
        mult_stage[0] = mult[g]; mult_stage[1] = mult[g + 1];
        mult_stage[2] = mult[g + 2]; mult_stage[3] = mult[g + 3];
        mult_stage[4] = mult[g + 4]; mult_stage[5] = mult[g + 5];
        mult_stage[6] = mult[g + 6]; mult_stage[7] = mult[g + 7];
        epv_lvb(5, 0, (uint32_t)(uintptr_t)acc_stage);
        epv_lvb(6, 0, (uint32_t)(uintptr_t)mult_stage);
        epv_vreq4(7, 5, 6); epv_vrelu8(7, 7);
        epv_svb(7, 0, (uint32_t)(uintptr_t)(out + (y * ow + x) * CIF_COUT + g));
        acc_stage[0] = a4; acc_stage[1] = a5; acc_stage[2] = a6; acc_stage[3] = a7;
        mult_stage[0] = mult[g + 4]; mult_stage[1] = mult[g + 5];
        mult_stage[2] = mult[g + 6]; mult_stage[3] = mult[g + 7];
        epv_lvb(5, 0, (uint32_t)(uintptr_t)acc_stage);
        epv_lvb(6, 0, (uint32_t)(uintptr_t)mult_stage);
        epv_vreq4(7, 5, 6); epv_vrelu8(7, 7);
        epv_svb(7, 0, (uint32_t)(uintptr_t)(out + (y * ow + x) * CIF_COUT + g + 4));
      }
    }
}

static int8_t ws_scratch[16] __attribute__((aligned(4)));

/* Weight-stationary across four horizontal output pixels.  Four weight vectors
 * stay in v1..v4 for one k; 4x4 scalar accumulators still live on the stack. */
static void conv_ws4(const int8_t *in, int iw, int oh, int ow,
                     const int8_t *wg, const int32_t *bias,
                     const int32_t *mult, int shift, int8_t *out)
{
  epv_cfg(VCFG_S(shift) | VCFG_RND | VCFG_RB(CIF_RB));
  for (int g = 0; g < CIF_COUT; g += 4)
    for (int y = 0; y < oh; y++)
      for (int xb = 0; xb < ow; xb += 4) {
        int np = ow - xb < 4 ? ow - xb : 4;
        int32_t acc[4][4];
        for (int p = 0; p < np; p++)
          for (int j = 0; j < 4; j++) acc[p][j] = bias[g + j];
        for (int k = 0; k < 9; k++) {
          epv_lvb(1, (uint32_t)(k * CIF_CIN),
                  (uint32_t)(uintptr_t)(wg + (long)(g + 0) * KPIX));
          epv_lvb(2, (uint32_t)(k * CIF_CIN),
                  (uint32_t)(uintptr_t)(wg + (long)(g + 1) * KPIX));
          epv_lvb(3, (uint32_t)(k * CIF_CIN),
                  (uint32_t)(uintptr_t)(wg + (long)(g + 2) * KPIX));
          epv_lvb(4, (uint32_t)(k * CIF_CIN),
                  (uint32_t)(uintptr_t)(wg + (long)(g + 3) * KPIX));
          for (int p = 0; p < np; p++) {
            const int8_t *base = in + ((y + k / 3) * iw + xb + p + k % 3) * CIF_CIN;
            epv_lvb(0, 0, (uint32_t)(uintptr_t)base);
            DOT_INTO_V(acc[p][0], 1); DOT_INTO_V(acc[p][1], 2);
            DOT_INTO_V(acc[p][2], 3); DOT_INTO_V(acc[p][3], 4);
          }
        }
        for (int p = 0; p < np; p++) {
          for (int j = 0; j < 4; j++) {
            acc_stage[j] = acc[p][j]; mult_stage[j] = mult[g + j];
          }
          epv_lvb(5, 0, (uint32_t)(uintptr_t)acc_stage);
          epv_lvb(6, 0, (uint32_t)(uintptr_t)mult_stage);
          epv_vreq4(7, 5, 6); epv_vrelu8(7, 7);
          epv_svb(7, 0, (uint32_t)(uintptr_t)ws_scratch);
          for (int j = 0; j < 4; j++)
            out[((y * ow + xb + p) * CIF_COUT + g) + j] = ws_scratch[j];
        }
      }
}

/* Joint kernel-space/input-channel packing: each VMAC4 lane holds four spatial
 * taps for one output channel.  Four lanes therefore advance four OC at once.
 * Activation packing is per inference and is deliberately inside the timed
 * convolution, so this arm cannot hide its layout cost. */
static void joint_pack_weights(int8_t *dst, const int8_t *src,
                               int cin_real)
{
  for (int g = 0; g < CIF_COUT / 4; g++)
    for (int c = 0; c < cin_real; c++)
      for (int kg = 0; kg < 3; kg++)
        for (int j = 0; j < 4; j++)
          for (int m = 0; m < 4; m++) {
            int k = kg * 4 + m;
            dst[((g * cin_real + c) * 3 + kg) * 16 + j * 4 + m] =
              k < 9 ? src[(g * 4 + j) * KPIX + k * CIF_CIN + c] : 0;
          }
}

static void joint_pack_act(int8_t *dst, const int8_t *in,
                           int iw, int oh, int ow, int cin_real)
{
  int p = 0;
  for (int y = 0; y < oh; y++)
    for (int x = 0; x < ow; x++, p++)
      for (int c = 0; c < cin_real; c++)
        for (int kg = 0; kg < 3; kg++)
          for (int j = 0; j < 4; j++)
            for (int m = 0; m < 4; m++) {
              int k = kg * 4 + m;
              dst[((p * cin_real + c) * 3 + kg) * 16 + j * 4 + m] =
                k < 9 ? in[((y + k / 3) * iw + x + k % 3) * CIF_CIN + c] : 0;
            }
}

static void __attribute__((noinline))
conv_joint4(const int8_t *in, int iw, int oh, int ow,
            const int8_t *wp, const int32_t *bias,
            const int32_t *mult, int shift, int8_t *out)
{
  joint_pack_act(joint_act, in, iw, oh, ow, selected_cin_real);
  epv_cfg(VCFG_S(shift) | VCFG_RND | VCFG_RB(CIF_RB));
  for (int y = 0; y < oh; y++)
    for (int x = 0; x < ow; x++) {
      int p = y * ow + x;
      epv_lvb(4, 0, (uint32_t)(uintptr_t)bias);
      epv_lvb(5, 16, (uint32_t)(uintptr_t)bias);
      epv_lvb(6, 32, (uint32_t)(uintptr_t)bias);
      epv_lvb(7, 48, (uint32_t)(uintptr_t)bias);
      for (int c = 0; c < selected_cin_real; c++)
        for (int kg = 0; kg < 3; kg++) {
          int aidx = ((p * selected_cin_real + c) * 3 + kg) * 16;
          epv_lvb(0, 0, (uint32_t)(uintptr_t)(joint_act + aidx));
          int widx = (c * 3 + kg) * 16;
          epv_lvb(1, 0, (uint32_t)(uintptr_t)(wp + widx));
          epv_vmac4(4, 0, 1);
          epv_lvb(1, 0, (uint32_t)(uintptr_t)(wp + 3 * selected_cin_real * 16 + widx));
          epv_vmac4(5, 0, 1);
          epv_lvb(1, 0, (uint32_t)(uintptr_t)(wp + 6 * selected_cin_real * 16 + widx));
          epv_vmac4(6, 0, 1);
          epv_lvb(1, 0, (uint32_t)(uintptr_t)(wp + 9 * selected_cin_real * 16 + widx));
          epv_vmac4(7, 0, 1);
        }
      epv_lvb(2, 0, (uint32_t)(uintptr_t)mult);
      EPV_PACK_REQ_STORE(4, out + p * CIF_COUT);
      epv_lvb(2, 16, (uint32_t)(uintptr_t)mult);
      EPV_PACK_REQ_STORE(5, out + p * CIF_COUT + 4);
      epv_lvb(2, 32, (uint32_t)(uintptr_t)mult);
      EPV_PACK_REQ_STORE(6, out + p * CIF_COUT + 8);
      epv_lvb(2, 48, (uint32_t)(uintptr_t)mult);
      EPV_PACK_REQ_STORE(7, out + p * CIF_COUT + 12);
    }
}

static void __attribute__((noinline))
conv_selected(const int8_t *in, int iw, int oh, int ow,
              const int8_t *wg, const int32_t *bias,
              const int32_t *mult, int shift, int8_t *out)
{
#if KERNEL_ARM == ARM_DOT4
  conv_dot4(in, iw, oh, ow, wg, bias, mult, shift, out);
#elif KERNEL_ARM == ARM_DOT8
  conv_dot8(in, iw, oh, ow, wg, bias, mult, shift, out);
#elif KERNEL_ARM == ARM_OCM4
  conv_ocm4(in, iw, oh, ow, wg, bias, mult, shift, out);
#elif KERNEL_ARM == ARM_WS4
  conv_ws4(in, iw, oh, ow, wg, bias, mult, shift, out);
#elif KERNEL_ARM == ARM_BCAST4
  if (selected_cin_real == CIF_NPAD)
    epv_conv_pack4_tiled(in, iw, oh, ow, wg, bias, mult, shift, out,
                         CIF_CIN, CIF_NPAD, CIF_COUT, 0, 4);
  else
    epv_conv_pack4_tiled(in, iw, oh, ow, wg, bias, mult, shift, out,
                         CIF_CIN, CIF_CIN, CIF_COUT, 0, 4);
#elif KERNEL_ARM == ARM_BCAST8
  if (selected_cin_real == CIF_NPAD)
    epv_conv_pack8_tiled(in, iw, oh, ow, wg, bias, mult, shift, out,
                         CIF_CIN, CIF_NPAD, CIF_COUT, 0, 2);
  else
    epv_conv_pack8_tiled(in, iw, oh, ow, wg, bias, mult, shift, out,
                         CIF_CIN, CIF_CIN, CIF_COUT, 0, 2);
#elif KERNEL_ARM == ARM_BCAST16 || KERNEL_ARM == ARM_TAIL_PROBE
  if (selected_cin_real == CIF_NPAD)
    epv_conv_pack16(in, iw, oh, ow, wg, bias, mult, shift, out,
                     CIF_CIN, CIF_NPAD, CIF_COUT, 0);
  else
    epv_conv_pack16(in, iw, oh, ow, wg, bias, mult, shift, out,
                     CIF_CIN, CIF_CIN, CIF_COUT, 0);
#elif KERNEL_ARM == ARM_BCAST_PAD
  epv_conv_pack16(in, iw, oh, ow, wg, bias, mult, shift, out,
                   CIF_CIN, CIF_CIN, CIF_COUT, 0);
#elif KERNEL_ARM == ARM_JOINT4
  conv_joint4(in, iw, oh, ow, wg, bias, mult, shift, out);
#else
  conv_epv(in, iw, oh, ow, wg, bias, mult, shift, out);
#endif
}

static void net_selected(void)
{
  selected_cin_real = CIF_NPAD;
#if KERNEL_ARM == ARM_BCAST_PAD
  selected_cin_real = CIF_CIN;
#endif
  T_START();
#if KERNEL_ARM == 0
  conv_epv(act0, CIF_W0, CIF_H1, CIF_W1, cif_w1, cif_b1, cif_m1, CIF_S1, l1e);
#else
#if KERNEL_ARM == ARM_BCAST4 || KERNEL_ARM == ARM_BCAST8 || \
    KERNEL_ARM == ARM_BCAST16 || KERNEL_ARM == ARM_BCAST_PAD || \
    KERNEL_ARM == ARM_TAIL_PROBE || KERNEL_ARM == ARM_JOINT4
  conv_selected(act0, CIF_W0, CIF_H1, CIF_W1, w1p, cif_b1, cif_m1, CIF_S1, l1e);
#else
  conv_selected(act0, CIF_W0, CIF_H1, CIF_W1, cif_w1, cif_b1, cif_m1, CIF_S1, l1e);
#endif
#endif
  T_END(epv_cyc_l1, epv_ins_l1);
  selected_cin_real = CIF_CIN;
  T_START();
#if KERNEL_ARM == 0
  conv_epv(l1e, CIF_W1, CIF_H2, CIF_W2, cif_w2, cif_b2, cif_m2, CIF_S2, l2e);
#else
#if KERNEL_ARM == ARM_BCAST4 || KERNEL_ARM == ARM_BCAST8 || \
    KERNEL_ARM == ARM_BCAST16 || KERNEL_ARM == ARM_BCAST_PAD || \
    KERNEL_ARM == ARM_TAIL_PROBE || KERNEL_ARM == ARM_JOINT4
  conv_selected(l1e, CIF_W1, CIF_H2, CIF_W2, w2p, cif_b2, cif_m2, CIF_S2, l2e);
#else
  conv_selected(l1e, CIF_W1, CIF_H2, CIF_W2, cif_w2, cif_b2, cif_m2, CIF_S2, l2e);
#endif
#endif
  T_END(epv_cyc_l2, epv_ins_l2);
  T_START();
  pool_epv(l2e, pfe);
  fc_epv(pfe, lge);
  T_END(epv_cyc_tail, epv_ins_tail);
  cyc_epv = epv_cyc_l1 + epv_cyc_l2 + epv_cyc_tail;
  ins_epv = epv_ins_l1 + epv_ins_l2 + epv_ins_tail;
}

static int bad_bytes(const int8_t *a, const int8_t *b, int n)
{
  int bad = 0;
  for (int i = 0; i < n; i++) bad += a[i] != b[i];
  return bad;
}

#if KERNEL_ARM == ARM_TAIL_PROBE
static int8_t tt_in[3 * 3 * 16] __attribute__((aligned(4)));
static int8_t tt_w[6 * 9 * 16] __attribute__((aligned(4)));
static int8_t tt_wp[8 * 9 * 16] __attribute__((aligned(4)));
static int32_t tt_b[8] __attribute__((aligned(4)));
static int32_t tt_m[8] __attribute__((aligned(4)));
static int8_t tt_ref[6];
EPV_SVB_BUF(tt_epv, 6)

static void tail_probe(void)
{
  uint32_t rng = 0x51a7c0deu;
  for (int s = 0; s < CIF_NSIM; s++) {
    for (unsigned i = 0; i < sizeof tt_in; i++) {
      rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
      tt_in[i] = (int8_t)(rng & 0x3f);
    }
    for (unsigned i = 0; i < sizeof tt_w; i++) {
      rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
      tt_w[i] = (int8_t)((rng & 0x1f) - 16);
    }
    for (int j = 0; j < 8; j++) {
      tt_b[j] = j < 6 ? j - 3 : 0;
      tt_m[j] = j < 6 ? 0x20000000 + j * 17 : 0;
    }
    for (int oc = 0; oc < 6; oc++) {
      int64_t acc = tt_b[oc];
      for (int k = 0; k < 9; k++)
        for (int c = 0; c < 3; c++)
          acc += (int32_t)tt_in[k * 16 + c] * (int32_t)tt_w[oc * 144 + k * 16 + c];
      tt_ref[oc] = relu8(requant(acc, tt_m[oc], 5, CIF_RB));
    }
    epv_pack_conv_weights(tt_wp, tt_w, 6, 8, 9, 16, 3);
    epv_cfg(VCFG_S(5) | VCFG_RND | VCFG_RB(CIF_RB));
    epv_conv_pack4_tail(tt_in, 3, 1, 1, tt_wp, tt_b, tt_m, 5, tt_epv,
                        16, 3, 6, 0, 4);
    epv_conv_pack4_tail(tt_in, 3, 1, 1, tt_wp + 9 * 16, tt_b + 4, tt_m + 4,
                        5, tt_epv, 16, 3, 6, 4, 2);
    tail_probe_mismatch += (uint32_t)bad_bytes(tt_ref, tt_epv, 6);
  }
}
#endif

int main(void)
{
  int pshown = 0;
  epv_puts("KERNEL_OPT begin\n");
  mac_exec = (uint64_t)CIF_NSIM
           * ((uint64_t)L1_N * KPIX + (uint64_t)L2_N * KPIX
              + (uint64_t)CIF_NCLS * CIF_CIN);
  mac_info = (uint64_t)CIF_NSIM
           * ((uint64_t)L1_N * 9 * CIF_NPAD + (uint64_t)L2_N * KPIX
              + (uint64_t)CIF_NCLS * CIF_CIN);

#if KERNEL_ARM == ARM_BCAST4 || KERNEL_ARM == ARM_BCAST8 || \
    KERNEL_ARM == ARM_BCAST16 || KERNEL_ARM == ARM_BCAST_PAD || \
    KERNEL_ARM == ARM_TAIL_PROBE || KERNEL_ARM == ARM_JOINT4
  {
    int real1 = KERNEL_ARM == ARM_BCAST_PAD ? CIF_CIN : CIF_NPAD;
    T_START();
#if KERNEL_ARM == ARM_JOINT4
    joint_pack_weights(w1p, cif_w1, CIF_NPAD);
    joint_pack_weights(w2p, cif_w2, CIF_CIN);
#else
    epv_pack_conv_weights(w1p, cif_w1, CIF_COUT, CIF_COUT, 9, CIF_CIN, real1);
    epv_pack_conv_weights(w2p, cif_w2, CIF_COUT, CIF_COUT, 9, CIF_CIN, CIF_CIN);
#endif
    T_END(pack_cyc, pack_ins);
  }
#endif

  for (int s = 0; s < CIF_NSIM; s++) {
    for (int i = 0; i < ACT0_N; i++)
      act0[i] = cif_img[(long)s * ACT0_N + i];
    net_ref();
    net_selected();
    if (s == 0 && (bad_bytes(l1r, l1e, L1_N) || bad_bytes(l2r, l2e, L2_N))) {
      epv_puts("L1[0..15] ref=");
      for (int j = 0; j < 16; j++) { epv_puti(l1r[j]); epv_puts(","); }
      epv_puts(" epv=");
      for (int j = 0; j < 16; j++) { epv_puti(l1e[j]); epv_puts(","); }
      epv_puts("\nL2[0..15] ref=");
      for (int j = 0; j < 16; j++) { epv_puti(l2r[j]); epv_puts(","); }
      epv_puts(" epv=");
      for (int j = 0; j < 16; j++) { epv_puti(l2e[j]); epv_puts(","); }
      epv_puts("\n");
    }
    mismatch_l1 += (uint32_t)bad_bytes(l1r, l1e, L1_N);
    mismatch_l2 += (uint32_t)bad_bytes(l2r, l2e, L2_N);
    mismatch_pool += (uint32_t)bad_bytes(pfr, pfe, CIF_CIN);
    for (int j = 0; j < CIF_NCLS; j++) mismatch_logits += lgr[j] != lge[j];
    for (int i = 0; i < L1_N; i++) {
      py_bytes_l1 += l1r[i] != cif_ref_l1[s][i];
      py_opt_l1 += l1e[i] != cif_ref_l1[s][i];
    }
    for (int i = 0; i < L2_N; i++) {
      py_bytes_l2 += l2r[i] != cif_ref_l2[s][i];
      py_opt_l2 += l2e[i] != cif_ref_l2[s][i];
    }
    for (int i = 0; i < CIF_CIN; i++) {
      py_bytes_pool += pfr[i] != cif_ref_pool[s][i];
      py_opt_pool += pfe[i] != cif_ref_pool[s][i];
    }
    for (int j = 0; j < CIF_NCLS; j++) {
      py_bytes_logits += lgr[j] != cif_ref_logits[s][j];
      py_opt_logits += lge[j] != cif_ref_logits[s][j];
    }
    layer_mismatch = mismatch_l1 + mismatch_l2 + mismatch_pool + mismatch_logits;
    cmp_py("l1", bytesum(l1r, L1_N), cif_exp_l1[s], &pshown);
    cmp_py("l2", bytesum(l2r, L2_N), cif_exp_l2[s], &pshown);
    cmp_py("pool", bytesum(pfr, CIF_CIN), cif_exp_pool[s], &pshown);
    cmp_py("logitsum", bytesum(lgr, CIF_NCLS), cif_exp_lgsum[s], &pshown);
    for (int j = 0; j < CIF_NCLS; j++)
      if (lgr[j] != cif_expect_logits[s * CIF_NCLS + j]) py_logit_mismatch++;
    {
      int ar = argmax8(lgr, CIF_NCLS), ae = argmax8(lge, CIF_NCLS);
      int ap = cif_exp_argmax[s];
      if (ar == ap) argmax_ref_py++;
      if (ar == ae) argmax_ref_epv++;
      if (ar == (int)cif_lbl[s]) top1_ref++;
      if (ae == (int)cif_lbl[s]) top1_epv++;
    }
  }

#if KERNEL_ARM == ARM_TAIL_PROBE
  tail_probe();
#endif

  epv_puts("ARM_ID "); epv_putu(KERNEL_ARM);
  epv_puts("\nARM_NAME "); epv_puts(ARM_NAME);
  epv_puts("\nNSAMP "); epv_putu(CIF_NSIM);
  epv_puts("\nMACS_EXEC "); epv_putu64(mac_exec);
  epv_puts("\nMACS_INFO "); epv_putu64(mac_info);
  epv_puts("\nREF_CYC "); epv_putu64(cyc_ref);
  epv_puts("\nEPV_CYC "); epv_putu64(cyc_epv);
  epv_puts("\nREF_INST "); epv_putu64(ins_ref);
  epv_puts("\nEPV_INST "); epv_putu64(ins_epv);
  epv_puts("\nEPV_CYC_L1 "); epv_putu64(epv_cyc_l1);
  epv_puts("\nEPV_CYC_L2 "); epv_putu64(epv_cyc_l2);
  epv_puts("\nEPV_CYC_TAIL "); epv_putu64(epv_cyc_tail);
  epv_puts("\nPACK_CYC "); epv_putu64(pack_cyc);
  epv_puts("\nPACK_INST "); epv_putu64(pack_ins);
  epv_puts("\nSPEEDUP_X1000 ");
  epv_putu((uint32_t)(cyc_epv ? (cyc_ref * 1000ull) / cyc_epv : 0));
  epv_puts("\nCYC_PER_MAC_EXEC_EPV_X100 ");
  epv_putu((uint32_t)((cyc_epv * 100ull) / mac_exec));
  epv_puts("\nTOP1_REF "); epv_putu(top1_ref);
  epv_puts("\nTOP1_EPV "); epv_putu(top1_epv);
  epv_puts("\nARGMAX_REF_VS_PY "); epv_putu(argmax_ref_py);
  epv_puts("\nARGMAX_REF_VS_EPV "); epv_putu(argmax_ref_epv);
  epv_puts("\nL1_MISMATCH "); epv_putu(mismatch_l1);
  epv_puts("\nL2_MISMATCH "); epv_putu(mismatch_l2);
  epv_puts("\nPOOL_MISMATCH "); epv_putu(mismatch_pool);
  epv_puts("\nLOGIT_MISMATCH "); epv_putu(mismatch_logits);
  epv_puts("\nPY_L1_BYTE_MISMATCH "); epv_putu(py_bytes_l1);
  epv_puts("\nPY_L2_BYTE_MISMATCH "); epv_putu(py_bytes_l2);
  epv_puts("\nPY_POOL_BYTE_MISMATCH "); epv_putu(py_bytes_pool);
  epv_puts("\nPY_LOGIT_BYTE_MISMATCH "); epv_putu(py_bytes_logits);
  epv_puts("\nPY_OPT_L1_BYTE_MISMATCH "); epv_putu(py_opt_l1);
  epv_puts("\nPY_OPT_L2_BYTE_MISMATCH "); epv_putu(py_opt_l2);
  epv_puts("\nPY_OPT_POOL_BYTE_MISMATCH "); epv_putu(py_opt_pool);
  epv_puts("\nPY_OPT_LOGIT_BYTE_MISMATCH "); epv_putu(py_opt_logits);
  epv_puts("\nLAYER_MISMATCH "); epv_putu(layer_mismatch);
  epv_puts("\nPY_LAYER_MISMATCH "); epv_putu(py_layer_mismatch);
  epv_puts("\nPY_LOGIT_MISMATCH "); epv_putu(py_logit_mismatch);
  epv_puts("\nTAIL_PROBE_MISMATCH "); epv_putu(tail_probe_mismatch);
  epv_puts("\nKERNEL_OPT_DONE\n");

  if (layer_mismatch || py_layer_mismatch || py_logit_mismatch || tail_probe_mismatch ||
      py_bytes_l1 || py_bytes_l2 || py_bytes_pool || py_bytes_logits ||
      py_opt_l1 || py_opt_l2 || py_opt_pool || py_opt_logits)
    epv_exit(100 + (int)((layer_mismatch + py_layer_mismatch
                          + py_logit_mismatch + tail_probe_mismatch
                          + py_bytes_l1 + py_bytes_l2 + py_bytes_pool + py_bytes_logits
                          + py_opt_l1 + py_opt_l2 + py_opt_pool + py_opt_logits) % 150u));
  epv_exit(0);
  return 0;
}
