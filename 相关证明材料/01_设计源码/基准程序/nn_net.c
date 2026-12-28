/* nn_net.c -- 合成三层 INT8 网络（两次卷积、池化、全连接）：标量 C 与 EPV 逐层逐字节比对。 */
#include "epv32_hw.h"

#define CIN    16
#define COUT   16
#define H0      6
#define W0      6
#define H1      4
#define W1      4
#define H2      2
#define W2      2
#define NCLS    4
#define NSAMP   3

#define ACT0  (H0 * W0 * CIN)
#define ACT1  (H1 * W1 * COUT)
#define ACT2  (H2 * W2 * COUT)

static int8_t  act0[ACT0] __attribute__((aligned(4)));

EPV_SVB_BUF(l1_ref, ACT1) EPV_SVB_BUF(l1_epv, ACT1)
EPV_SVB_BUF(l2_ref, ACT2) EPV_SVB_BUF(l2_epv, ACT2)
EPV_SVB_BUF(pl_ref, CIN)  EPV_SVB_BUF(pl_epv, CIN)
static int32_t lg_wid[NCLS];

static int8_t  w1[COUT][9 * CIN];
static int8_t  w2[COUT][9 * CIN];
static int8_t  wf[NCLS][CIN];
static int32_t b1[COUT], b2[COUT], bf[NCLS];
static int32_t m1[COUT], m2[COUT], mf[NCLS];
static int     s1, s2, sf;
static int8_t  zp;

static uint32_t layer_mismatch, logit_mismatch, max_abs_dev, argmax_agree;
static uint64_t cyc_ref, cyc_epv, cyc_wid, ins_ref, ins_epv, ins_wid;

static uint64_t rc_l1, rc_l2, rc_tl, ec_l1, ec_l2, ec_tl;
static uint32_t mac_total;

static uint64_t c0, c1, i0, i1;
#define T_START()  do { c0 = epv_rd_cycle(); i0 = epv_rd_instret(); } while (0)
#define T_END(dstc, dsti) do { c1 = epv_rd_cycle(); i1 = epv_rd_instret(); \
                               dstc += c1 - c0; dsti += i1 - i0; } while (0)

static int8_t requant(int64_t acc, int32_t m, int s, int8_t rb)
{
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

static int64_t requant_wide(int64_t acc, int32_t m, int s)
{
  int64_t t = ((acc * (int64_t)m) + ((int64_t)1 << 30)) >> 31;
  if (s > 0) t += ((int64_t)1 << (s - 1));
  t >>= s;
  return t;
}

static int8_t relu8(int8_t v) { return v < 0 ? 0 : v; }
static int8_t sat8(int64_t v) { return (int8_t)(v > 127 ? 127 : (v < -128 ? -128 : v)); }

static void conv_ref_layer(const int8_t *in, int iw, const int8_t (*wg)[9 * CIN],
                           const int32_t *bias, const int32_t *mult, int shift,
                           int oh, int ow, int8_t *out)
{
  for (int y = 0; y < oh; y++)
    for (int x = 0; x < ow; x++)
      for (int oc = 0; oc < COUT; oc++) {
        int64_t acc = bias[oc];
        for (int k = 0; k < 9; k++) {
          const int8_t *a = in + ((y + k / 3) * iw + (x + k % 3)) * CIN;
          const int8_t *w = &wg[oc][k * CIN];
          for (int c = 0; c < CIN; c++) acc += (int32_t)a[c] * (int32_t)w[c];
        }
        out[(y * ow + x) * COUT + oc] = relu8(requant(acc, mult[oc], shift, zp));
      }
}

static void net_baseline(const int8_t *x, int8_t *logits)
{
  T_START(); conv_ref_layer(x, W0, w1, b1, m1, s1, H1, W1, l1_ref);
  T_END(rc_l1, ins_ref);
  T_START(); conv_ref_layer(l1_ref, W1, w2, b2, m2, s2, H2, W2, l2_ref);
  T_END(rc_l2, ins_ref);
  T_START();
  for (int c = 0; c < CIN; c++) {
    int8_t a = l2_ref[0 * CIN + c], b = l2_ref[1 * CIN + c];
    int8_t d = l2_ref[2 * CIN + c], e = l2_ref[3 * CIN + c];
    int8_t m01 = a > b ? a : b, m23 = d > e ? d : e;
    int8_t m = m01 > m23 ? m01 : m23;
    pl_ref[c] = m < 0 ? 0 : m;
  }
  for (int j = 0; j < NCLS; j++) {
    int64_t acc = bf[j];
    for (int c = 0; c < CIN; c++) acc += (int32_t)pl_ref[c] * (int32_t)wf[j][c];
    logits[j] = requant(acc, mf[j], sf, zp);
  }
  T_END(rc_tl, ins_ref);
}

static void net_wide(const int8_t *x, int32_t *logits)
{
  static int64_t a1[ACT1], a2[ACT2], ap[CIN];
  for (int y = 0; y < H1; y++)
    for (int cx = 0; cx < W1; cx++)
      for (int oc = 0; oc < COUT; oc++) {
        int64_t acc = b1[oc];
        for (int k = 0; k < 9; k++) {
          const int8_t *a = x + ((y + k / 3) * W0 + (cx + k % 3)) * CIN;
          const int8_t *w = &w1[oc][k * CIN];
          for (int c = 0; c < CIN; c++) acc += (int32_t)a[c] * (int32_t)w[c];
        }
        int64_t q = requant_wide(acc, m1[oc], s1);
        a1[(y * W1 + cx) * COUT + oc] = q < 0 ? 0 : q;
      }
  for (int y = 0; y < H2; y++)
    for (int cx = 0; cx < W2; cx++)
      for (int oc = 0; oc < COUT; oc++) {
        int64_t acc = b2[oc];
        for (int k = 0; k < 9; k++) {
          const int64_t *a = &a1[((y + k / 3) * W1 + (cx + k % 3)) * COUT];
          const int8_t  *w = &w2[oc][k * CIN];
          for (int c = 0; c < CIN; c++) acc += a[c] * (int64_t)w[c];
        }
        int64_t q = requant_wide(acc, m2[oc], s2);
        a2[(y * W2 + cx) * COUT + oc] = q < 0 ? 0 : q;
      }
  for (int c = 0; c < CIN; c++) {
    int64_t m = a2[0 * CIN + c];
    if (a2[1 * CIN + c] > m) m = a2[1 * CIN + c];
    if (a2[2 * CIN + c] > m) m = a2[2 * CIN + c];
    if (a2[3 * CIN + c] > m) m = a2[3 * CIN + c];
    ap[c] = m;
  }
  for (int j = 0; j < NCLS; j++) {
    int64_t acc = bf[j];
    for (int c = 0; c < CIN; c++) acc += ap[c] * (int64_t)wf[j][c];
    logits[j] = (int32_t)requant_wide(acc, mf[j], sf);

  }
}

static int32_t acc_stage[4]  __attribute__((aligned(4)));
static int32_t mult_stage[4] __attribute__((aligned(4)));

#define DOT_K(oc)                                                          \
  do {                                                                     \
    epv_lvb(1, (uint32_t)k * CIN, (uint32_t)(uintptr_t)&wg[oc][0]);         \
    { int32_t r_ = 0;                                                       \

                          \
      register int32_t rv asm("t0");                                        \
      __asm__ volatile(".insn r 0x2B, 0, 1, %0, x0, x1" : "=r"(rv));         \
      r_ = rv;                                                              \
      acc[oc] += r_; }                                                      \
  } while (0)

static void conv_epv_layer(const int8_t *in, int iw, const int8_t (*wg)[9 * CIN],
                           const int32_t *bias, const int32_t *mult, int shift,
                           int oh, int ow, int8_t *out)
{
  epv_cfg(VCFG_S(shift) | VCFG_RND | VCFG_RB(zp));
  for (int y = 0; y < oh; y++)
    for (int x = 0; x < ow; x++) {
      int32_t acc[COUT];
      const int8_t *base = in + (y * iw + x) * CIN;
      for (int oc = 0; oc < COUT; oc++) acc[oc] = bias[oc];
      for (int k = 0; k < 9; k++) {
        epv_lvb(0, (uint32_t)(((k / 3) * iw + (k % 3)) * CIN),
                (uint32_t)(uintptr_t)base);
        DOT_K(0);  DOT_K(1);  DOT_K(2);  DOT_K(3);
        DOT_K(4);  DOT_K(5);  DOT_K(6);  DOT_K(7);
        DOT_K(8);  DOT_K(9);  DOT_K(10); DOT_K(11);
        DOT_K(12); DOT_K(13); DOT_K(14); DOT_K(15);
      }
      for (int g = 0; g < COUT / 4; g++) {
        acc_stage[0] = acc[g * 4];     mult_stage[0] = mult[g * 4];
        acc_stage[1] = acc[g * 4 + 1]; mult_stage[1] = mult[g * 4 + 1];
        acc_stage[2] = acc[g * 4 + 2]; mult_stage[2] = mult[g * 4 + 2];
        acc_stage[3] = acc[g * 4 + 3]; mult_stage[3] = mult[g * 4 + 3];
        epv_lvb(5, 0, (uint32_t)(uintptr_t)acc_stage);
        epv_lvb(6, 0, (uint32_t)(uintptr_t)mult_stage);
        epv_vreq4(7, 5, 6);

        epv_vrelu8(7, 7);
        epv_svb(7, 0,
                (uint32_t)(uintptr_t)(out + ((y * ow + x) * COUT + g * 4)));
      }
    }
}

static void net_epv(const int8_t *x, int8_t *logits)
{
  T_START(); conv_epv_layer(x, W0, w1, b1, m1, s1, H1, W1, l1_epv);
  T_END(ec_l1, ins_epv);
  T_START(); conv_epv_layer(l1_epv, W1, w2, b2, m2, s2, H2, W2, l2_epv);
  T_END(ec_l2, ins_epv);
  T_START();

  epv_lvb(0, 0, (uint32_t)(uintptr_t)&l2_epv[0 * CIN]);
  epv_lvb(1, 0, (uint32_t)(uintptr_t)&l2_epv[1 * CIN]);
  epv_lvb(2, 0, (uint32_t)(uintptr_t)&l2_epv[2 * CIN]);
  epv_lvb(3, 0, (uint32_t)(uintptr_t)&l2_epv[3 * CIN]);
  epv_vmax8(4, 0, 1);
  epv_vmax8(5, 2, 3);
  epv_vmax8(6, 4, 5);
  epv_svb(6, 0, (uint32_t)(uintptr_t)pl_epv);

  epv_lvb(0, 0, (uint32_t)(uintptr_t)pl_epv);
  for (int j = 0; j < NCLS; j++) {
    epv_lvb(1, 0, (uint32_t)(uintptr_t)wf[j]);
    {
      register int32_t rv asm("t0");
      __asm__ volatile(".insn r 0x2B, 0, 1, %0, x0, x1" : "=r"(rv));
      acc_stage[j] = rv + bf[j];
    }
    mult_stage[j] = mf[j];
  }
  epv_cfg(VCFG_S(sf) | VCFG_RND | VCFG_RB(zp));
  epv_lvb(5, 0, (uint32_t)(uintptr_t)acc_stage);
  epv_lvb(6, 0, (uint32_t)(uintptr_t)mult_stage);
  epv_vreq4(7, 5, 6);
  epv_svb(7, 0, (uint32_t)(uintptr_t)logits);
  T_END(ec_tl, ins_epv);
}

static void cmp_layer(const char *tag, const int8_t *a, const int8_t *b, int n)
{
  int bad = 0, shown = 0;
  for (int i = 0; i < n; i++) if (a[i] != b[i]) {
    bad++;

    if (shown < 6) {
      epv_puts("   @"); epv_putu((uint32_t)i);
      epv_puts(" ref="); epv_puti(a[i]);
      epv_puts(" epv="); epv_puti(b[i]); epv_puts("\n");
      shown++;
    }
  }
  if (bad) {
    epv_puts("LAYER-MISMATCH "); epv_puts(tag);
    epv_puts(" n="); epv_putu((uint32_t)bad); epv_puts("\n");
  }
  layer_mismatch += (uint32_t)bad;
}

static int argmax8(const int8_t *v)
{
  int best = 0;
  for (int i = 1; i < NCLS; i++) if (v[i] > v[best]) best = i;
  return best;
}
static int argmax32(const int32_t *v)
{
  int best = 0;
  for (int i = 1; i < NCLS; i++) if (v[i] > v[best]) best = i;
  return best;
}

static uint32_t lfsr;
static int8_t rnd8(void)
{
  lfsr ^= lfsr << 13; lfsr ^= lfsr >> 17; lfsr ^= lfsr << 5;
  return (int8_t)(lfsr & 0xFF);
}

static int8_t rndq(void)
{
  rnd8();
  return (int8_t)((lfsr % 81u) - 40u);
}

static void fill_weights(void)
{
  lfsr = 0x0BADC0DEu;
  for (unsigned i = 0; i < sizeof w1; i++) ((int8_t *)w1)[i] = rndq();
  for (unsigned i = 0; i < sizeof w2; i++) ((int8_t *)w2)[i] = rndq();
  for (unsigned i = 0; i < sizeof wf; i++) ((int8_t *)wf)[i] = rndq();
  for (int i = 0; i < COUT; i++) {
    b1[i] = (int32_t)rndq() >> 1;
    b2[i] = (int32_t)rndq() >> 1;

    m1[i] = ((i & 1) ? 0x20000000 : -0x30000000) + (i & 2);
    m2[i] = ((i & 2) ? 0x40000000 : -0x20000000) + (i & 1);
  }
  for (int i = 0; i < NCLS; i++) {
    bf[i] = (int32_t)rndq() >> 1;
    mf[i] = (i & 1) ? 0x40000000 : 0x30000000;
  }
  s1 = 6; s2 = 5; sf = 3; zp = 2;
}

int main(void)
{

  int8_t lr[NCLS];
  EPV_SVB_BUF(le, NCLS)

  fill_weights();
  mac_total = (uint32_t)(H1 * W1 * COUT * 9 * CIN
               + H2 * W2 * COUT * 9 * CIN
               + NCLS * CIN);
  epv_puts("NN_NET begin\n");

  for (int s = 0; s < NSAMP; s++) {
    lfsr = 0x12340000u + (uint32_t)s * 7919u;
    for (int i = 0; i < ACT0; i++) act0[i] = rndq();

    net_baseline(act0, lr);
    net_epv(act0, le);
    T_START(); net_wide(act0, lg_wid); T_END(cyc_wid, ins_wid);

    cmp_layer("l1", l1_ref, l1_epv, ACT1);
    cmp_layer("l2", l2_ref, l2_epv, ACT2);
    cmp_layer("pool", pl_ref, pl_epv, CIN);
    for (int j = 0; j < NCLS; j++)
      if (lr[j] != le[j]) { logit_mismatch++; }
    for (int j = 0; j < NCLS; j++) {
      int64_t d = (int64_t)lr[j] - (int64_t)lg_wid[j];
      if (d < 0) d = -d;
      if (d > (int64_t)(1u << 31)) d = (int64_t)(1u << 31);
      if ((uint32_t)d > max_abs_dev) max_abs_dev = (uint32_t)d;
    }
    {
      int a = argmax8(lr), b = argmax8(le), w = argmax32(lg_wid);
      epv_puts("S "); epv_putu((uint32_t)s);
      epv_puts(" ref="); epv_puti(a);
      epv_puts(" epv="); epv_puti(b);
      epv_puts(" wide="); epv_puti(w); epv_puts("\n");
      if (a == b && a == w) argmax_agree++;
    }
  }

  cyc_ref = rc_l1 + rc_l2 + rc_tl;
  cyc_epv = ec_l1 + ec_l2 + ec_tl;

  (void)sat8;
  epv_puts("NET_MACS ");             epv_putu(mac_total);
  epv_puts("\nNSAMP ");              epv_putu(NSAMP);
  epv_puts("\nREF_CYC ");            epv_putu64(cyc_ref);
  epv_puts("\nEPV_CYC ");            epv_putu64(cyc_epv);
  epv_puts("\nWIDE_CYC ");           epv_putu64(cyc_wid);
  epv_puts("\nREF_INST ");           epv_putu64(ins_ref);
  epv_puts("\nEPV_INST ");           epv_putu64(ins_epv);
  epv_puts("\nSPEEDUP_X1000 ");
  epv_putu((uint32_t)(cyc_epv ? (cyc_ref * 1000ull) / cyc_epv : 0));
  epv_puts("\nCYC_PER_MAC_REF_X100 ");
  epv_putu((uint32_t)((cyc_ref * 100ull) / ((uint64_t)mac_total * NSAMP)));
  epv_puts("\nCYC_PER_MAC_EPV_X100 ");
  epv_putu((uint32_t)((cyc_epv * 100ull) / ((uint64_t)mac_total * NSAMP)));
  epv_puts("\nLAYER_MISMATCH ");     epv_putu(layer_mismatch);
  epv_puts("\nLOGIT_MISMATCH ");     epv_putu(logit_mismatch);
  epv_puts("\nARGMAX_AGREE ");       epv_putu(argmax_agree);
  epv_puts("\nMAX_ABS_DEV ");        epv_putu(max_abs_dev);
  epv_puts("\nREF_CYC_L1 ");         epv_putu64(rc_l1);
  epv_puts("\nREF_CYC_L2 ");         epv_putu64(rc_l2);
  epv_puts("\nREF_CYC_TAIL ");       epv_putu64(rc_tl);
  epv_puts("\nEPV_CYC_L1 ");         epv_putu64(ec_l1);
  epv_puts("\nEPV_CYC_L2 ");         epv_putu64(ec_l2);
  epv_puts("\nEPV_CYC_TAIL ");       epv_putu64(ec_tl);
  epv_puts("\nNN_NET_DONE\n");

  if (layer_mismatch || logit_mismatch)
    epv_exit(100 + (int)((layer_mismatch + logit_mismatch) % 150u));

  epv_exit(0);
  return 0;
}
