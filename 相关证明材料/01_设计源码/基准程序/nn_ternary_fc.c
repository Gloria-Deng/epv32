/* sw/bench/nn_ternary_fc.c -- EPV.VDOT2T ternary-weight neural layer benchmark */
#include "epv32_hw.h"
#include "nn_ternary_real_weights.h"

#define NSAMP      16
#define KDIM       64
#define NBLK       (KDIM / 16)
#define COUT       12
#define NGRP       (COUT / 4)
#define MACS_TOTAL (NSAMP * KDIM * COUT)

static int8_t   act[NSAMP][KDIM] __attribute__((aligned(16)));

static uint32_t w_tern[NGRP][NBLK][4] __attribute__((aligned(16)));
static int32_t  bias[COUT] __attribute__((aligned(16)));
static int32_t  mult[COUT] __attribute__((aligned(16)));
static int      shift;
static int8_t   zero_point;

EPV_SVB_BUF(out_ref, NSAMP * COUT)
EPV_SVB_BUF(out_epv, NSAMP * COUT)

static int8_t requant_ref(int32_t acc, int32_t m, int s, int rnd, int8_t rb)
{
  int64_t p  = (int64_t)acc * (int64_t)m;
  int64_t hi = (p + ((int64_t)1 << 30)) >> 31;
  int64_t t  = hi + ((rnd && s > 0) ? ((int64_t)1 << (s - 1)) : 0);
  int64_t sh;
  if (s <= 0) sh = t;
  else if (t >= 0) sh = t >> s;
  else sh = -((((-t) >> s) + (((-t) & (((int64_t)1 << s) - 1)) ? 1 : 0)));
  sh += rb;
  if (sh > 127)  return 127;
  if (sh < -128) return -128;
  return (int8_t)sh;
}

static void fc_ternary_ref(void)
{
  for (int s = 0; s < NSAMP; s++) {
    const int8_t *a = act[s];
    for (int g = 0; g < NGRP; g++) {
      int32_t acc0 = bias[g * 4 + 0];
      int32_t acc1 = bias[g * 4 + 1];
      int32_t acc2 = bias[g * 4 + 2];
      int32_t acc3 = bias[g * 4 + 3];
      for (int b = 0; b < NBLK; b++) {
        uint32_t w0 = w_tern[g][b][0];
        uint32_t w1 = w_tern[g][b][1];
        uint32_t w2 = w_tern[g][b][2];
        uint32_t w3 = w_tern[g][b][3];
        const int8_t *ab = a + b * 16;
        for (int i = 0; i < 16; i++) {
          int32_t xv = (int32_t)ab[i];
          uint32_t c0 = (w0 >> (2 * i)) & 3u;
          uint32_t c1 = (w1 >> (2 * i)) & 3u;
          uint32_t c2 = (w2 >> (2 * i)) & 3u;
          uint32_t c3 = (w3 >> (2 * i)) & 3u;
          if (c0 == 0u) acc0 -= xv; else if (c0 == 2u) acc0 += xv;
          if (c1 == 0u) acc1 -= xv; else if (c1 == 2u) acc1 += xv;
          if (c2 == 0u) acc2 -= xv; else if (c2 == 2u) acc2 += xv;
          if (c3 == 0u) acc3 -= xv; else if (c3 == 2u) acc3 += xv;
        }
      }
      int32_t accs[4] = { acc0, acc1, acc2, acc3 };
      for (int k = 0; k < 4; k++) {
        out_ref[s * COUT + g * 4 + k] = requant_ref(accs[k], mult[g * 4 + k], shift, 1, zero_point);
      }
    }
  }
}

static void fc_ternary_vdot2t(void)
{

  epv_lvb(10, 0, (uint32_t)(uintptr_t)&mult[0]);
  epv_lvb(11, 0, (uint32_t)(uintptr_t)&mult[4]);
  epv_lvb(12, 0, (uint32_t)(uintptr_t)&mult[8]);

  for (int s = 0; s < NSAMP; s++) {
    const int8_t *a = act[s];

    epv_lvb(0, 0, (uint32_t)(uintptr_t)&bias[0]);
    epv_lvb(1, 0, (uint32_t)(uintptr_t)&bias[4]);
    epv_lvb(2, 0, (uint32_t)(uintptr_t)&bias[8]);
    for (int b = 0; b < NBLK; b++) {
      epv_lvb(4, (uint32_t)b * 16u, (uint32_t)(uintptr_t)a);
      epv_lvb(5, 0, (uint32_t)(uintptr_t)&w_tern[0][b][0]);
      epv_vdot2t(0, 4, 5);
      epv_lvb(6, 0, (uint32_t)(uintptr_t)&w_tern[1][b][0]);
      epv_vdot2t(1, 4, 6);
      epv_lvb(7, 0, (uint32_t)(uintptr_t)&w_tern[2][b][0]);
      epv_vdot2t(2, 4, 7);
    }
    epv_vreq4(3, 0, 10);
    epv_svb(3, 0, (uint32_t)(uintptr_t)&out_epv[s * COUT + 0]);
    epv_vreq4(3, 1, 11);
    epv_svb(3, 0, (uint32_t)(uintptr_t)&out_epv[s * COUT + 4]);
    epv_vreq4(3, 2, 12);
    epv_svb(3, 0, (uint32_t)(uintptr_t)&out_epv[s * COUT + 8]);
  }
}

static void init_data(void)
{
  for (int s = 0; s < NSAMP; s++)
    for (int i = 0; i < KDIM; i++)
      act[s][i] = real_act[s][i];
  for (int g = 0; g < NGRP; g++)
    for (int b = 0; b < NBLK; b++)
      for (int k = 0; k < 4; k++)
        w_tern[g][b][k] = real_w_tern[g][b][k];
  for (int c = 0; c < COUT; c++) {
    bias[c] = real_bias[c];
    mult[c] = real_mult[c];
  }
  shift = REAL_TERN_SHIFT;
  zero_point = REAL_TERN_ZP;
}

static int argmax_i8(const int8_t *row)
{
  int best = 0;
  for (int c = 1; c < COUT; c++)
    if (row[c] > row[best]) best = c;
  return best;
}

static uint64_t c0, i0, c1, i1, c2, i2;

int main(void)
{
  init_data();
  epv_cfg(VCFG_S(shift) | VCFG_RND | VCFG_RB(zero_point));

  fc_ternary_ref();
  fc_ternary_vdot2t();

  c0 = epv_rd_cycle(); i0 = epv_rd_instret();
  fc_ternary_ref();
  c1 = epv_rd_cycle(); i1 = epv_rd_instret();
  fc_ternary_vdot2t();
  c2 = epv_rd_cycle(); i2 = epv_rd_instret();

  int bad = 0;
  for (int i = 0; i < NSAMP * COUT; i++)
    if (out_ref[i] != out_epv[i]) bad++;

  int exp_bad = 0;
  for (int s = 0; s < NSAMP; s++)
    for (int c = 0; c < COUT; c++)
      if (out_epv[s * COUT + c] != real_exp[s][c]) exp_bad++;

  int top1_ok = 0;
  int correct16 = 0;
  for (int s = 0; s < NSAMP; s++) {
    int p_ref = argmax_i8(&out_ref[s * COUT]);
    int p_epv = argmax_i8(&out_epv[s * COUT]);
    if (p_ref == p_epv) top1_ok++;
    if (p_epv == (int)real_true_labels[s]) correct16++;
  }

  uint64_t ref_cyc = c1 - c0, epv_cyc = c2 - c1;
  uint64_t ref_in  = i1 - i0,  epv_in  = i2 - i1;

  epv_puts("MACS ");             epv_putu((uint32_t)MACS_TOTAL);
  epv_puts("\nTERNARY_WGT_BYTES "); epv_putu((uint32_t)sizeof(w_tern));
  epv_puts("\nINT8_WGT_BYTES ");    epv_putu((uint32_t)(COUT * KDIM));
  epv_puts("\nREF_CYC ");         epv_putu64(ref_cyc);
  epv_puts("\nREF_INST ");        epv_putu64(ref_in);
  epv_puts("\nEPV_CYC ");         epv_putu64(epv_cyc);
  epv_puts("\nEPV_INST ");        epv_putu64(epv_in);
  epv_puts("\nSPEEDUP_X1000 ");   epv_putu((uint32_t)(epv_cyc ? (ref_cyc * 1000ull) / epv_cyc : 0));
  epv_puts("\nCYC_PER_MAC_REF_X100 "); epv_putu((uint32_t)((ref_cyc * 100ull) / MACS_TOTAL));
  epv_puts("\nCYC_PER_MAC_EPV_X100 "); epv_putu((uint32_t)((epv_cyc * 100ull) / MACS_TOTAL));
  epv_puts("\nMISMATCH ");        epv_putu((uint32_t)bad);
  epv_puts("\nEXP_MISMATCH ");    epv_putu((uint32_t)exp_bad);
  epv_puts("\nTOP1_AGREE ");      epv_putu((uint32_t)top1_ok);
  epv_puts("\nCORRECT_OF_16 ");   epv_putu((uint32_t)correct16);
  epv_puts("\nSAMPLE0_LOGITS");
  for (int c = 0; c < 10; c++) {
    epv_putc(' ');
    epv_puti((int32_t)out_epv[c]);
  }
  epv_puts("\n");

  if (bad || exp_bad || top1_ok != NSAMP) epv_exit(100 + bad + exp_bad);
  epv_exit(0);
  return 0;
}
