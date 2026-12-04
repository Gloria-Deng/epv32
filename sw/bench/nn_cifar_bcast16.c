/* Compare the first CIFAR-10 convolution using the pack16 broadcast kernel. */
#define main cifar_control_main
#define net_epv net_epv_control
#include "nn_cifar.c"
#undef net_epv
#undef main
#include "epv_conv_kernel.h"

static int8_t w1p[4 * 9 * 1 * 16] __attribute__((aligned(4)));
static uint64_t pack_cycles;

static void net_bcast16(void)
{
  T_START();
  epv_conv_pack16(act0, CIF_W0, CIF_H1, CIF_W1, w1p, cif_b1, cif_m1,
                  CIF_S1, l1e, CIF_CIN, CIF_NPAD, CIF_COUT, 0);
  T_END(cyc_epv, ins_epv);
  T_START();
  conv_epv(l1e, CIF_W1, CIF_H2, CIF_W2, cif_w2, cif_b2, cif_m2, CIF_S2, l2e);
  T_END(cyc_epv, ins_epv);
  T_START();
  pool_epv(l2e, pfe);
  fc_epv(pfe, lge);
  T_END(cyc_epv, ins_epv);
}

int main(void)
{
  int pshown = 0;
  uint64_t p0 = epv_rd_cycle();
  epv_pack_conv_weights(w1p, cif_w1, CIF_COUT, CIF_COUT, 9, CIF_CIN, CIF_NPAD);
  pack_cycles = epv_rd_cycle() - p0;

  epv_puts("CIF_NET begin\nKERNEL vmac_bcast16\n");
  mac_exec = (uint64_t)CIF_NSIM
           * ((uint64_t)L1_N * KPIX + (uint64_t)L2_N * KPIX
              + (uint64_t)CIF_NCLS * CIF_CIN);
  mac_info = (uint64_t)CIF_NSIM
           * ((uint64_t)L1_N * 9 * CIF_NPAD + (uint64_t)L2_N * KPIX
              + (uint64_t)CIF_NCLS * CIF_CIN);

  for (int s = 0; s < CIF_NSIM; s++) {
    for (int i = 0; i < ACT0_N; i++)
      act0[i] = cif_img[(long)s * ACT0_N + i];
    net_ref();
    net_bcast16();
    cmp_layer("l1", l1r, l1e, L1_N);
    cmp_layer("l2", l2r, l2e, L2_N);
    cmp_layer("pool", pfr, pfe, CIF_CIN);
    for (int j = 0; j < CIF_NCLS; j++)
      if (lgr[j] != lge[j]) layer_mismatch++;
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

  epv_puts("NSAMP ");            epv_putu(CIF_NSIM);
  epv_puts("\nMACS_EXEC ");      epv_putu64(mac_exec);
  epv_puts("\nMACS_INFO ");      epv_putu64(mac_info);
  epv_puts("\nREF_CYC ");        epv_putu64(cyc_ref);
  epv_puts("\nEPV_CYC ");        epv_putu64(cyc_epv);
  epv_puts("\nREF_INST ");       epv_putu64(ins_ref);
  epv_puts("\nEPV_INST ");       epv_putu64(ins_epv);
  epv_puts("\nPACK_CYC ");       epv_putu64(pack_cycles);
  epv_puts("\nSPEEDUP_X1000 ");
  epv_putu((uint32_t)(cyc_epv ? (cyc_ref * 1000ull) / cyc_epv : 0));
  epv_puts("\nCYC_PER_MAC_EXEC_REF_X100 ");
  epv_putu((uint32_t)((cyc_ref * 100ull) / mac_exec));
  epv_puts("\nCYC_PER_MAC_EXEC_EPV_X100 ");
  epv_putu((uint32_t)((cyc_epv * 100ull) / mac_exec));
  epv_puts("\nTOP1_REF ");       epv_putu(top1_ref);
  epv_puts("\nTOP1_EPV ");       epv_putu(top1_epv);
  epv_puts("\nARGMAX_REF_VS_PY "); epv_putu(argmax_ref_py);
  epv_puts("\nARGMAX_REF_VS_EPV "); epv_putu(argmax_ref_epv);
  epv_puts("\nLAYER_MISMATCH "); epv_putu(layer_mismatch);
  epv_puts("\nPY_LAYER_MISMATCH "); epv_putu(py_layer_mismatch);
  epv_puts("\nPY_LOGIT_MISMATCH "); epv_putu(py_logit_mismatch);
  epv_puts("\nCIF_NET_DONE\n");

  if (layer_mismatch || py_layer_mismatch || py_logit_mismatch)
    epv_exit(100 + (int)((layer_mismatch + py_layer_mismatch
                          + py_logit_mismatch) % 150u));
  epv_exit(0);
  return 0;
}
