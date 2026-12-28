/* Generated EPV-AutoTile four-way CIFAR comparison. */
#include "epv32_hw.h"
#define main cifar_hand_main
#include "../../../../sw/bench/nn_cifar.c"
#undef main
#include "autotile_cifar10_int8.c"
#include "autotile_cifar10_int8_expected.h"

static uint32_t m_scalar_epv, m_auto_scalar, m_auto_epv;
static uint32_t m_py_scalar, m_py_auto, m_py_epv, m_py_layers;
static uint64_t auto_cyc, auto_inst;
static uint64_t ac0, ac1, ai0, ai1;

static int cmp_pair(const char *tag, const int8_t *a, const int8_t *b, int n)
{
  int bad = 0, shown = 0;
  for (int i = 0; i < n; ++i) if (a[i] != b[i]) {
    ++bad;
    if (shown++ < 3) {
      epv_puts("AT_MISMATCH "); epv_puts(tag); epv_puts(" i="); epv_putu((uint32_t)i);
      epv_puts(" a="); epv_puti(a[i]); epv_puts(" b="); epv_puti(b[i]); epv_puts("\n");
    }
  }
  return bad;
}

int main(void)
{
  int8_t auto_logits[10];
  epv_puts("AUTOTILE_CIFAR_BEGIN\n");
  for (int s = 0; s < CIF_NSIM; ++s) {
    for (int i = 0; i < ACT0_N; ++i) act0[i] = cif_img[(long)s * ACT0_N + i];
    net_ref();
    net_epv();
    ac0 = epv_rd_cycle(); ai0 = epv_rd_instret();
    at_cifar10_int8_forward(cif_img + (long)s * ACT0_N, auto_logits);
    ac1 = epv_rd_cycle(); ai1 = epv_rd_instret();
    auto_cyc += ac1 - ac0; auto_inst += ai1 - ai0;

    m_scalar_epv += cmp_pair("scalar-epv-l1", l1r, l1e, L1_N);
    m_scalar_epv += cmp_pair("scalar-epv-l2", l2r, l2e, L2_N);
    m_scalar_epv += cmp_pair("scalar-epv-pool", pfr, pfe, CIF_CIN);
    m_scalar_epv += cmp_pair("scalar-epv-logits", lgr, lge, CIF_NCLS);
    m_auto_scalar += cmp_pair("auto-scalar-l1", at_cifar10_int8_l1, l1r, 576);
    m_auto_scalar += cmp_pair("auto-scalar-l2", at_cifar10_int8_l2, l2r, 256);
    m_auto_scalar += cmp_pair("auto-scalar-pool", at_cifar10_int8_pool, pfr, 16);
    m_auto_scalar += cmp_pair("auto-scalar-logits", auto_logits, lgr, 10);
    m_auto_epv += cmp_pair("auto-epv-l1", at_cifar10_int8_l1, l1e, 576);
    m_auto_epv += cmp_pair("auto-epv-l2", at_cifar10_int8_l2, l2e, 256);
    m_auto_epv += cmp_pair("auto-epv-pool", at_cifar10_int8_pool, pfe, 16);
    m_auto_epv += cmp_pair("auto-epv-logits", auto_logits, lge, 10);

    m_py_scalar += cmp_pair("py-scalar-l1", at_cifar10_int8_py_l1 + (long)s * 576, l1r, 576);
    m_py_scalar += cmp_pair("py-scalar-l2", at_cifar10_int8_py_l2 + (long)s * 256, l2r, 256);
    m_py_scalar += cmp_pair("py-scalar-pool", at_cifar10_int8_py_pool + (long)s * 16, pfr, 16);
    m_py_scalar += cmp_pair("py-scalar-logits", at_cifar10_int8_py_logits + (long)s * 10, lgr, 10);
    m_py_auto += cmp_pair("py-auto-l1", at_cifar10_int8_py_l1 + (long)s * 576, at_cifar10_int8_l1, 576);
    m_py_auto += cmp_pair("py-auto-l2", at_cifar10_int8_py_l2 + (long)s * 256, at_cifar10_int8_l2, 256);
    m_py_auto += cmp_pair("py-auto-pool", at_cifar10_int8_py_pool + (long)s * 16, at_cifar10_int8_pool, 16);
    m_py_auto += cmp_pair("py-auto-logits", at_cifar10_int8_py_logits + (long)s * 10, auto_logits, 10);
    m_py_epv += cmp_pair("py-epv-l1", at_cifar10_int8_py_l1 + (long)s * 576, l1e, 576);
    m_py_epv += cmp_pair("py-epv-l2", at_cifar10_int8_py_l2 + (long)s * 256, l2e, 256);
    m_py_epv += cmp_pair("py-epv-pool", at_cifar10_int8_py_pool + (long)s * 16, pfe, 16);
    m_py_epv += cmp_pair("py-epv-logits", at_cifar10_int8_py_logits + (long)s * 10, lge, 10);
    m_py_layers += cmp_pair("py-layer-bytes", at_cifar10_int8_py_l1 + (long)s * 576, l1r, 576);
  }
  epv_puts("NSAMP "); epv_putu(CIF_NSIM);
  epv_puts("\nREF_CYC "); epv_putu64(cyc_ref);
  epv_puts("\nEPV_CYC "); epv_putu64(cyc_epv);
  epv_puts("\nAUTO_CYC "); epv_putu64(auto_cyc);
  epv_puts("\nREF_INST "); epv_putu64(ins_ref);
  epv_puts("\nEPV_INST "); epv_putu64(ins_epv);
  epv_puts("\nAUTO_INST "); epv_putu64(auto_inst);
  epv_puts("\nMISMATCH_SCALAR_EPV "); epv_putu(m_scalar_epv);
  epv_puts("\nMISMATCH_AUTO_SCALAR "); epv_putu(m_auto_scalar);
  epv_puts("\nMISMATCH_AUTO_EPV "); epv_putu(m_auto_epv);
  epv_puts("\nMISMATCH_PY_SCALAR "); epv_putu(m_py_scalar);
  epv_puts("\nMISMATCH_PY_AUTO "); epv_putu(m_py_auto);
  epv_puts("\nMISMATCH_PY_EPV "); epv_putu(m_py_epv);
  epv_puts("\nPY_LAYER_MISMATCH "); epv_putu(m_py_layers);
  epv_puts("\nAUTOTILE_CIFAR_DONE\n");
  if (m_scalar_epv || m_auto_scalar || m_auto_epv || m_py_scalar || m_py_auto || m_py_epv || m_py_layers)
    epv_exit(101);
  epv_exit(0);
  return 0;
}
