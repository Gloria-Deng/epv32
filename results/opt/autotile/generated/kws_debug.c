/* Generated KWS callable-interface smoke bench. */
#include "epv32_hw.h"
#include "autotile_kws_smoke.c"
#include "autotile_kws_smoke_expected.h"
static uint32_t mismatches;
static uint64_t run_cyc, run_inst;

static int cmp_pair(const char *tag, const int8_t *a, const int8_t *b, int n)
{
  int bad = 0;
  for (int i = 0; i < n; ++i) if (a[i] != b[i]) {
    if (bad < 3) {
      epv_puts("KWS_MISMATCH "); epv_puts(tag); epv_puts(" i="); epv_putu((uint32_t)i);
      epv_puts(" py="); epv_puti(a[i]); epv_puts(" epv="); epv_puti(b[i]); epv_puts("\n");
    }
    ++bad;
  }
  return bad;
}

int main(void)
{
  int8_t output[3];
  epv_puts("AUTOTILE_KWS_BEGIN\n");
  for (int s = 0; s < 3; ++s) {
    int bad = 0;
    uint64_t c0 = epv_rd_cycle(), i0 = epv_rd_instret();
    at_kws_smoke_forward(at_kws_smoke_test_inputs + (long)s * 39, output);
    if (s == 0) for (int i = 0; i < 65; ++i) { epv_putu((uint32_t)i); epv_puts(":"); epv_puti(at_kws_smoke_conv1d_1[i]); epv_puts(" "); }
    uint64_t c1 = epv_rd_cycle(), i1 = epv_rd_instret();
    run_cyc += c1 - c0; run_inst += i1 - i0;
    bad += cmp_pair("conv1d_1", at_kws_smoke_py_conv1d_1 + (long)s * 65, at_kws_smoke_conv1d_1, 65);
    bad += cmp_pair("relu1", at_kws_smoke_py_relu1 + (long)s * 65, at_kws_smoke_relu1, 65);
    bad += cmp_pair("pool1", at_kws_smoke_py_pool1 + (long)s * 30, at_kws_smoke_pool1, 30);
    bad += cmp_pair("conv1d_2", at_kws_smoke_py_conv1d_2 + (long)s * 20, at_kws_smoke_conv1d_2, 20);
    bad += cmp_pair("relu2", at_kws_smoke_py_relu2 + (long)s * 20, at_kws_smoke_relu2, 20);
    bad += cmp_pair("logits", at_kws_smoke_py_logits + (long)s * 3, at_kws_smoke_logits, 3);
    mismatches += cmp_pair("output", at_kws_smoke_py_logits + (long)s * 3, output, 3);
  }
  epv_puts("NSAMP "); epv_putu(3);
  epv_puts("\nAUTO_CYC "); epv_putu64(run_cyc);
  epv_puts("\nAUTO_INST "); epv_putu64(run_inst);
  epv_puts("\nMISMATCH "); epv_putu(mismatches);
  epv_puts("\nAUTOTILE_KWS_DONE\n");
  if (mismatches) epv_exit(102);
  epv_exit(0);
  return 0;
}
