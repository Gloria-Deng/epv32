/* Generated KWS callable-interface smoke bench: scalar C, EPV and Python. */
#include "epv32_hw.h"
#include "autotile_kws_smoke.c"
#include "autotile_kws_smoke_expected.h"
void *memcpy(void *d, const void *s, unsigned long n) { unsigned char *x=d; const unsigned char *y=s; while(n--) *x++=*y++; return d; }
void *memset(void *d, int v, unsigned long n) { unsigned char *x=d; while(n--) *x++=(unsigned char)v; return d; }
static int8_t at_kws_smoke_scalar_conv1d_1[65];
static const int8_t at_kws_smoke_scalar_w_conv1d_1[45] __attribute__((aligned(4))) = {
  -5, 2, -2, 5, 1, -3, 4, 0, -4, 3, -1, -5, 2, -2, 5, 1,
  -3, 4, 0, -4, 3, -1, -5, 2, -2, 5, 1, -3, 4, 0, -4, 3,
  -1, -5, 2, -2, 5, 1, -3, 4, 0, -4, 3, -1, -5,
};
static int8_t at_kws_smoke_scalar_relu1[65];
static int8_t at_kws_smoke_scalar_pool1[30];
static int8_t at_kws_smoke_scalar_conv1d_2[20];
static const int8_t at_kws_smoke_scalar_w_conv1d_2[75] __attribute__((aligned(4))) = {
  -1, 4, 0, -4, 1, -3, 2, -2, 3, -1, 4, 0, -4, 1, -3, 2,
  -2, 3, -1, 4, 0, -4, 1, -3, 2, -2, 3, -1, 4, 0, -4, 1,
  -3, 2, -2, 3, -1, 4, 0, -4, 1, -3, 2, -2, 3, -1, 4, 0,
  -4, 1, -3, 2, -2, 3, -1, 4, 0, -4, 1, -3, 2, -2, 3, -1,
  4, 0, -4, 1, -3, 2, -2, 3, -1, 4, 0,
};
static int8_t at_kws_smoke_scalar_relu2[20];
static int8_t at_kws_smoke_scalar_logits[3];
static const int8_t at_kws_smoke_scalar_w_fc[60] __attribute__((aligned(4))) = {
  -2, 1, -3, 0, 3, -1, 2, -2, 1, -3, 0, 3, -1, 2, -2, 1,
  -3, 0, 3, -1, 2, -2, 1, -3, 0, 3, -1, 2, -2, 1, -3, 0,
  3, -1, 2, -2, 1, -3, 0, 3, -1, 2, -2, 1, -3, 0, 3, -1,
  2, -2, 1, -3, 0, 3, -1, 2, -2, 1, -3, 0,
};
static void at_kws_smoke_scalar_op_conv1d_1(const int8_t *in, int8_t *out) {
  const int il=13, cin=3, cout=5;
  const int ol=13, ksize=3, stride=1, pad=1;
  for (int x=0; x<ol; ++x) for (int oc=0; oc<cout; ++oc) {
    int32_t acc = at_kws_smoke_b_conv1d_1[oc];
    for (int k=0; k<ksize; ++k) { int ix=x*stride+k-pad; if (ix<0 || ix>=il) continue;
      for (int c=0; c<cin; ++c) acc += (int32_t)in[ix*cin+c] * at_kws_smoke_scalar_w_conv1d_1[(oc*ksize+k)*cin+c]; }
    out[x*cout+oc] = at_kws_smoke_requant(acc, at_kws_smoke_m_conv1d_1[oc], 4, -2);
  }
}
static void at_kws_smoke_scalar_op_relu1(const int8_t *in, int8_t *out) {
  const int cin=5, cout=5;
  for (int i=0; i<65; ++i) out[i] = in[i] < 0 ? 0 : in[i];
}
static void at_kws_smoke_scalar_op_pool1(const int8_t *in, int8_t *out) {
  const int cin=5, cout=5;
  const int il=13, ol=6, ksize=2, stride=2, pad=0;
  for (int x=0; x<ol; ++x) for (int c=0; c<cin; ++c) {
    int best = -128;
    for (int k=0; k<ksize; ++k) { int ix=x*stride+k-pad;
      if (ix>=0 && ix<il && in[ix*cin+c]>best) best=in[ix*cin+c]; }
    out[x*cin+c]=(int8_t)best;
  }
}
static void at_kws_smoke_scalar_op_conv1d_2(const int8_t *in, int8_t *out) {
  const int il=6, cin=5, cout=5;
  const int ol=4, ksize=3, stride=1, pad=0;
  for (int x=0; x<ol; ++x) for (int oc=0; oc<cout; ++oc) {
    int32_t acc = at_kws_smoke_b_conv1d_2[oc];
    for (int k=0; k<ksize; ++k) { int ix=x*stride+k-pad; if (ix<0 || ix>=il) continue;
      for (int c=0; c<cin; ++c) acc += (int32_t)in[ix*cin+c] * at_kws_smoke_scalar_w_conv1d_2[(oc*ksize+k)*cin+c]; }
    out[x*cout+oc] = at_kws_smoke_requant(acc, at_kws_smoke_m_conv1d_2[oc], 3, 1);
  }
}
static void at_kws_smoke_scalar_op_relu2(const int8_t *in, int8_t *out) {
  const int cin=5, cout=5;
  for (int i=0; i<20; ++i) out[i] = in[i] < 0 ? 0 : in[i];
}
static void at_kws_smoke_scalar_op_logits(const int8_t *in, int8_t *out) {
  const int cin=20, cout=3;
  for (int oc=0; oc<cout; ++oc) { int32_t acc=at_kws_smoke_b_fc[oc];
    for (int c=0; c<cin; ++c) acc += (int32_t)in[c] * at_kws_smoke_scalar_w_fc[oc*cin+c];
    out[oc]=at_kws_smoke_requant(acc, at_kws_smoke_m_fc[oc], 4, -1);
  }
}
static void at_kws_smoke_scalar_forward(const int8_t *input) {
  const int8_t *src=input;
  at_kws_smoke_scalar_op_conv1d_1(src, at_kws_smoke_scalar_conv1d_1); src=at_kws_smoke_scalar_conv1d_1;
  at_kws_smoke_scalar_op_relu1(src, at_kws_smoke_scalar_relu1); src=at_kws_smoke_scalar_relu1;
  at_kws_smoke_scalar_op_pool1(src, at_kws_smoke_scalar_pool1); src=at_kws_smoke_scalar_pool1;
  at_kws_smoke_scalar_op_conv1d_2(src, at_kws_smoke_scalar_conv1d_2); src=at_kws_smoke_scalar_conv1d_2;
  at_kws_smoke_scalar_op_relu2(src, at_kws_smoke_scalar_relu2); src=at_kws_smoke_scalar_relu2;
  at_kws_smoke_scalar_op_logits(src, at_kws_smoke_scalar_logits); src=at_kws_smoke_scalar_logits;
}
static uint32_t mismatches, scalar_auto_mismatch, py_scalar_mismatch, py_auto_mismatch;
static uint64_t run_cyc, run_inst;

static int cmp_pair(const char *tag, const int8_t *a, const int8_t *b, int n)
{
  int bad = 0;
  for (int i = 0; i < n; ++i) if (a[i] != b[i]) {
    if (bad < 3) {
      epv_puts("KWS_MISMATCH "); epv_puts(tag); epv_puts(" i="); epv_putu((uint32_t)i);
      epv_puts(" a="); epv_puti(a[i]); epv_puts(" b="); epv_puti(b[i]); epv_puts("\n");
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
    uint64_t c1 = epv_rd_cycle(), i1 = epv_rd_instret();
    run_cyc += c1 - c0; run_inst += i1 - i0;
    at_kws_smoke_scalar_forward(at_kws_smoke_test_inputs + (long)s * 39);
    { int nbad=cmp_pair("scalar-auto-conv1d_1", at_kws_smoke_scalar_conv1d_1, at_kws_smoke_conv1d_1, 65); bad+=nbad; scalar_auto_mismatch+=(uint32_t)nbad; }
    { int nbad=cmp_pair("py-scalar-conv1d_1", at_kws_smoke_py_conv1d_1 + (long)s * 65, at_kws_smoke_scalar_conv1d_1, 65); bad+=nbad; py_scalar_mismatch+=(uint32_t)nbad; }
    { int nbad=cmp_pair("py-auto-conv1d_1", at_kws_smoke_py_conv1d_1 + (long)s * 65, at_kws_smoke_conv1d_1, 65); bad+=nbad; py_auto_mismatch+=(uint32_t)nbad; }
    { int nbad=cmp_pair("scalar-auto-relu1", at_kws_smoke_scalar_relu1, at_kws_smoke_relu1, 65); bad+=nbad; scalar_auto_mismatch+=(uint32_t)nbad; }
    { int nbad=cmp_pair("py-scalar-relu1", at_kws_smoke_py_relu1 + (long)s * 65, at_kws_smoke_scalar_relu1, 65); bad+=nbad; py_scalar_mismatch+=(uint32_t)nbad; }
    { int nbad=cmp_pair("py-auto-relu1", at_kws_smoke_py_relu1 + (long)s * 65, at_kws_smoke_relu1, 65); bad+=nbad; py_auto_mismatch+=(uint32_t)nbad; }
    { int nbad=cmp_pair("scalar-auto-pool1", at_kws_smoke_scalar_pool1, at_kws_smoke_pool1, 30); bad+=nbad; scalar_auto_mismatch+=(uint32_t)nbad; }
    { int nbad=cmp_pair("py-scalar-pool1", at_kws_smoke_py_pool1 + (long)s * 30, at_kws_smoke_scalar_pool1, 30); bad+=nbad; py_scalar_mismatch+=(uint32_t)nbad; }
    { int nbad=cmp_pair("py-auto-pool1", at_kws_smoke_py_pool1 + (long)s * 30, at_kws_smoke_pool1, 30); bad+=nbad; py_auto_mismatch+=(uint32_t)nbad; }
    { int nbad=cmp_pair("scalar-auto-conv1d_2", at_kws_smoke_scalar_conv1d_2, at_kws_smoke_conv1d_2, 20); bad+=nbad; scalar_auto_mismatch+=(uint32_t)nbad; }
    { int nbad=cmp_pair("py-scalar-conv1d_2", at_kws_smoke_py_conv1d_2 + (long)s * 20, at_kws_smoke_scalar_conv1d_2, 20); bad+=nbad; py_scalar_mismatch+=(uint32_t)nbad; }
    { int nbad=cmp_pair("py-auto-conv1d_2", at_kws_smoke_py_conv1d_2 + (long)s * 20, at_kws_smoke_conv1d_2, 20); bad+=nbad; py_auto_mismatch+=(uint32_t)nbad; }
    { int nbad=cmp_pair("scalar-auto-relu2", at_kws_smoke_scalar_relu2, at_kws_smoke_relu2, 20); bad+=nbad; scalar_auto_mismatch+=(uint32_t)nbad; }
    { int nbad=cmp_pair("py-scalar-relu2", at_kws_smoke_py_relu2 + (long)s * 20, at_kws_smoke_scalar_relu2, 20); bad+=nbad; py_scalar_mismatch+=(uint32_t)nbad; }
    { int nbad=cmp_pair("py-auto-relu2", at_kws_smoke_py_relu2 + (long)s * 20, at_kws_smoke_relu2, 20); bad+=nbad; py_auto_mismatch+=(uint32_t)nbad; }
    { int nbad=cmp_pair("scalar-auto-logits", at_kws_smoke_scalar_logits, at_kws_smoke_logits, 3); bad+=nbad; scalar_auto_mismatch+=(uint32_t)nbad; }
    { int nbad=cmp_pair("py-scalar-logits", at_kws_smoke_py_logits + (long)s * 3, at_kws_smoke_scalar_logits, 3); bad+=nbad; py_scalar_mismatch+=(uint32_t)nbad; }
    { int nbad=cmp_pair("py-auto-logits", at_kws_smoke_py_logits + (long)s * 3, at_kws_smoke_logits, 3); bad+=nbad; py_auto_mismatch+=(uint32_t)nbad; }
    { int nbad=cmp_pair("scalar-auto-output", at_kws_smoke_scalar_logits, output, 3); bad+=nbad; scalar_auto_mismatch+=(uint32_t)nbad; }
    { int nbad=cmp_pair("py-auto-output", at_kws_smoke_py_logits + (long)s * 3, output, 3); bad+=nbad; py_auto_mismatch+=(uint32_t)nbad; }
    mismatches += (uint32_t)bad;
  }
  epv_puts("NSAMP "); epv_putu(3);
  epv_puts("\nAUTO_CYC "); epv_putu64(run_cyc);
  epv_puts("\nAUTO_INST "); epv_putu64(run_inst);
  epv_puts("\nMISMATCH_SCALAR_AUTO "); epv_putu(scalar_auto_mismatch);
  epv_puts("\nMISMATCH_PY_SCALAR "); epv_putu(py_scalar_mismatch);
  epv_puts("\nMISMATCH_PY_AUTO "); epv_putu(py_auto_mismatch);
  epv_puts("\nMISMATCH "); epv_putu(mismatches);
  epv_puts("\nAUTOTILE_KWS_DONE\n");
  if (mismatches || scalar_auto_mismatch || py_scalar_mismatch || py_auto_mismatch) epv_exit(102);
  epv_exit(0);
  return 0;
}
