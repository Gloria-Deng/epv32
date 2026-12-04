/* EPV32 mapping for the KWS 1D DS-CNN.  Activation layout is time-major
 * [T,16]; each 16-byte time step is one full int8 vector. */
#include "epv32_hw.h"
#include "kws_autotile.h"
#include "kws_int8.h"
#include "kws_runtime.h"

/* -nostdlib may lower local zero/copy loops to libc calls. */
void *memset(void *d, int c, unsigned long n)
{
  volatile unsigned char *p = (volatile unsigned char *)d;
  while (n--) *p++ = (unsigned char)c;
  return d;
}

void *memcpy(void *d, const void *s, unsigned long n)
{
  volatile unsigned char *pd = (volatile unsigned char *)d;
  const volatile unsigned char *ps = (const volatile unsigned char *)s;
  while (n--) *pd++ = *ps++;
  return d;
}

#define KWS_CH 16
#define KWS_FRAMES 32
#define KWS_POOL_FRAMES (KWS_FRAMES / KWS_POOL_BINS)
#define KWS_POOL_SHIFT (KWS_POOL_BINS == 2 ? 4 : 5)

static int32_t acc32[KWS_CH] __attribute__((aligned(4)));
static int32_t sum32[KWS_CH] __attribute__((aligned(4)));
static int32_t stage_acc[4] __attribute__((aligned(4)));
static int32_t stage_mult[4] __attribute__((aligned(4)));
static const int8_t ones_packed[KWS_CH] __attribute__((aligned(4))) = {
  1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0
};
/* One signed byte in the low position of each 32-bit VMAC4 lane. */
static uint32_t pack_a[4];
static uint32_t pack_w[4];

static const kws_layer_plan_t plan_layers[] = {
  {"conv1", KWS_OP_CONV1D, 32, 32, 16, 3, 1, 1},
  {"dw1",   KWS_OP_CONV1D, 32, 32, 16, 3, 16, 1},
  {"pw1",   KWS_OP_CONV1D, 32, 32, 16, 1, 1, 1},
  {"dw2",   KWS_OP_CONV1D, 32, 32, 16, 3, 16, 1},
  {"pw2",   KWS_OP_CONV1D, 32, 32, 16, 1, 1, 1},
  {"pool",  KWS_OP_GLOBAL_AVG_POOL1D, 32, 1, 16, 1, 1, 0},
  {"logits",KWS_OP_FC, 16, 12, 16, 1, 1, 0}
};
static const kws_plan_t plan = {
  "epv32.autotile.kws.v1", 16, KWS_ALIGN_BYTES, KWS_SVB_TAIL_BYTES,
  plan_layers, sizeof(plan_layers) / sizeof(plan_layers[0])
};
const kws_plan_t *kws_autotile_plan(void) { return &plan; }

static int8_t requant(int64_t acc, int32_t m, int s)
{
  int64_t t = ((acc * (int64_t)m) + ((int64_t)1 << 30)) >> 31;
  int64_t sh;
  if (s > 0) t += (int64_t)1 << (s - 1);
  if (s <= 0) sh = t;
  else if (t >= 0) sh = t >> s;
  else sh = -((((-t) >> s) + (((-t) & (((int64_t)1 << s) - 1)) ? 1 : 0)));
  if (sh > 127) return 127;
  if (sh < -128) return -128;
  return (int8_t)sh;
}

static int8_t relu8(int8_t x) { return x < 0 ? 0 : x; }

/* Caller has already loaded EPV.CFG.  VREQ4 emits four int8 lanes but SVB
 * writes 16, so groups overlap intentionally and the final write uses tail. */
static void requant_groups(int8_t *out, const int32_t *mult, int groups, int relu)
{
  for (int g = 0; g < groups; g++) {
    for (int j = 0; j < 4; j++) {
      stage_acc[j] = acc32[g * 4 + j];
      stage_mult[j] = mult[g * 4 + j];
    }
    epv_lvb(5, 0, (uint32_t)(uintptr_t)stage_acc);
    epv_lvb(6, 0, (uint32_t)(uintptr_t)stage_mult);
    epv_vreq4(7, 5, 6);
    if (relu) epv_vrelu8(7, 7);
    epv_svb(7, (uint32_t)(g * 4), (uint32_t)(uintptr_t)out);
  }
}

int kws_conv1d_ref(const int8_t *in, const int8_t *w, const int32_t *bias,
                   const int32_t *mult, int shift, int frames, int kernel, int8_t *out)
{
  if (frames != KWS_FRAMES || (kernel != 1 && kernel != 3)) return -1;
  for (int t = 0; t < frames; t++)
    for (int oc = 0; oc < KWS_CH; oc++) {
      int64_t acc = bias[oc];
      for (int k = 0; k < kernel; k++) {
        int src = t + k - kernel / 2;
        if (src < 0 || src >= frames) continue;
        const int8_t *iw = w + (long)oc * kernel * KWS_CH + k * KWS_CH;
        const int8_t *iv = in + src * KWS_CH;
        for (int c = 0; c < KWS_CH; c++) acc += (int32_t)iv[c] * (int32_t)iw[c];
      }
      out[t * KWS_CH + oc] = relu8(requant(acc, mult[oc], shift));
    }
  return 0;
}

int kws_conv1d_epv(const int8_t *in, const int8_t *w, const int32_t *bias,
                   const int32_t *mult, int shift, int frames, int kernel, int8_t *out)
{
  if (frames != KWS_FRAMES || (kernel != 1 && kernel != 3)) return -1;
  epv_cfg(VCFG_S(shift) | VCFG_RND);
  for (int t = 0; t < frames; t++) {
    for (int oc = 0; oc < KWS_CH; oc++) acc32[oc] = 0;
    for (int k = 0; k < kernel; k++) {
      int src = t + k - kernel / 2;
      if (src >= 0 && src < frames)
        epv_lvb(0, (uint32_t)(src * KWS_CH), (uint32_t)(uintptr_t)in);
      else
        epv_vzero(0);
      for (int oc = 0; oc < KWS_CH; oc++) {
        epv_lvb(1, (uint32_t)((oc * kernel + k) * KWS_CH),
                (uint32_t)(uintptr_t)w);
        register int32_t rv;
        epv_vdot8(rv, 0, 1);
        acc32[oc] += rv;
      }
    }
    for (int oc = 0; oc < KWS_CH; oc++) acc32[oc] += bias[oc];
    requant_groups(out + t * KWS_CH, mult, 4, 1);
  }
  return 0;
}

int kws_depthwise_ref(const int8_t *in, const int8_t *w, const int32_t *bias,
                      const int32_t *mult, int shift, int frames, int8_t *out)
{
  if (frames != KWS_FRAMES) return -1;
  for (int t = 0; t < frames; t++)
    for (int c = 0; c < KWS_CH; c++) {
      int64_t acc = bias[c];
      for (int k = 0; k < 3; k++) {
        int src = t + k - 1;
        if (src >= 0 && src < frames)
          acc += (int32_t)in[src * KWS_CH + c] * (int32_t)w[k * KWS_CH + c];
      }
      out[t * KWS_CH + c] = relu8(requant(acc, mult[c], shift));
    }
  return 0;
}

int kws_depthwise_epv(const int8_t *in, const int8_t *w, const int32_t *bias,
                      const int32_t *mult, int shift, int frames, int8_t *out)
{
  if (frames != KWS_FRAMES) return -1;
  epv_cfg(VCFG_S(shift) | VCFG_RND);
  for (int t = 0; t < frames; t++) {
    for (int g = 0; g < KWS_CH; g += 4) {
      epv_lvb(2, (uint32_t)(g * sizeof(*bias)), (uint32_t)(uintptr_t)bias);
      for (int k = 0; k < 3; k++) {
        int src = t + k - 1;
        if (src < 0 || src >= frames) continue;
        for (int j = 0; j < 4; j++) {
          pack_a[j] = (uint8_t)in[src * KWS_CH + g + j];
          pack_w[j] = (uint8_t)w[k * KWS_CH + g + j];
        }
        epv_lvb(0, 0, (uint32_t)(uintptr_t)pack_a);
        epv_lvb(1, 0, (uint32_t)(uintptr_t)pack_w);
        epv_vmac4(2, 0, 1);
      }
      epv_svb(2, (uint32_t)(g * sizeof(*acc32)), (uint32_t)(uintptr_t)acc32);
    }
    requant_groups(out + t * KWS_CH, mult, 4, 1);
  }
  return 0;
}

int kws_avgpool_ref(const int8_t *in, int frames, int8_t *out)
{
  if (frames != KWS_FRAMES) return -1;
  for (int bin = 0; bin < KWS_POOL_BINS; bin++) {
    const int8_t *segment = in + bin * KWS_POOL_FRAMES * KWS_CH;
    for (int c = 0; c < KWS_CH; c++) {
      int32_t sum = 0;
      for (int t = 0; t < KWS_POOL_FRAMES; t++) sum += segment[t * KWS_CH + c];
      out[bin * KWS_CH + c] = (int8_t)((sum + KWS_POOL_FRAMES / 2) >> KWS_POOL_SHIFT);
    }
  }
  return 0;
}

int kws_avgpool_epv(const int8_t *in, int frames, int8_t *out)
{
  if (frames != KWS_FRAMES) return -1;
  epv_lvb(1, 0, (uint32_t)(uintptr_t)ones_packed);
  for (int bin = 0; bin < KWS_POOL_BINS; bin++) {
    const int8_t *segment = in + bin * KWS_POOL_FRAMES * KWS_CH;
    for (int g = 0; g < KWS_CH; g += 4) {
      epv_vzero(2);
      for (int t = 0; t < KWS_POOL_FRAMES; t++) {
        for (int j = 0; j < 4; j++) pack_a[j] = (uint8_t)segment[t * KWS_CH + g + j];
        epv_lvb(0, 0, (uint32_t)(uintptr_t)pack_a);
        epv_vmac4(2, 0, 1);
      }
      epv_svb(2, (uint32_t)(g * sizeof(*sum32)), (uint32_t)(uintptr_t)sum32);
    }
    for (int c = 0; c < KWS_CH; c++) {
      out[bin * KWS_CH + c] = (int8_t)((sum32[c] + KWS_POOL_FRAMES / 2) >> KWS_POOL_SHIFT);
    }
  }
  return 0;
}

int kws_fc_ref(const int8_t *in, const int8_t *w, const int32_t *bias,
               const int32_t *mult, int shift, int ncls, int8_t *out)
{
  if (ncls != KWS_NCLS) return -1;
  for (int j = 0; j < ncls; j++) {
    int64_t acc = bias[j];
    for (int c = 0; c < KWS_POOL_CHANNELS; c++)
      acc += (int32_t)in[c] * (int32_t)w[j * KWS_POOL_CHANNELS + c];
    out[j] = requant(acc, mult[j], shift);
  }
  return 0;
}

int kws_fc_epv(const int8_t *in, const int8_t *w, const int32_t *bias,
               const int32_t *mult, int shift, int ncls, int8_t *out)
{
  if (ncls != KWS_NCLS) return -1;
  epv_lvb(0, 0, (uint32_t)(uintptr_t)in);
#if KWS_POOL_BINS == 2
  epv_lvb(2, KWS_CH, (uint32_t)(uintptr_t)in);
#endif
  for (int j = 0; j < ncls; j++) {
    uint32_t offset = (uint32_t)(j * KWS_POOL_CHANNELS);
    epv_lvb(1, offset, (uint32_t)(uintptr_t)w);
    register int32_t rv;
    epv_vdot8(rv, 0, 1);
#if KWS_POOL_BINS == 2
    register int32_t second;
    epv_lvb(1, offset + KWS_CH, (uint32_t)(uintptr_t)w);
    epv_vdot8(second, 2, 1);
    rv += second;
#endif
    acc32[j] = rv + bias[j];
  }
  epv_cfg(VCFG_S(shift) | VCFG_RND);
  requant_groups(out, mult, (ncls + 3) / 4, 0);
  return 0;
}
