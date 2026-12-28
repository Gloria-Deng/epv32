#ifndef EPV_CONV_KERNEL_H
#define EPV_CONV_KERNEL_H

#include <stdint.h>
#include "epv32_hw.h"

static inline void epv_pack_conv_weights(int8_t *dst, const int8_t *src,
                                         int cout, int cout_alloc,
                                         int ksize, int cin_pad,
                                         int cin_real)
{
  const int nq = (cin_real + 3) / 4;
  for (int oc = 0; oc < cout_alloc; oc++)
    for (int k = 0; k < ksize; k++)
      for (int q = 0; q < nq; q++)
        for (int m = 0; m < 4; m++) {
          const int useful = oc < cout && q * 4 + m < cin_real;
          dst[((oc / 4) * ksize + k) * nq * 16
             + q * 16 + (oc % 4) * 4 + m] = useful
              ? src[oc * ksize * cin_pad + k * cin_pad + q * 4 + m] : 0;
        }
}

static inline uint32_t epv_load_chunk32(const int8_t *p)
{
  uint32_t v;
  __builtin_memcpy(&v, p, sizeof(v));
  return v;
}

#define EPV_PACK_REQ_STORE(accvec, outptr)                              \
  do {                                                                  \
    epv_vreq4(3, accvec, 2);                                            \
    epv_vrelu8(3, 3);                                                   \
    epv_svb(3, 0, (uint32_t)(uintptr_t)(outptr));                       \
  } while (0)

static inline void epv_conv_pack4(const int8_t *in, int iw, int oh, int ow,
                                  const int8_t *wp, const int32_t *bias,
                                  const int32_t *mult, int shift, int8_t *out,
                                  int cin_pad, int cin_real,
                                  int oc_stride, int oc0)
{
  const int nq = (cin_real + 3) / 4;
  epv_cfg(VCFG_S(shift) | VCFG_RND | VCFG_RB(0));
  for (int y = 0; y < oh; y++)
    for (int x = 0; x < ow; x++) {
      const int8_t *base = in + (y * iw + x) * cin_pad;
      epv_lvb(4, 0, (uint32_t)(uintptr_t)bias);
      for (int k = 0; k < 9; k++) {
        const int8_t *ab = base + ((k / 3) * iw + (k % 3)) * cin_pad;
        const int8_t *wb = wp + k * nq * 16;
        for (int q = 0; q < nq; q++) {
          epv_mvx(0, epv_load_chunk32(ab + q * 4));
          epv_lvb(1, (uint32_t)(q * 16), (uint32_t)(uintptr_t)wb);
          epv_vmac4(4, 0, 1);
        }
      }
      epv_lvb(2, 0, (uint32_t)(uintptr_t)mult);
      EPV_PACK_REQ_STORE(4, out + (y * ow + x) * oc_stride + oc0);
    }
}

static inline void epv_conv_pack8(const int8_t *in, int iw, int oh, int ow,
                                  const int8_t *wp, const int32_t *bias,
                                  const int32_t *mult, int shift, int8_t *out,
                                  int cin_pad, int cin_real,
                                  int oc_stride, int oc0)
{
  const int nq = (cin_real + 3) / 4;
  const int wgroup = 9 * nq * 16;
  epv_cfg(VCFG_S(shift) | VCFG_RND | VCFG_RB(0));
  for (int y = 0; y < oh; y++)
    for (int x = 0; x < ow; x++) {
      const int8_t *base = in + (y * iw + x) * cin_pad;
      epv_lvb(4, 0, (uint32_t)(uintptr_t)bias);
      epv_lvb(5, 16, (uint32_t)(uintptr_t)bias);
      for (int k = 0; k < 9; k++) {
        const int8_t *ab = base + ((k / 3) * iw + (k % 3)) * cin_pad;
        const int8_t *w0 = wp + k * nq * 16;
        const int8_t *w1 = w0 + wgroup;
        for (int q = 0; q < nq; q++) {
          epv_mvx(0, epv_load_chunk32(ab + q * 4));
          epv_lvb(1, (uint32_t)(q * 16), (uint32_t)(uintptr_t)w0);
          epv_vmac4(4, 0, 1);
          epv_lvb(1, (uint32_t)(q * 16), (uint32_t)(uintptr_t)w1);
          epv_vmac4(5, 0, 1);
        }
      }
      epv_lvb(2, 0, (uint32_t)(uintptr_t)mult);
      EPV_PACK_REQ_STORE(4, out + (y * ow + x) * oc_stride + oc0);
      epv_lvb(2, 16, (uint32_t)(uintptr_t)mult);
      EPV_PACK_REQ_STORE(5, out + (y * ow + x) * oc_stride + oc0 + 4);
    }
}

static inline void epv_conv_pack16(const int8_t *in, int iw, int oh, int ow,
                                   const int8_t *wp, const int32_t *bias,
                                   const int32_t *mult, int shift, int8_t *out,
                                   int cin_pad, int cin_real,
                                  int oc_stride, int oc0)
{
  const int nq = (cin_real + 3) / 4;
  const int wgroup = 9 * nq * 16;
  epv_cfg(VCFG_S(shift) | VCFG_RND | VCFG_RB(0));
  for (int y = 0; y < oh; y++)
    for (int x = 0; x < ow; x++) {
      const int8_t *base = in + (y * iw + x) * cin_pad;
      epv_lvb(4, 0, (uint32_t)(uintptr_t)bias);
      epv_lvb(5, 16, (uint32_t)(uintptr_t)bias);
      epv_lvb(6, 32, (uint32_t)(uintptr_t)bias);
      epv_lvb(7, 48, (uint32_t)(uintptr_t)bias);
      for (int k = 0; k < 9; k++) {
        const int8_t *ab = base + ((k / 3) * iw + (k % 3)) * cin_pad;
        const int8_t *w0 = wp + k * nq * 16;
        const int8_t *w1 = w0 + wgroup;
        const int8_t *w2 = w1 + wgroup;
        const int8_t *w3 = w2 + wgroup;
        for (int q = 0; q < nq; q++) {
          epv_mvx(0, epv_load_chunk32(ab + q * 4));
          epv_lvb(1, (uint32_t)(q * 16), (uint32_t)(uintptr_t)w0);
          epv_vmac4(4, 0, 1);
          epv_lvb(1, (uint32_t)(q * 16), (uint32_t)(uintptr_t)w1);
          epv_vmac4(5, 0, 1);
          epv_lvb(1, (uint32_t)(q * 16), (uint32_t)(uintptr_t)w2);
          epv_vmac4(6, 0, 1);
          epv_lvb(1, (uint32_t)(q * 16), (uint32_t)(uintptr_t)w3);
          epv_vmac4(7, 0, 1);
        }
      }
      epv_lvb(2, 0, (uint32_t)(uintptr_t)mult);
      EPV_PACK_REQ_STORE(4, out + (y * ow + x) * oc_stride + oc0);
      epv_lvb(2, 16, (uint32_t)(uintptr_t)mult);
      EPV_PACK_REQ_STORE(5, out + (y * ow + x) * oc_stride + oc0 + 4);
      epv_lvb(2, 32, (uint32_t)(uintptr_t)mult);
      EPV_PACK_REQ_STORE(6, out + (y * ow + x) * oc_stride + oc0 + 8);
      epv_lvb(2, 48, (uint32_t)(uintptr_t)mult);
      EPV_PACK_REQ_STORE(7, out + (y * ow + x) * oc_stride + oc0 + 12);
    }
}

static inline void epv_conv_pack4_tiled(const int8_t *in, int iw, int oh, int ow,
                                        const int8_t *wp, const int32_t *bias,
                                        const int32_t *mult, int shift, int8_t *out,
                                        int cin_pad, int cin_real,
                                        int oc_stride, int oc0, int groups)
{
  const int nq = (cin_real + 3) / 4;
  const int wgroup = 9 * nq * 16;
  epv_cfg(VCFG_S(shift) | VCFG_RND | VCFG_RB(0));
  for (int y = 0; y < oh; y++)
    for (int x = 0; x < ow; x++)
      for (int g = 0; g < groups; g++) {
        const int8_t *base = in + (y * iw + x) * cin_pad;
        const int8_t *wb = wp + g * wgroup;
        epv_lvb(4, 0, (uint32_t)(uintptr_t)(bias + g * 4));
        for (int k = 0; k < 9; k++) {
          const int8_t *ab = base + ((k / 3) * iw + (k % 3)) * cin_pad;
          const int8_t *wk = wb + k * nq * 16;
          for (int q = 0; q < nq; q++) {
            epv_mvx(0, epv_load_chunk32(ab + q * 4));
            epv_lvb(1, (uint32_t)(q * 16), (uint32_t)(uintptr_t)wk);
            epv_vmac4(4, 0, 1);
          }
        }
        epv_lvb(2, 0, (uint32_t)(uintptr_t)(mult + g * 4));
        EPV_PACK_REQ_STORE(4, out + (y * ow + x) * oc_stride + oc0 + g * 4);
      }
}

static inline void epv_conv_pack8_tiled(const int8_t *in, int iw, int oh, int ow,
                                        const int8_t *wp, const int32_t *bias,
                                        const int32_t *mult, int shift, int8_t *out,
                                        int cin_pad, int cin_real,
                                        int oc_stride, int oc0, int groups)
{
  const int nq = (cin_real + 3) / 4;
  const int wgroup = 9 * nq * 16;
  epv_cfg(VCFG_S(shift) | VCFG_RND | VCFG_RB(0));
  for (int y = 0; y < oh; y++)
    for (int x = 0; x < ow; x++)
      for (int g = 0; g < groups; g++) {
        const int8_t *base = in + (y * iw + x) * cin_pad;
        const int8_t *w0 = wp + g * 2 * wgroup;
        epv_lvb(4, 0, (uint32_t)(uintptr_t)(bias + g * 8));
        epv_lvb(5, 16, (uint32_t)(uintptr_t)(bias + g * 8));
        for (int k = 0; k < 9; k++) {
          const int8_t *ab = base + ((k / 3) * iw + (k % 3)) * cin_pad;
          const int8_t *wk0 = w0 + k * nq * 16;
          const int8_t *wk1 = wk0 + wgroup;
          for (int q = 0; q < nq; q++) {
            epv_mvx(0, epv_load_chunk32(ab + q * 4));
            epv_lvb(1, (uint32_t)(q * 16), (uint32_t)(uintptr_t)wk0);
            epv_vmac4(4, 0, 1);
            epv_lvb(1, (uint32_t)(q * 16), (uint32_t)(uintptr_t)wk1);
            epv_vmac4(5, 0, 1);
          }
        }
        epv_lvb(2, 0, (uint32_t)(uintptr_t)(mult + g * 8));
        EPV_PACK_REQ_STORE(4, out + (y * ow + x) * oc_stride + oc0 + g * 8);
        epv_lvb(2, 16, (uint32_t)(uintptr_t)(mult + g * 8));
        EPV_PACK_REQ_STORE(5, out + (y * ow + x) * oc_stride + oc0 + g * 8 + 4);
      }
}

static inline void epv_conv_pack4_tail(const int8_t *in, int iw, int oh, int ow,
                                       const int8_t *wp, const int32_t *bias,
                                       const int32_t *mult, int shift,
                                       int8_t *out, int cin_pad, int cin_real,
                                       int oc_stride, int oc0, int nvalid)
{
  (void)nvalid;
  epv_conv_pack4(in, iw, oh, ow, wp, bias, mult, shift, out,
                 cin_pad, cin_real, oc_stride, oc0);
}

#endif
