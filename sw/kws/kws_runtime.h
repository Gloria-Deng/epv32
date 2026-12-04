#ifndef KWS_RUNTIME_H
#define KWS_RUNTIME_H
#include <stdint.h>

#ifndef KWS_POOL_BINS
#define KWS_POOL_BINS 1
#endif
#define KWS_POOL_CHANNELS (KWS_C * KWS_POOL_BINS)

/* All EPV output buffers passed to these functions MUST have 16 bytes of tail
 * space beyond their logical length because EPV.SVB always writes 16 bytes. */
int kws_conv1d_ref(const int8_t *in, const int8_t *w, const int32_t *bias,
                   const int32_t *mult, int shift, int frames, int kernel, int8_t *out);
int kws_conv1d_epv(const int8_t *in, const int8_t *w, const int32_t *bias,
                   const int32_t *mult, int shift, int frames, int kernel, int8_t *out);
int kws_depthwise_ref(const int8_t *in, const int8_t *w, const int32_t *bias,
                      const int32_t *mult, int shift, int frames, int8_t *out);
int kws_depthwise_epv(const int8_t *in, const int8_t *w, const int32_t *bias,
                      const int32_t *mult, int shift, int frames, int8_t *out);
int kws_avgpool_ref(const int8_t *in, int frames, int8_t *out);
int kws_avgpool_epv(const int8_t *in, int frames, int8_t *out);
int kws_fc_ref(const int8_t *in, const int8_t *w, const int32_t *bias,
               const int32_t *mult, int shift, int ncls, int8_t *out);
int kws_fc_epv(const int8_t *in, const int8_t *w, const int32_t *bias,
               const int32_t *mult, int shift, int ncls, int8_t *out);
#endif
