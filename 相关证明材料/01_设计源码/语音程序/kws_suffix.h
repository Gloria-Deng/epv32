#ifndef EPV32_KWS_SUFFIX_H
#define EPV32_KWS_SUFFIX_H

#include "kws_suffix_model.h"

static int kws_suffix_in_range(const int8_t *scores)
{
#ifdef KWS_SUFFIX_MIN_MARGIN
  int32_t rival = -128;
  for (int i = 0; i < KWS_NCLS; ++i)
    if (i != KWS_TARGET_CLASS && scores[i] > rival) rival = scores[i];
  const int32_t margin = scores[KWS_TARGET_CLASS] - rival;
  return margin >= KWS_SUFFIX_MIN_MARGIN && margin <= KWS_SUFFIX_MAX_MARGIN;
#else
  (void)scores;
  return 1;
#endif
}

static inline void kws_suffix_dot(uint32_t weights, int32_t *dots)
{
  epv_vzero(2);
  epv_vzero(3);
  epv_vmac4s(2, weights, 0);
  epv_vmac4s(3, weights, 1);
  epv_svb(2, 0, (uintptr_t)dots);
  epv_svb(3, 16, (uintptr_t)dots);
}

static int32_t kws_suffix_pool(void)
{
  volatile const uint32_t *source = (volatile const uint32_t *)0x90020020u;
  uint32_t phase[8] __attribute__((aligned(16)));
  int32_t dots[8] __attribute__((aligned(16)));
  for (int i = 0; i < 8; ++i) phase[i] = source[i];
  epv_lvb(0, 0, (uintptr_t)phase);
  epv_lvb(1, 16, (uintptr_t)phase);
  kws_suffix_dot(KWS_SUFFIX_PACKED_WEIGHTS, dots);

#ifdef KWS_SUFFIX_SECOND_WEIGHTS
  int32_t second[8] __attribute__((aligned(16)));
  kws_suffix_dot(KWS_SUFFIX_SECOND_WEIGHTS, second);
  int32_t peak = INT32_MIN;
  for (int i = 0; i < 8; ++i) {
    const int32_t first = dots[i] + KWS_SUFFIX_BIAS;
    const int32_t other = second[i] + KWS_SUFFIX_SECOND_BIAS;
    const int32_t support = first < other ? first : other;
    if (support > peak) peak = support;
  }
  return peak >> KWS_SUFFIX_SHIFT;
#else
  int32_t peak = dots[0];
  for (int i = 1; i < 8; ++i)
    if (dots[i] > peak) peak = dots[i];
  return (peak + KWS_SUFFIX_BIAS) >> KWS_SUFFIX_SHIFT;
#endif
}

static void kws_suffix_apply_value(int8_t *scores, int32_t local)
{
  int32_t correction = (local - KWS_SUFFIX_CENTRE) >> KWS_SUFFIX_RESIDUAL_SHIFT;
#ifdef KWS_SUFFIX_MIN_CORRECTION
  if (correction < KWS_SUFFIX_MIN_CORRECTION) correction = KWS_SUFFIX_MIN_CORRECTION;
  if (correction > KWS_SUFFIX_MAX_CORRECTION) correction = KWS_SUFFIX_MAX_CORRECTION;
#endif
  const int32_t value = scores[KWS_TARGET_CLASS] + correction;
  scores[KWS_TARGET_CLASS] = value < -128 ? -128 : value > 127 ? 127 : value;
}

#ifndef KWS_SUFFIX_SECOND_WEIGHTS
static void apply_kws_suffix(int8_t *scores)
{
  if (kws_suffix_in_range(scores)) kws_suffix_apply_value(scores, kws_suffix_pool());
}
#endif

#endif
