#ifndef EPV32_KWS_TEMPORAL_H
#define EPV32_KWS_TEMPORAL_H

#include "kws_temporal_model.h"

#define TEMPORAL_BINS 2
#define TEMPORAL_OUTPUTS (TEMPORAL_BINS * KWS_TEMPORAL_FILTERS)

#if defined(KWS_TEMPORAL_PHONE_ORDER)
static void temporal_pool(const int8_t *frames, int32_t *pooled, int vector)
{
  int32_t state[KWS_T][3];
  if (vector) {
    epv_lvb(1, 0, (uintptr_t)kws_temporal_weights);
    epv_lvb(2, KWS_C, (uintptr_t)kws_temporal_weights);
    epv_lvb(3, 2 * KWS_C, (uintptr_t)kws_temporal_weights);
  }
  for (int i = KWS_PHONE_FIRST - KWS_PHONE_LONG_Y; i < KWS_T; ++i) {
    const int8_t *frame = frames + i * KWS_C;
    int32_t y = 0, eh = 0, s = 0;
    if (vector) {
      epv_lvb(0, 0, (uintptr_t)frame);
      epv_vdot8(y, 0, 1);
      epv_vdot8(eh, 0, 2);
      epv_vdot8(s, 0, 3);
    } else {
      for (int ch = 0; ch < KWS_C; ++ch) {
        y += frame[ch] * kws_temporal_weights[ch];
        eh += frame[ch] * kws_temporal_weights[KWS_C + ch];
        s += frame[ch] * kws_temporal_weights[2 * KWS_C + ch];
      }
    }
    state[i][0] = y + kws_temporal_bias[0];
    state[i][1] = eh + kws_temporal_bias[1];
    state[i][2] = s + kws_temporal_bias[2];
  }
  int32_t peak = 0;
  for (int i = KWS_PHONE_FIRST; i < KWS_T; ++i) {
    int32_t fast = state[i - KWS_PHONE_SHORT_Y][0];
    int32_t slow = state[i - KWS_PHONE_LONG_Y][0];
    if (state[i - KWS_PHONE_SHORT_EH][1] < fast) fast = state[i - KWS_PHONE_SHORT_EH][1];
    if (state[i - KWS_PHONE_LONG_EH][1] < slow) slow = state[i - KWS_PHONE_LONG_EH][1];
    int32_t best = fast > slow ? fast : slow;
    if (state[i][2] < best) best = state[i][2];
    if (best > peak) peak = best;
  }
  pooled[0] = peak;
  pooled[1] = 0;
}
#elif defined(KWS_TEMPORAL_PHASES)
static void temporal_pool(const int8_t *frames, int32_t *pooled, int vector)
{
  for (int i = 0; i < TEMPORAL_OUTPUTS; ++i) pooled[i] = 0;
  const int stride = KWS_TEMPORAL_PHASE_STEP * KWS_C;
  for (int i = 0; i < KWS_TEMPORAL_CENTRES; ++i) {
    const int centre = KWS_TEMPORAL_FIRST_CENTRE + i * KWS_TEMPORAL_CENTRE_STEP;
    const int8_t *left = frames + centre * KWS_C - stride;
    int32_t *best = pooled + (i / (KWS_TEMPORAL_CENTRES / TEMPORAL_BINS)) * KWS_TEMPORAL_FILTERS;
    if (vector) {
      epv_lvb(0, 0, (uintptr_t)left);
      epv_lvb(1, stride, (uintptr_t)left);
      epv_lvb(2, 2 * stride, (uintptr_t)left);
    }
    for (int filter = 0; filter < KWS_TEMPORAL_FILTERS; ++filter) {
      const int8_t *w = kws_temporal_weights + 3 * KWS_C * filter;
      int32_t score = kws_temporal_bias[filter];
      if (vector) {
        int32_t onset, nucleus, end;
        epv_lvb(3, 0, (uintptr_t)w);
        epv_vdot8(onset, 0, 3);
        epv_lvb(3, KWS_C, (uintptr_t)w);
        epv_vdot8(nucleus, 1, 3);
        epv_lvb(3, 2 * KWS_C, (uintptr_t)w);
        epv_vdot8(end, 2, 3);
        score += onset + nucleus + end;
      } else {
        for (int phase = 0; phase < 3; ++phase)
          for (int channel = 0; channel < KWS_C; ++channel)
            score += left[phase * stride + channel] * w[phase * KWS_C + channel];
      }
      if (score > best[filter]) best[filter] = score;
    }
  }
}
#else
static void temporal_pool(const int8_t *frames, int32_t *pooled, int vector)
{
  const int8_t *window = frames + (KWS_T - KWS_TEMPORAL_FRAMES) * KWS_C;
  for (int i = 0; i < TEMPORAL_OUTPUTS; ++i) pooled[i] = 0;

  if (vector) {
    epv_lvb(0, 0, (uintptr_t)window);
    epv_lvb(1, KWS_C, (uintptr_t)window);
    epv_vsub8(2, 1, 0);
  }
  for (int position = 0; position < KWS_TEMPORAL_FRAMES - 2; ++position) {
    const int8_t *left = window + position * KWS_C;
    int32_t *best = pooled + (position / 8) * KWS_TEMPORAL_FILTERS;
    if (vector) {
      epv_lvb(0, 2 * KWS_C, (uintptr_t)left);
      epv_vsub8(3, 0, 1);
    }
    for (int filter = 0; filter < KWS_TEMPORAL_FILTERS; ++filter) {
      const int8_t *w = kws_temporal_weights + filter * 2 * KWS_C;
      int32_t score = kws_temporal_bias[filter];
      if (vector) {
        int32_t first, second;
        epv_lvb(4, 0, (uintptr_t)w);
        epv_vdot8(first, 2, 4);
        epv_lvb(4, KWS_C, (uintptr_t)w);
        epv_vdot8(second, 3, 4);
        score += first + second;
      } else {
        for (int channel = 0; channel < KWS_C; ++channel) {
          int middle = left[KWS_C + channel];
          score += (middle - left[channel]) * w[channel];
          score += (left[2 * KWS_C + channel] - middle) * w[KWS_C + channel];
        }
      }
      if (score > best[filter]) best[filter] = score;
    }
    if (vector) {

      epv_lvb(1, 2 * KWS_C, (uintptr_t)left);
      epv_vzero(2);
      epv_vadd8(2, 3, 2);
    }
  }
}

#endif

static void temporal_apply(int8_t *scores, const int32_t *pooled)
{
  int32_t score = KWS_TEMPORAL_OFFSET;
  for (int i = 0; i < TEMPORAL_OUTPUTS; ++i) {
    int32_t value = pooled[i] >> KWS_TEMPORAL_POOL_SHIFT;
    score += (value > 127 ? 127 : value) * kws_temporal_readout[i];
  }
#ifndef KWS_TEMPORAL_RESIDUAL_SHIFT
  int32_t rival = -128;
#endif
  for (int i = 0; i < KWS_NCLS; ++i) {
    score += scores[i] * kws_temporal_readout[TEMPORAL_OUTPUTS + i];
#ifndef KWS_TEMPORAL_RESIDUAL_SHIFT
    if (i != KWS_TARGET_CLASS && scores[i] > rival) rival = scores[i];
#endif
  }
#ifdef KWS_TEMPORAL_RESIDUAL_SHIFT
  score = ((score >> KWS_TEMPORAL_SCORE_SHIFT) - KWS_TEMPORAL_RESIDUAL_CENTRE) >>
          KWS_TEMPORAL_RESIDUAL_SHIFT;
#ifdef KWS_TEMPORAL_RESIDUAL_MIN
  if (score < KWS_TEMPORAL_RESIDUAL_MIN) score = KWS_TEMPORAL_RESIDUAL_MIN;
  if (score > KWS_TEMPORAL_RESIDUAL_MAX) score = KWS_TEMPORAL_RESIDUAL_MAX;
#endif
  score += scores[KWS_TARGET_CLASS];
#else
  score = rival + (score >> KWS_TEMPORAL_SCORE_SHIFT);
#endif
  scores[KWS_TARGET_CLASS] = score < -128 ? -128 : score > 127 ? 127 : score;
}

#endif
