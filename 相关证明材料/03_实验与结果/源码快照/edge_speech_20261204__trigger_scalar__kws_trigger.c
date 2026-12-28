#include "kws_trigger.h"
#include "kws_int8.h"
#include "kws_trigger_model.h"

#define WINDOW_FEATURES (KWS_NCLS + 2)

_Static_assert(KWS_NCLS == KWS_TRIGGER_CLASSES, "Trigger model class count");

static int16_t history[KWS_TRIGGER_HISTORY][WINDOW_FEATURES];
static uint8_t started, positives, negatives, cooldown, active;

static int32_t floor_scale(int32_t value)
{
  /* Python's // 64 rounds negative values toward minus infinity. */
  return value >= 0 ? value / 64 : -1 - ((-1 - value) / 64);
}

static void append_window(const int8_t *scores)
{
  int largest = -128, second = -128;
  for (int i = 0; i < KWS_NCLS; ++i) {
    if (i == KWS_TARGET_CLASS) continue;
    if (scores[i] >= largest) {
      second = largest;
      largest = scores[i];
    } else if (scores[i] > second) {
      second = scores[i];
    }
  }
  for (int row = 1; row < KWS_TRIGGER_HISTORY; ++row)
    for (int i = 0; i < WINDOW_FEATURES; ++i)
      history[row - 1][i] = history[row][i];

  int16_t *latest = history[KWS_TRIGGER_HISTORY - 1];
  for (int i = 0; i < KWS_NCLS; ++i) latest[i] = scores[i];
  latest[KWS_NCLS] = scores[KWS_TARGET_CLASS] - largest;
  latest[KWS_NCLS + 1] = scores[KWS_TARGET_CLASS] - second;

  if (!started) {
    for (int row = 0; row < KWS_TRIGGER_HISTORY - 1; ++row)
      for (int i = 0; i < WINDOW_FEATURES; ++i) history[row][i] = latest[i];
    started = 1;
  }
}

static int32_t network_score(void)
{
  int32_t output = KWS_TRIGGER_OUTPUT_BIAS;
  for (int hidden = 0; hidden < KWS_TRIGGER_HIDDEN; ++hidden) {
    const int8_t *weights = kws_trigger_weights + hidden * KWS_TRIGGER_HISTORY * WINDOW_FEATURES;
    int32_t sum = kws_trigger_bias[hidden];
    for (int row = 0; row < KWS_TRIGGER_HISTORY; ++row)
      for (int i = 0; i < WINDOW_FEATURES; ++i) sum += *weights++ * history[row][i];
    if (sum > 0) output += (sum / 64) * kws_trigger_output[hidden];
  }
  return floor_scale(output);
}

uint32_t kws_trigger_update(const int8_t *scores, uint32_t reset)
{
  if (reset) started = positives = negatives = cooldown = active = 0;
  append_window(scores);
  const int32_t margin = network_score();
  if (margin >= KWS_TRIGGER_WEAK_MARGIN) {
    if (positives < KWS_TRIGGER_CONFIRM_WINDOWS) ++positives;
    negatives = 0;
  } else {
    positives = 0;
    if (negatives < KWS_TRIGGER_REARM_WINDOWS) ++negatives;
    if (negatives == KWS_TRIGGER_REARM_WINDOWS) active = 0;
  }
  if (cooldown) --cooldown;
  if (active || cooldown ||
      (margin < KWS_TRIGGER_STRONG_MARGIN && positives < KWS_TRIGGER_CONFIRM_WINDOWS))
    return 0;

  active = 1;
  cooldown = KWS_TRIGGER_HOLDOFF_WINDOWS;
  return 1;
}
