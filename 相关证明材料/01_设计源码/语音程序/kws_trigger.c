#include "kws_trigger.h"
#include "epv32_hw.h"
#include "kws_int8.h"
#include "kws_trigger_model.h"

#ifdef KWS_TRIGGER_HISTORY
#define SCORE_LANES 16

_Static_assert(KWS_NCLS == KWS_TRIGGER_CLASSES && KWS_TRIGGER_HISTORY == 3, "Trigger model shape");

static struct {
  int8_t scores[SCORE_LANES];
  int16_t gap[2];
} history[KWS_TRIGGER_HISTORY] __attribute__((aligned(4)));
static uint8_t started;

static int32_t floor_scale(int32_t value)
{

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
    history[row - 1] = history[row];

  const int latest = KWS_TRIGGER_HISTORY - 1;
  for (int i = 0; i < KWS_NCLS; ++i) history[latest].scores[i] = scores[i];
  history[latest].gap[0] = scores[KWS_TARGET_CLASS] - largest;
  history[latest].gap[1] = scores[KWS_TARGET_CLASS] - second;

  if (!started) {
    for (int row = 0; row < latest; ++row) history[row] = history[latest];
    started = 1;
  }
}

static int32_t network_score(void)
{
  epv_lvb(0, 0, (uintptr_t)history[0].scores);
  epv_lvb(1, 0, (uintptr_t)history[1].scores);
  epv_lvb(2, 0, (uintptr_t)history[2].scores);

  int32_t output = KWS_TRIGGER_OUTPUT_BIAS;
  for (int hidden = 0; hidden < KWS_TRIGGER_HIDDEN; ++hidden) {
    const int8_t *weights = kws_trigger_score_weights + hidden * KWS_TRIGGER_HISTORY * SCORE_LANES;
    const int8_t *gap_weights = kws_trigger_gap_weights + hidden * KWS_TRIGGER_HISTORY * 2;
    int32_t first, second, third;
    epv_lvb(3, 0, (uintptr_t)weights);
    epv_vdot8(first, 0, 3);
    epv_lvb(3, SCORE_LANES, (uintptr_t)weights);
    epv_vdot8(second, 1, 3);
    epv_lvb(3, 2 * SCORE_LANES, (uintptr_t)weights);
    epv_vdot8(third, 2, 3);
    int32_t sum = kws_trigger_bias[hidden] + first + second + third;

    for (int row = 0; row < KWS_TRIGGER_HISTORY; ++row)
      sum += gap_weights[row * 2] * history[row].gap[0] + gap_weights[row * 2 + 1] * history[row].gap[1];
    if (sum > 0) output += (sum / 64) * kws_trigger_output[hidden];
  }
  return floor_scale(output);
}

#else
static int32_t score_margin(const int8_t *scores)
{
  int largest = -128;
  for (int i = 0; i < KWS_NCLS; ++i) {
    if (i != KWS_TARGET_CLASS && scores[i] > largest) largest = scores[i];
  }
  return scores[KWS_TARGET_CLASS] - largest;
}
#endif

static uint8_t positives, negatives, cooldown, active;
#ifdef KWS_TRIGGER_CONFIRMATION_SPAN
static uint8_t recent_positive;
#endif

uint32_t kws_trigger_update(const int8_t *scores, uint32_t reset)
{
  if (reset) positives = negatives = cooldown = active = 0;
#ifdef KWS_TRIGGER_HISTORY
  if (reset) started = 0;
#endif
#ifdef KWS_TRIGGER_CONFIRMATION_SPAN
  if (reset) recent_positive = 0;
#endif
#ifdef KWS_TRIGGER_HISTORY
  append_window(scores);
  const int32_t margin = network_score();
#else
  const int32_t margin = score_margin(scores);
#endif
  if (margin >= KWS_TRIGGER_WEAK_MARGIN) {
    if (positives < KWS_TRIGGER_CONFIRM_WINDOWS) ++positives;
    negatives = 0;
  } else {
    positives = 0;
    if (negatives < KWS_TRIGGER_REARM_WINDOWS) ++negatives;
    if (negatives == KWS_TRIGGER_REARM_WINDOWS) active = 0;
  }
  if (cooldown) --cooldown;
#ifdef KWS_TRIGGER_CONFIRMATION_SPAN
  recent_positive = ((recent_positive << 1) | (margin >= KWS_TRIGGER_WEAK_MARGIN)) & 7;
  const int confirmed = (recent_positive & 1) && (recent_positive & 6);
#else
  const int confirmed = positives >= KWS_TRIGGER_CONFIRM_WINDOWS;
#endif
  if (active || cooldown ||
      (margin < KWS_TRIGGER_STRONG_MARGIN && !confirmed))
    return 0;

  active = 1;
  cooldown = KWS_TRIGGER_HOLDOFF_WINDOWS;
  return 1;
}
