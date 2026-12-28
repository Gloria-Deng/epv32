#include <stdint.h>
#include "road_head.h"

static int road_shift8(int value)
{
  return value >= 0 ? value / 8 : -(((-value) + 7) / 8);
}

int road_classify_c(const int8_t *pooled, int16_t *scores)
{
  int32_t vote[3];
  for (int c = 0; c < 3; ++c) vote[c] = road_b[c];
  for (int i = 0; i < 128; ++i)
    for (int c = 0; c < 3; ++c) vote[c] += (int32_t)pooled[i] * road_w[c * 128 + i];
  if (vote[2] > vote[0] && vote[2] > vote[1]) return 10;
  int car_value = scores[1] + road_shift8(vote[0]);
  int truck_value = scores[9] + road_shift8(vote[1]);
  if (car_value > 127) car_value = 127;
  if (car_value < -128) car_value = -128;
  if (truck_value > 127) truck_value = 127;
  if (truck_value < -128) truck_value = -128;
  scores[1] = (int16_t)car_value;
  scores[9] = (int16_t)truck_value;
  int best = 0;
  for (int c = 1; c < 10; ++c) if (scores[c] > scores[best]) best = c;
  return best;
}
