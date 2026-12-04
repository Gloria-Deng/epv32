#ifndef KWS_AUTOTILE_H
#define KWS_AUTOTILE_H
#include <stdint.h>

/* Firmware side of results/bench/kws/autotile.json.  The JSON is the external
 * AutoTile contract; this header is the static-plan ABI used on EPV32. */
#define KWS_TILE_TIME 1u
#define KWS_TILE_CHANNEL 16u
#define KWS_TILE_KERNEL 3u
#define KWS_ALIGN_BYTES 4u
#define KWS_SVB_TAIL_BYTES 16u

typedef enum {
  KWS_OP_CONV1D = 1,
  KWS_OP_GLOBAL_AVG_POOL1D = 2,
  KWS_OP_FC = 3
} kws_op_t;

typedef struct {
  const char *name;
  kws_op_t op;
  uint16_t input_length;
  uint16_t output_length;
  uint8_t channels;
  uint8_t kernel;
  uint8_t groups;
  uint8_t relu;
} kws_layer_plan_t;

typedef struct {
  const char *schema;
  uint8_t vector_lanes;
  uint8_t alignment_bytes;
  uint8_t svb_tail_bytes;
  const kws_layer_plan_t *layers;
  uint8_t layer_count;
} kws_plan_t;

const kws_plan_t *kws_autotile_plan(void);
#endif
