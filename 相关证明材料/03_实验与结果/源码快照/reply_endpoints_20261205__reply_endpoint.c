#include <stdint.h>
#include "reply_weights.h"

#ifdef EPV32_REPLY_VECTOR
#include "epv32_hw.h"
#endif

void reply_endpoint_logits(const int8_t *features, int32_t *logits)
{
    int8_t hidden[16] __attribute__((aligned(16)));
#ifdef EPV32_REPLY_VECTOR
    /* The RISC-V caller passes the aligned feature packet. */
    epv_lvb(0, 0, (uintptr_t)features);
    epv_lvb(1, 16, (uintptr_t)features);
    epv_lvb(2, 32, (uintptr_t)features);
    epv_lvb(3, 48, (uintptr_t)features);
#endif
    for (int unit = 0; unit < 16; ++unit) {
        const int8_t *weight = reply_input_weights + unit * 64;
        int32_t value = reply_input_bias[unit];
#ifdef EPV32_REPLY_VECTOR
        int32_t partial;
        epv_lvb(4, 0, (uintptr_t)weight);
        epv_vdot8(partial, 0, 4);
        value += partial;
        epv_lvb(4, 16, (uintptr_t)weight);
        epv_vdot8(partial, 1, 4);
        value += partial;
        epv_lvb(4, 32, (uintptr_t)weight);
        epv_vdot8(partial, 2, 4);
        value += partial;
        epv_lvb(4, 48, (uintptr_t)weight);
        epv_vdot8(partial, 3, 4);
        value += partial;
#else
        for (int i = 0; i < 64; ++i)
            value += features[i] * weight[i];
#endif
        value = value > 0 ? value >> REPLY_HIDDEN_SHIFT : 0;
        hidden[unit] = value > 127 ? 127 : value;
    }
#ifdef EPV32_REPLY_VECTOR
    epv_lvb(0, 0, (uintptr_t)hidden);
#endif
    for (int label = 0; label < 4; ++label) {
        const int8_t *weight = reply_output_weights + label * 16;
        int32_t value = reply_output_bias[label];
#ifdef EPV32_REPLY_VECTOR
        int32_t partial;
        epv_lvb(4, 0, (uintptr_t)weight);
        epv_vdot8(partial, 0, 4);
        value += partial;
#else
        for (int i = 0; i < 16; ++i)
            value += hidden[i] * weight[i];
#endif
        logits[label] = value;
    }
}
