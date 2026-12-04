/* EPV32 telemetry v1 wire codec. C11, header-only, no libc allocation.
 * Frame: D3 9A | version:u8 | flags:u8 | seq:u16le | length:u16le=60
 *       | payload[60] | CRC16-CCITT-FALSE:u16le (over bytes 2..67).
 * Payload offsets and valid-mask bits are mirrored by tools/profiler/codec.py.
 */
#ifndef EPV32_TELEMETRY_FMT_H
#define EPV32_TELEMETRY_FMT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define EPV32_T_VERSION 1u
#define EPV32_T_FRAME_SIZE 70u
#define EPV32_T_PAYLOAD_SIZE 60u
#define EPV32_T_MAGIC0 0xd3u
#define EPV32_T_MAGIC1 0x9au

enum epv32_t_metric_bit {
    EPV32_T_CYCLES = 0, EPV32_T_INSTRET = 1, EPV32_T_EPV_MEM = 2,
    EPV32_T_MAC = 3, EPV32_T_STALL = 4, EPV32_T_ACTIVE = 5,
    EPV32_T_TOTAL = 6, EPV32_T_TOP1 = 7, EPV32_T_LOGITS = 8,
    EPV32_T_POWER = 9
};

typedef struct {
    uint8_t mode, layer;
    uint16_t valid_mask;
    uint32_t cycles, instret, epv_mem_cycles, mac_ops, stall_cycles;
    uint32_t active_lanes, total_lanes, top1;
    int32_t logits[4];
    uint32_t power_mw;
    bool hardware_live, synthetic, activity_valid;
} epv32_telemetry;

_Static_assert(sizeof(epv32_telemetry) >= 56u, "unexpected telemetry layout");

static inline uint16_t epv32_t_get16(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}
static inline uint32_t epv32_t_get32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static inline void epv32_t_put16(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8);
}
static inline void epv32_t_put32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8);
    p[2] = (uint8_t)(v >> 16); p[3] = (uint8_t)(v >> 24);
}
static inline uint16_t epv32_t_crc16(const uint8_t *p, size_t n) {
    uint16_t crc = 0xffffu;
    for (size_t i = 0; i < n; ++i) {
        crc ^= (uint16_t)((uint16_t)p[i] << 8);
        for (unsigned b = 0; b < 8; ++b)
            crc = (uint16_t)((crc & 0x8000u) ? ((crc << 1) ^ 0x1021u) : (crc << 1));
    }
    return crc;
}

/* Returns 0 on success, -1 on bad magic/version/length/CRC/reserved bits. */
static inline int epv32_t_decode(const uint8_t *f, size_t n, epv32_telemetry *out) {
    if (!f || !out || n != EPV32_T_FRAME_SIZE) return -1;
    if (f[0] != EPV32_T_MAGIC0 || f[1] != EPV32_T_MAGIC1 ||
        f[2] != EPV32_T_VERSION || f[3] != 0u || epv32_t_get16(f + 6) != 60u ||
        epv32_t_crc16(f + 2, 66u) != epv32_t_get16(f + 68)) return -1;
    const uint8_t *p = f + 8;
    memset(out, 0, sizeof(*out));
    out->mode = p[0]; out->layer = p[1]; out->valid_mask = epv32_t_get16(p + 2);
    const uint8_t *u = p + 4;
    out->cycles = epv32_t_get32(u); out->instret = epv32_t_get32(u + 4);
    out->epv_mem_cycles = epv32_t_get32(u + 8); out->mac_ops = epv32_t_get32(u + 12);
    out->stall_cycles = epv32_t_get32(u + 16); out->active_lanes = epv32_t_get32(u + 20);
    out->total_lanes = epv32_t_get32(u + 24); out->top1 = epv32_t_get32(u + 28);
    for (unsigned i = 0; i < 4; ++i) out->logits[i] = (int32_t)epv32_t_get32(u + 32 + i * 4);
    out->power_mw = epv32_t_get32(u + 48);
    out->hardware_live = p[56] != 0; out->synthetic = p[57] != 0;
    out->activity_valid = p[58] != 0;
    if ((out->valid_mask & 0xfc00u) || p[59] != 0 ||
        p[56] > 1u || p[57] > 1u || p[58] > 1u || out->mode > 2u) return -1;
    if ((out->valid_mask & (1u << EPV32_T_ACTIVE)) &&
        (out->valid_mask & (1u << EPV32_T_TOTAL)) && out->active_lanes > out->total_lanes) return -1;
    if ((out->valid_mask & (1u << EPV32_T_STALL)) &&
        (out->valid_mask & (1u << EPV32_T_CYCLES)) && out->stall_cycles > out->cycles) return -1;
    return 0;
}

/* Encode exactly 70 bytes into caller storage. Missing counters are zero with
 * their valid bits clear; never advertise a default/estimate as measured. */
static inline void epv32_t_encode(uint8_t f[EPV32_T_FRAME_SIZE], uint16_t seq,
                                  const epv32_telemetry *t) {
    f[0] = EPV32_T_MAGIC0; f[1] = EPV32_T_MAGIC1; f[2] = EPV32_T_VERSION; f[3] = 0;
    epv32_t_put16(f + 4, seq); epv32_t_put16(f + 6, 60);
    uint8_t *p = f + 8;
    memset(p, 0, 60); p[0] = t->mode; p[1] = t->layer;
    epv32_t_put16(p + 2, t->valid_mask);
    epv32_t_put32(p + 4, t->cycles); epv32_t_put32(p + 8, t->instret);
    epv32_t_put32(p + 12, t->epv_mem_cycles); epv32_t_put32(p + 16, t->mac_ops);
    epv32_t_put32(p + 20, t->stall_cycles); epv32_t_put32(p + 24, t->active_lanes);
    epv32_t_put32(p + 28, t->total_lanes); epv32_t_put32(p + 32, t->top1);
    for (unsigned i = 0; i < 4; ++i) epv32_t_put32(p + 36 + i * 4, (uint32_t)t->logits[i]);
    epv32_t_put32(p + 52, t->power_mw);
    p[56] = t->hardware_live; p[57] = t->synthetic; p[58] = t->activity_valid;
    epv32_t_put16(f + 68, epv32_t_crc16(f + 2, 66));
}

typedef struct {
    uint8_t buffer[EPV32_T_FRAME_SIZE];
    size_t used;
    uint16_t next_seq;
    bool allow_resync;
} epv32_stream_decoder;

static inline void epv32_stream_init(epv32_stream_decoder *d, uint16_t next_seq,
                                     bool allow_resync) {
    memset(d, 0, sizeof(*d)); d->next_seq = next_seq; d->allow_resync = allow_resync;
}
/* Feed arbitrarily small chunks. Returns 1 for an accepted frame, 0 for more
 * input/skipped prefix, -1 for CRC/header/sequence failure. On failure next_seq
 * is unchanged, so the caller must stop rather than hallucinate recovery. */
static inline int epv32_stream_feed(epv32_stream_decoder *d, const uint8_t *p,
                                    size_t n, epv32_telemetry *out) {
    while (n) {
        if (d->used < 2) {
            d->buffer[d->used++] = *p++; --n;
            if (d->used == 1 && d->buffer[0] != EPV32_T_MAGIC0) d->used = 0;
            else if (d->used == 2 && d->buffer[1] != EPV32_T_MAGIC1) d->used = 1;
            continue;
        }
        size_t take = EPV32_T_FRAME_SIZE - d->used;
        if (take > n) take = n;
        memcpy(d->buffer + d->used, p, take); d->used += take; p += take; n -= take;
        if (d->used < EPV32_T_FRAME_SIZE) continue;
        uint16_t seq = epv32_t_get16(d->buffer + 4);
        if (epv32_t_decode(d->buffer, EPV32_T_FRAME_SIZE, out)) return -1;
        d->used = 0;
        unsigned distance = (uint16_t)(seq - d->next_seq);
        if (distance && (!d->allow_resync || distance < 0x8000u)) return -1;
        if (distance) continue; /* resume: discard an explicitly old prefix */
        d->next_seq = (uint16_t)(d->next_seq + 1u);
        return 1;
    }
    return 0;
}
static inline int epv32_stream_finish(const epv32_stream_decoder *d) {
    return d->used ? -1 : 0;
}
#endif
