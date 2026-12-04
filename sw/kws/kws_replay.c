/* Prerecorded-audio front end: host sends precomputed [32,16] int8 features.
 * This is not a microphone path.  Packet: "KWS1", u16le length, u8 label,
 * payload, CRC16-CCITT over length+label+payload. */
#include "epv32_hw.h"
#include "kws_int8.h"
#include "kws_runtime.h"
#ifdef EPV32_KWS_GENERATED_DEPTHWISE
#include "kws_depthwise_generated.h"
#endif

#define ACT KWS_ACT
#define PACKET_BYTES (4 + 2 + 1 + ACT + 2)

EPV_SVB_BUF(conv1, ACT) EPV_SVB_BUF(dw1, ACT) EPV_SVB_BUF(pw1, ACT)
EPV_SVB_BUF(dw2, ACT) EPV_SVB_BUF(pw2, ACT)
EPV_SVB_BUF(pool, KWS_POOL_CHANNELS) EPV_SVB_BUF(logits, KWS_NCLS)

static int getc_timeout(uint8_t *out, uint32_t limit)
{
  uint64_t start = epv_rd_cycle();
  while ((*EPV_UART_STATUS & EPV_STATUS_RX_VALID) == 0) {
    if ((uint32_t)(epv_rd_cycle() - start) >= limit) return -1;
  }
  *out = (uint8_t)*EPV_UART_DATA;
  return 0;
}

static uint16_t crc16(const uint8_t *p, int n)
{
  uint16_t crc = 0xFFFF;
  for (int i = 0; i < n; i++) {
    crc ^= (uint16_t)p[i] << 8;
    for (int b = 0; b < 8; b++)
      crc = (crc & 0x8000) ? (uint16_t)((crc << 1) ^ 0x1021) : (uint16_t)(crc << 1);
  }
  return crc;
}

static int argmax8(const int8_t *v, int n)
{
  int best = 0;
  for (int i = 1; i < n; i++) if (v[i] > v[best]) best = i;
  return best;
}

int main(void)
{
  uint8_t packet[PACKET_BYTES];
  epv_puts("KWS_REPLAY_READY prerecorded=1 microphone=0\n");
  for (;;) {
    for (int i = 0; i < PACKET_BYTES; i++)
      if (getc_timeout(&packet[i], 2000000u) != 0) {
        epv_puts("KWS_REPLAY_ERROR timeout\n");
        continue;
      }
    if (packet[0] != 'K' || packet[1] != 'W' || packet[2] != 'S' || packet[3] != '1') {
      epv_puts("KWS_REPLAY_ERROR magic\n");
      continue;
    }
    unsigned len = (unsigned)packet[4] | ((unsigned)packet[5] << 8);
    uint16_t got = (uint16_t)(packet[PACKET_BYTES - 2]
                            | ((uint16_t)packet[PACKET_BYTES - 1] << 8));
    uint16_t want = crc16(packet + 4, PACKET_BYTES - 6);
    if (len != ACT || got != want) {
      epv_puts("KWS_REPLAY_ERROR frame\n");
      continue;
    }
    const int8_t *x = (const int8_t *)(packet + 7);
    kws_conv1d_epv(x, kws_w_conv1, kws_b_conv1, kws_m_conv1, KWS_S_CONV1, KWS_T, 3, conv1);
#ifdef EPV32_KWS_GENERATED_DEPTHWISE
    at_kws_dw1(conv1, dw1);
#else
    kws_depthwise_epv(conv1, kws_w_dw1, kws_b_dw1, kws_m_dw1, KWS_S_DW1, KWS_T, dw1);
#endif
    kws_conv1d_epv(dw1, kws_w_pw1, kws_b_pw1, kws_m_pw1, KWS_S_PW1, KWS_T, 1, pw1);
#ifdef EPV32_KWS_GENERATED_DEPTHWISE
    at_kws_dw2(pw1, dw2);
#else
    kws_depthwise_epv(pw1, kws_w_dw2, kws_b_dw2, kws_m_dw2, KWS_S_DW2, KWS_T, dw2);
#endif
    kws_conv1d_epv(dw2, kws_w_pw2, kws_b_pw2, kws_m_pw2, KWS_S_PW2, KWS_T, 1, pw2);
    kws_avgpool_epv(pw2, KWS_T, pool);
    kws_fc_epv(pool, kws_w_fc, kws_b_fc, kws_m_fc, KWS_S_FC, KWS_NCLS, logits);
    int cls = argmax8(logits, KWS_NCLS);
    epv_puts("KWS_REPLAY class="); epv_putu((uint32_t)cls);
    epv_puts(" target="); epv_putu(cls == KWS_TARGET_CLASS ? 1u : 0u);
    epv_puts(" label="); epv_putu(packet[6]); epv_puts("\n");
  }
}
