/* Keyword inference and layer-by-layer comparison of scalar C and EPV32. */
#include "epv32_hw.h"
#include "kws_int8.h"
#include "kws_runtime.h"
#ifdef EPV32_KWS_TRIGGER
#include "kws_trigger.h"
#endif
#ifdef EPV32_KWS_GENERATED_DEPTHWISE
#include "kws_depthwise_generated.h"
#endif

#define ACT KWS_ACT
#ifdef EPV32_KWS_TEMPORAL
#include "kws_temporal.h"
#endif
#ifdef EPV32_KWS_SUFFIX
#include "kws_suffix.h"
#endif

#define NLAYER 5

#ifdef EPV32_RESIDENT_KWS
#define KWS_BUFFER(name, size) static EPV_SVB_BUF(name, size)
#else
#define KWS_BUFFER(name, size) EPV_SVB_BUF(name, size)
#endif
static int8_t input[ACT] __attribute__((aligned(4)));
KWS_BUFFER(conv1r, ACT) KWS_BUFFER(conv1e, ACT)
KWS_BUFFER(dw1r, ACT) KWS_BUFFER(dw1e, ACT)
KWS_BUFFER(pw1r, ACT) KWS_BUFFER(pw1e, ACT)
KWS_BUFFER(dw2r, ACT) KWS_BUFFER(dw2e, ACT)
KWS_BUFFER(pw2r, ACT) KWS_BUFFER(pw2e, ACT)
KWS_BUFFER(poolr, KWS_POOL_CHANNELS) KWS_BUFFER(poole, KWS_POOL_CHANNELS)
KWS_BUFFER(lgr, KWS_NCLS) KWS_BUFFER(lge, KWS_NCLS)
#undef KWS_BUFFER

static uint64_t ref_cyc[7], epv_cyc[7], ref_ins[7], epv_ins[7];
static uint64_t c0, c1, i0, i1;
#define T_START() do { c0 = epv_rd_cycle(); i0 = epv_rd_instret(); } while (0)
#define T_END(cy, ins) do { c1 = epv_rd_cycle(); i1 = epv_rd_instret(); \
                            cy += c1 - c0; ins += i1 - i0; } while (0)

static uint32_t layer_bad, expected_bad, top1r, top1e, argmax_agree;
static uint32_t target_n, target_miss_r, target_miss_e;
static uint32_t non_n, false_r, false_e;

static int32_t bytesum(const int8_t *v, int n)
{
  int32_t s = 0;
  for (int i = 0; i < n; i++) s += v[i];
  return s;
}

static int argmax8(const int8_t *v, int n)
{
  int best = 0;
  for (int i = 1; i < n; i++) if (v[i] > v[best]) best = i;
  return best;
}

static void cmp_layer(const char *tag, int s, int li,
                      const int8_t *a, const int8_t *b, int n)
{
  int bad = 0;
  for (int i = 0; i < n; i++) if (a[i] != b[i]) bad++;
  int32_t ar = bytesum(a, n), be = bytesum(b, n);
  epv_puts("LAYER_SUM "); epv_putu((uint32_t)s); epv_putc(' ');
  epv_puts(tag); epv_putc(' '); epv_puti(ar); epv_putc(' ');
  epv_puti(be); epv_puts(" bad="); epv_putu((uint32_t)bad); epv_puts("\n");
  layer_bad += (uint32_t)bad;
  if (ar != kws_expected_lsum[s * KWS_NLAYERS + li]) expected_bad++;
  if (be != kws_expected_lsum[s * KWS_NLAYERS + li]) expected_bad++;
}

static void run_ref(void)
{
  T_START();
  kws_conv1d_ref(input, kws_w_conv1, kws_b_conv1, kws_m_conv1,
                 KWS_S_CONV1, KWS_T, 3, conv1r);
  T_END(ref_cyc[0], ref_ins[0]);
  T_START();
  kws_depthwise_ref(conv1r, kws_w_dw1, kws_b_dw1, kws_m_dw1,
                    KWS_S_DW1, KWS_T, dw1r);
  T_END(ref_cyc[1], ref_ins[1]);
  T_START();
  kws_conv1d_ref(dw1r, kws_w_pw1, kws_b_pw1, kws_m_pw1,
                 KWS_S_PW1, KWS_T, 1, pw1r);
  T_END(ref_cyc[2], ref_ins[2]);
  T_START();
  kws_depthwise_ref(pw1r, kws_w_dw2, kws_b_dw2, kws_m_dw2,
                    KWS_S_DW2, KWS_T, dw2r);
  T_END(ref_cyc[3], ref_ins[3]);
  T_START();
  kws_conv1d_ref(dw2r, kws_w_pw2, kws_b_pw2, kws_m_pw2,
                 KWS_S_PW2, KWS_T, 1, pw2r);
  T_END(ref_cyc[4], ref_ins[4]);
  T_START();
#ifdef EPV32_KWS_TEMPORAL
  int32_t temporal[TEMPORAL_OUTPUTS];
#if (defined(KWS_TEMPORAL_PHASES) || defined(KWS_TEMPORAL_PHONE_ORDER)) && !defined(KWS_TEMPORAL_PW2_PHASES)
  temporal_pool(pw1r, temporal, 0);
#else
  temporal_pool(pw2r, temporal, 0);
#endif
#endif
  kws_avgpool_ref(pw2r, KWS_T, poolr);
  T_END(ref_cyc[5], ref_ins[5]);
  T_START();
  kws_fc_ref(poolr, kws_w_fc, kws_b_fc, kws_m_fc, KWS_S_FC, KWS_NCLS, lgr);
#ifdef EPV32_KWS_TEMPORAL
  temporal_apply(lgr, temporal);
#endif
  T_END(ref_cyc[6], ref_ins[6]);
}

static void run_epv(const int8_t *features)
{
  T_START();
  kws_conv1d_epv(features, kws_w_conv1, kws_b_conv1, kws_m_conv1,
                 KWS_S_CONV1, KWS_T, 3, conv1e);
  T_END(epv_cyc[0], epv_ins[0]);
  T_START();
#ifdef EPV32_KWS_GENERATED_DEPTHWISE
  at_kws_dw1(conv1e, dw1e);
#else
  kws_depthwise_epv(conv1e, kws_w_dw1, kws_b_dw1, kws_m_dw1,
                    KWS_S_DW1, KWS_T, dw1e);
#endif
  T_END(epv_cyc[1], epv_ins[1]);
  T_START();
  kws_conv1d_epv(dw1e, kws_w_pw1, kws_b_pw1, kws_m_pw1,
                 KWS_S_PW1, KWS_T, 1, pw1e);
  T_END(epv_cyc[2], epv_ins[2]);
  T_START();
#ifdef EPV32_KWS_GENERATED_DEPTHWISE
  at_kws_dw2(pw1e, dw2e);
#else
  kws_depthwise_epv(pw1e, kws_w_dw2, kws_b_dw2, kws_m_dw2,
                    KWS_S_DW2, KWS_T, dw2e);
#endif
  T_END(epv_cyc[3], epv_ins[3]);
  T_START();
  kws_conv1d_epv(dw2e, kws_w_pw2, kws_b_pw2, kws_m_pw2,
                 KWS_S_PW2, KWS_T, 1, pw2e);
  T_END(epv_cyc[4], epv_ins[4]);
  T_START();
#ifdef EPV32_KWS_TEMPORAL
  int32_t temporal[TEMPORAL_OUTPUTS];
#if (defined(KWS_TEMPORAL_PHASES) || defined(KWS_TEMPORAL_PHONE_ORDER)) && !defined(KWS_TEMPORAL_PW2_PHASES)
  temporal_pool(pw1e, temporal, 1);
#else
  temporal_pool(pw2e, temporal, 1);
#endif
#endif
#if defined(EPV32_KWS_SUFFIX) && defined(KWS_SUFFIX_SECOND_WEIGHTS)
  const int32_t suffix = kws_suffix_pool();
#endif
  kws_avgpool_epv(pw2e, KWS_T, poole);
  T_END(epv_cyc[5], epv_ins[5]);
  T_START();
  kws_fc_epv(poole, kws_w_fc, kws_b_fc, kws_m_fc, KWS_S_FC, KWS_NCLS, lge);
#ifdef EPV32_KWS_TEMPORAL
  temporal_apply(lge, temporal);
#endif
#if defined(EPV32_KWS_SUFFIX) && defined(KWS_SUFFIX_SECOND_WEIGHTS)
  if (kws_suffix_in_range(lge)) kws_suffix_apply_value(lge, suffix);
#endif
  T_END(epv_cyc[6], epv_ins[6]);
}

#ifdef EPV32_PYNQ_KWS
extern const int8_t __stack_top[];
#define KWS_CLASSIFY_ONLY (1u << 4)
#define KWS_CONTINUOUS (KWS_CLASSIFY_ONLY | 1u)
#define KWS_REQUEST (*(const volatile uint32_t *)0x90020018u)
#define KWS_COMPLETE (*(volatile uint32_t *)0x9002001cu)
#define KWS_RESULT ((volatile uint32_t *)0x90020020u)
#define KWS_RESET_TRIGGER (1u << 31)

#if defined(EPV32_KWS_REPLY) && !defined(EPV32_RESIDENT_KWS)
#define KWS_REPLY_MODE (KWS_CLASSIFY_ONLY | 2u)
#define KWS_REPLY_VERIFY_MODE (KWS_CLASSIFY_ONLY | 3u)

extern void reply_endpoint_logits(const int8_t *, int32_t *);

static void reply_request(void)
{
  const uint32_t started = (uint32_t)epv_rd_cycle();
  for (int row = 0; row < 8; ++row) {
    int32_t logits[4];
    reply_endpoint_logits(__stack_top + 64 * row, logits);
    int32_t rival = logits[1];
    for (int k = 2; k < 4; ++k)
      if (logits[k] > rival) rival = logits[k];
    KWS_RESULT[1 + row] = (uint32_t)(logits[0] - rival);
  }
  KWS_RESULT[0] = (uint32_t)epv_rd_cycle() - started;
}
#endif

static const char kws_stream_protocol[] __attribute__((used)) = "EPV32_KWS_STREAM_V1";

static uint64_t total_cycles(const uint64_t *cycles)
{
  uint64_t total = 0;
  for (int i = 0; i < KWS_NLAYERS; ++i) total += cycles[i];
  return total;
}

#ifdef EPV32_RESIDENT_KWS
void epv32_keyword_request(void)
#else
static void epv32_keyword_request(void)
#endif
{
  for (int i = 0; i < KWS_NLAYERS; ++i) {
    epv_cyc[i] = 0;
    epv_ins[i] = 0;
  }
  run_epv(__stack_top);
#if defined(EPV32_KWS_SUFFIX) && !defined(KWS_SUFFIX_SECOND_WEIGHTS)
  uint64_t started_suffix = epv_rd_cycle();
  apply_kws_suffix(lge);
  epv_cyc[6] += epv_rd_cycle() - started_suffix;
#endif
  KWS_RESULT[0] = (uint32_t)total_cycles(epv_cyc);
  for (int i = 0; i < KWS_NCLS; i += 4) {
    uint32_t word = 0;
    for (int byte = 0; byte < 4; ++byte)
      word |= (uint32_t)(uint8_t)lge[i + byte] << (8 * byte);
    KWS_RESULT[1 + i / 4] = word;
  }
}

#ifndef EPV32_RESIDENT_KWS
static void run_continuous(void)
{
  uint32_t last_request = 0;
  for (;;) {
    const uint32_t request = KWS_REQUEST;
    if (request == last_request) continue;
#ifdef EPV32_KWS_REPLY
    const uint32_t mode = *EPV_SYSC_GPIO;
    if (mode == KWS_REPLY_MODE) {
      reply_request();
      KWS_COMPLETE = request;
      last_request = request;
      continue;
    }
#endif
    epv32_keyword_request();
#ifdef EPV32_KWS_TRIGGER
#ifdef EPV32_KWS_REPLY
    if (mode != KWS_REPLY_VERIFY_MODE) {
#endif
    uint64_t started = epv_rd_cycle();
    uint32_t fired = kws_trigger_update(lge, request & KWS_RESET_TRIGGER);
    uint32_t cycles = (uint32_t)(epv_rd_cycle() - started);
    KWS_RESULT[4] = fired;
    KWS_RESULT[5] = cycles;
#ifdef EPV32_KWS_REPLY
    }
#endif
#endif
    KWS_COMPLETE = request;
    last_request = request;
  }
}

static unsigned differences(const int8_t *ref, const int8_t *epv, int length)
{
  unsigned count = 0;
  for (int i = 0; i < length; ++i) count += ref[i] != epv[i];
  return count;
}

static void print_mode(const char *mode, const uint64_t *cycles, const int8_t *scores)
{
  epv_puts("MODE "); epv_puts(mode);
  epv_puts(" cycles="); epv_putu64(total_cycles(cycles));
  epv_puts(" top1="); epv_putu((uint32_t)argmax8(scores, KWS_NCLS));
  epv_puts("\n");
}

int main(void)
{
  const uint32_t mode = *EPV_SYSC_GPIO;
#ifdef EPV32_KWS_REPLY
  if (mode == KWS_REPLY_MODE || mode == KWS_REPLY_VERIFY_MODE) run_continuous();
#endif
  if (mode == KWS_CONTINUOUS) run_continuous();
  const int compare = (mode & KWS_CLASSIFY_ONLY) == 0;
  for (int i = 0; i < ACT; ++i) input[i] = __stack_top[i];
  if (compare) run_ref();
  run_epv(input);
  if (compare) print_mode("SCALAR", ref_cyc, lgr);
  print_mode("EPV", epv_cyc, lge);
  unsigned count = 0;
  if (compare) {
    epv_puts("KWS_DEPTHWISE_CYCLES="); epv_putu64(epv_cyc[1]);
    epv_putc(' '); epv_putu64(epv_cyc[3]); epv_putc('\n');
    epv_puts("KWS_LAYER_CYCLES=");
    for (int i = 0; i < KWS_NLAYERS; ++i) {
      if (i) epv_putc(' ');
      epv_putu64(epv_cyc[i]);
    }
    epv_putc('\n');
    count = differences(conv1r, conv1e, ACT) + differences(dw1r, dw1e, ACT)
        + differences(pw1r, pw1e, ACT) + differences(dw2r, dw2e, ACT)
        + differences(pw2r, pw2e, ACT) + differences(poolr, poole, KWS_POOL_CHANNELS)
        + differences(lgr, lge, KWS_NCLS);
    epv_puts("KWS_DIFF="); epv_putu(count); epv_putc('\n');
  }
  epv_puts("KWS_LOGITS=");
  for (int i = 0; i < KWS_NCLS; ++i) {
    if (i) epv_putc(' ');
    epv_puti(lge[i]);
  }
  epv_puts("\n");
  return count != 0;
}
#endif
#else
int main(void)
{
  uint64_t macs_per = (uint64_t)KWS_T * KWS_C * 3 * KWS_C
                    + (uint64_t)KWS_T * KWS_C * 3
                    + (uint64_t)KWS_T * KWS_C * KWS_C
                    + (uint64_t)KWS_T * KWS_C * 3
                    + (uint64_t)KWS_T * KWS_C * KWS_C
                    + (uint64_t)KWS_NCLS * KWS_POOL_CHANNELS;
  uint64_t macs = macs_per * KWS_NSIM;
  uint32_t weight_bytes = sizeof(kws_w_conv1) + sizeof(kws_w_dw1)
                        + sizeof(kws_w_pw1) + sizeof(kws_w_dw2)
                        + sizeof(kws_w_pw2) + sizeof(kws_w_fc);
  epv_puts("KWS_BENCH_BEGIN\n");
  for (int s = 0; s < KWS_NSIM; s++) {
    for (int i = 0; i < ACT; i++) input[i] = kws_input[s * ACT + i];
    epv_puts("SAMPLE_BEGIN "); epv_putu((uint32_t)s); epv_puts("\n");
    run_ref();
    epv_puts("SAMPLE_REF_DONE "); epv_putu((uint32_t)s);
    epv_puts(" cyc="); epv_putu64(ref_cyc[0] + ref_cyc[1] + ref_cyc[2]
                                  + ref_cyc[3] + ref_cyc[4] + ref_cyc[5] + ref_cyc[6]);
    epv_puts("\n");
    run_epv(input);
    epv_puts("SAMPLE_EPV_DONE "); epv_putu((uint32_t)s); epv_puts("\n");
    cmp_layer("conv1", s, 0, conv1r, conv1e, ACT);
    cmp_layer("dw1", s, 1, dw1r, dw1e, ACT);
    cmp_layer("pw1", s, 2, pw1r, pw1e, ACT);
    cmp_layer("dw2", s, 3, dw2r, dw2e, ACT);
    cmp_layer("pw2", s, 4, pw2r, pw2e, ACT);
    cmp_layer("pool", s, 5, poolr, poole, KWS_POOL_CHANNELS);
    cmp_layer("logits", s, 6, lgr, lge, KWS_NCLS);
    for (int j = 0; j < KWS_NCLS; j++)
      if (lgr[j] != kws_expected_logits[s * KWS_NCLS + j]) expected_bad++;
    int ar = argmax8(lgr, KWS_NCLS), ae = argmax8(lge, KWS_NCLS);
    int label = kws_labels[s];
    if (ar == label) top1r++;
    if (ae == label) top1e++;
    if (ar == ae && ar == kws_expected_pred[s]) argmax_agree++;
    if (label == KWS_TARGET_CLASS) {
      target_n++;
      if (ar != KWS_TARGET_CLASS) target_miss_r++;
      if (ae != KWS_TARGET_CLASS) target_miss_e++;
    } else {
      non_n++;
      if (ar == KWS_TARGET_CLASS) false_r++;
      if (ae == KWS_TARGET_CLASS) false_e++;
    }
    epv_puts("SAMPLE "); epv_putu((uint32_t)s);
    epv_puts(" label="); epv_putu((uint32_t)label);
    epv_puts(" ref="); epv_putu((uint32_t)ar);
    epv_puts(" epv="); epv_putu((uint32_t)ae);
    epv_puts(" logitsum="); epv_puti(bytesum(lgr, KWS_NCLS)); epv_puts("\n");
  }

  epv_puts("NSAMP "); epv_putu(KWS_NSIM);
  epv_puts("\nMACS "); epv_putu64(macs);
  epv_puts("\nWEIGHT_BYTES "); epv_putu(weight_bytes);
  epv_puts("\nTOP1_REF "); epv_putu(top1r);
  epv_puts("\nTOP1_EPV "); epv_putu(top1e);
  epv_puts("\nTARGET_N "); epv_putu(target_n);
  epv_puts("\nTARGET_MISS_REF "); epv_putu(target_miss_r);
  epv_puts("\nTARGET_MISS_EPV "); epv_putu(target_miss_e);
  epv_puts("\nNON_TARGET_N "); epv_putu(non_n);
  epv_puts("\nNON_TARGET_FALSE_REF "); epv_putu(false_r);
  epv_puts("\nNON_TARGET_FALSE_EPV "); epv_putu(false_e);
  epv_puts("\nARGMAX_AGREE "); epv_putu(argmax_agree);
  epv_puts("\nLAYER_MISMATCH "); epv_putu(layer_bad);
  epv_puts("\nEXPECTED_MISMATCH "); epv_putu(expected_bad);
  for (int l = 0; l < 7; l++) {
    epv_puts("\nREF_CYC_"); epv_putu((uint32_t)l); epv_putc(' '); epv_putu64(ref_cyc[l]);
    epv_puts("\nEPV_CYC_"); epv_putu((uint32_t)l); epv_putc(' '); epv_putu64(epv_cyc[l]);
    epv_puts("\nREF_INST_"); epv_putu((uint32_t)l); epv_putc(' '); epv_putu64(ref_ins[l]);
    epv_puts("\nEPV_INST_"); epv_putu((uint32_t)l); epv_putc(' '); epv_putu64(epv_ins[l]);
  }
  epv_puts("\nKWS_BENCH_DONE\n");
  if (layer_bad || expected_bad || argmax_agree != KWS_NSIM)
    epv_exit(100 + (int)((layer_bad + expected_bad) % 100u));
  epv_exit(0);
  return 0;
}
#endif
