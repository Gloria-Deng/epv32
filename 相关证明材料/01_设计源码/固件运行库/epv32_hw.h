/* epv32_hw.h -- EPV32 SoC 裸机寄存器定义与 EPV 自定义指令 .insn intrinsic；编码真源见 rtl/epv32_defs.vh。 */
#ifndef EPV32_HW_H
#define EPV32_HW_H

#include <stdint.h>

#define EPV_RAM_BASE      0x80000000u
#define EPV_RAM_SIZE      0x00040000u
#define EPV_STACK_TOP     (EPV_RAM_BASE + EPV_RAM_SIZE)

#define EPV_UART_DATA     ((volatile uint32_t *)0x90000000u)
#define EPV_UART_STATUS   ((volatile uint32_t *)0x90000004u)
#define EPV_UART_DIV      ((volatile uint32_t *)0x90000008u)
#define EPV_TIMER_MTIME   ((volatile uint32_t *)0x90010000u)
#define EPV_TIMER_MTIMEHI ((volatile uint32_t *)0x90010004u)
#define EPV_TIMER_CMP     ((volatile uint32_t *)0x90010008u)
#define EPV_TIMER_CMPHI   ((volatile uint32_t *)0x9001000Cu)
#define EPV_SYSC_COMMIT   ((volatile uint32_t *)0x90020000u)
#define EPV_SYSC_SYSID    ((volatile uint32_t *)0x90020008u)
#define EPV_SYSC_GPIO     ((volatile uint32_t *)0x9002000Cu)

#define EPV_STATUS_TX_IDLE  1u
#define EPV_STATUS_RX_VALID 2u

#define CSR_MSTATUS   0x300
#define CSR_MISA      0x301
#define CSR_MIE       0x304
#define CSR_MTVEC     0x305
#define CSR_MSCRATCH  0x340
#define CSR_MEPC      0x341
#define CSR_MCAUSE    0x342
#define CSR_MTVAL     0x343
#define CSR_MIP       0x344
#define CSR_MCYCLE    0xB00
#define CSR_MCYCLEH   0xB80
#define CSR_MINSTRET  0xB02
#define CSR_MINSTRETH 0xB82
#define CSR_VCFG      0x7C0
#define CSR_EPV_PROFILE_MEM_WORDS   0x7C1
#define CSR_EPV_PROFILE_DOT_OPS     0x7C2
#define CSR_EPV_PROFILE_MAC_OPS     0x7C3
#define CSR_EPV_PROFILE_ACTIVE_LANES 0x7C4
#define CSR_EPV_PROFILE_TOTAL_LANES 0x7C5
#define CSR_EPV_PROFILE_STALL_CYCLES 0x7C6
#define CSR_EPV_PROFILE_TRAPS       0x7C7
#define CSR_EPV_PROFILE_RESET       0x7C8

#define MSTATUS_MIE   (1u << 3)
#define MSTATUS_MPIE  (1u << 7)
#define MIE_MTIP      (1u << 7)
#define MIE_MSIP      (1u << 3)

#define VCFG_S(x)     ((((uint32_t)(x)) & 0x3Fu) << 0)
#define VCFG_RB(x)    ((((uint32_t)(x)) & 0xFFu) << 8)
#define VCFG_RND      (1u << 16)
#define VCFG_SAT      (1u << 17)

static inline uint32_t epv_rd_csr(uint16_t a) {
  uint32_t v;

  __asm__ volatile ("csrr %0, %1" : "=r"(v) : "i"(a));
  return v;
}
static inline void epv_wr_csr(uint16_t a, uint32_t v) {
  __asm__ volatile ("csrw %0, %1" :: "i"(a), "r"(v) : "memory");
}
static inline void epv_profile_reset(void) {
  epv_wr_csr(CSR_EPV_PROFILE_RESET, 1u);
}
static inline uint64_t epv_rd_cycle(void) {
  uint32_t lo, hi, hi2;
  do { hi = epv_rd_csr(CSR_MCYCLEH); lo = epv_rd_csr(CSR_MCYCLE);
       hi2 = epv_rd_csr(CSR_MCYCLEH); } while (hi != hi2);
  return ((uint64_t)hi << 32) | lo;
}
static inline uint64_t epv_rd_instret(void) {
  uint32_t lo, hi, hi2;
  do { hi = epv_rd_csr(CSR_MINSTRETH); lo = epv_rd_csr(CSR_MINSTRET);
       hi2 = epv_rd_csr(CSR_MINSTRETH); } while (hi != hi2);
  return ((uint64_t)hi << 32) | lo;
}

#define epv_lvb(vd, off, rs1) \
  __asm__ volatile (".insn r 0x0B, 0, 0, x0, %0, x" #vd \
                    :: "r"((uint32_t)((uint32_t)(rs1) + (uint32_t)(off))) : "memory")

#define epv_svb(vs3, off, rs1) \
  __asm__ volatile (".insn r 0x0B, 1, 0, x0, %0, x" #vs3 \
                    :: "r"((uint32_t)((uint32_t)(rs1) + (uint32_t)(off))) : "memory")

#define EPV_SVB_TAIL 16
#define EPV_SVB_BUF(name, n) \
  int8_t name[(n) + EPV_SVB_TAIL]; \
  EPV_SVB_HAS_TAIL(name, n)
#define EPV_SVB_HAS_TAIL(name, n) \
  _Static_assert(sizeof(name) >= (n) + EPV_SVB_TAIL, \
                 "EPV.SVB 16-byte tail group would run past this buffer");

#define epv_mvx(vd, rs1) \
  __asm__ volatile (".insn r 0x0B, 2, 0, x" #vd ", %0, x0" :: "r"(rs1) : "memory")

#define epv_xmv(rd, vs2) \
  __asm__ volatile (".insn r 0x0B, 3, 0, %0, x0, x" #vs2 : "=r"(rd))

#define epv_cfg(rs1) \
  __asm__ volatile (".insn r 0x0B, 4, 0, x0, %0, x0" :: "r"(rs1) : "memory")

#define epv_cfgr(rd) \
  __asm__ volatile (".insn r 0x0B, 5, 0, %0, x0, x0" : "=r"(rd))

#define epv_vdot8(rd, vs1, vs2) \
  __asm__ volatile (".insn r 0x2B, 0, 1, %0, x" #vs1 ", x" #vs2 : "=r"(rd))
#define epv_vmac4(vd, vs1, vs2) \
  __asm__ volatile (".insn r 0x2B, 0, 2, x" #vd ", x" #vs1 ", x" #vs2 ::: "memory")
#define epv_vmac4s(vd, rs1, vs2) \
  __asm__ volatile (".insn r 0x2B, 0, 13, x" #vd ", %0, x" #vs2 :: "r"(rs1) : "memory")
#define epv_vadd8(vd, vs1, vs2) \
  __asm__ volatile (".insn r 0x2B, 0, 3, x" #vd ", x" #vs1 ", x" #vs2 ::: "memory")
#define epv_vreq4(vd, vs1, vs2) \
  __asm__ volatile (".insn r 0x2B, 0, 4, x" #vd ", x" #vs1 ", x" #vs2 ::: "memory")
#define epv_vreq4_relu(vd, vs1, vs2) \
  __asm__ volatile (".insn r 0x2B, 0, 14, x" #vd ", x" #vs1 ", x" #vs2 ::: "memory")
#define epv_vmax8(vd, vs1, vs2) \
  __asm__ volatile (".insn r 0x2B, 0, 5, x" #vd ", x" #vs1 ", x" #vs2 ::: "memory")
#define epv_vrelu8(vd, vs1) \
  __asm__ volatile (".insn r 0x2B, 0, 6, x" #vd ", x" #vs1 ", x0" ::: "memory")
#define epv_vsra4(vd, vs1) \
  __asm__ volatile (".insn r 0x2B, 0, 7, x" #vd ", x" #vs1 ", x0" ::: "memory")
#define epv_vzero(vd) \
  __asm__ volatile (".insn r 0x2B, 0, 8, x" #vd ", x0, x0" ::: "memory")
#define epv_vpool2(vd, vs1) \
  __asm__ volatile (".insn r 0x2B, 0, 9, x" #vd ", x" #vs1 ", x0" ::: "memory")
#define epv_vsub8(vd, vs1, vs2) \
  __asm__ volatile (".insn r 0x2B, 0, 10, x" #vd ", x" #vs1 ", x" #vs2 ::: "memory")
#define epv_vmin8(vd, vs1, vs2) \
  __asm__ volatile (".insn r 0x2B, 0, 11, x" #vd ", x" #vs1 ", x" #vs2 ::: "memory")

#define epv_vdot2t(vd, vs1, vs2) \
  __asm__ volatile (".insn r 0x2B, 0, 12, x" #vd ", x" #vs1 ", x" #vs2 ::: "memory")

void epv_putc(char c);
void epv_puts(const char *s);
void epv_putu(uint32_t v);
void epv_putu64(uint64_t v);
void epv_puti(int32_t v);
void epv_putx(uint32_t v);
void epv_exit(int code);

#endif
