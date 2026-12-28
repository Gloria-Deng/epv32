#!/usr/bin/env python3
# -*- coding: utf-8 -*-


"""epv_iss.py -- EPV32 黄金参考指令集模拟器（RV32IM + Zicsr + EPV 扩展），用于与 RTL 逐条退休轨迹比对。"""

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import sys

__all__ = ["ISS", "StepResult", "Result", "Trap", "SimHalt",
           "ADDR_RAM_BASE", "ADDR_UART_BASE", "ADDR_TIMER_BASE",
           "ADDR_SYSC_BASE"]


MIRROR_RTL_DECODE_BUGS = False
MIRROR_RTL_BRANCH_OPERAND_BUG = False
MIRROR_RTL_MTVEC_MODE_BIT = False
EPV_MEM_ADDR_STRIDE_X4 = True
EPV_MEM_IMM_UNUSED = True
EPV_IMM_ZERO_EXTENDS = True


SUPPORT_MISALIGNED = True


ADDR_OK_OLDED_ALIGNMENT = False


OP_LUI, OP_AUIPC, OP_JAL, OP_JALR, OP_BRANCH, OP_LOAD, OP_STORE = (
    0x37, 0x17, 0x6F, 0x67, 0x63, 0x03, 0x23)
OP_OPIMM, OP_OP, OP_FENCE, OP_SYSTEM, OP_CUSTOM0, OP_CUSTOM1 = (
    0x13, 0x33, 0x0F, 0x73, 0x0B, 0x2B)


ALU_ADD, ALU_SUB, ALU_SLL, ALU_SLT, ALU_SLTU, ALU_XOR = 0, 1, 2, 3, 4, 5
ALU_SRL, ALU_SRA, ALU_OR, ALU_AND, ALU_MUL, ALU_DIV = 6, 7, 8, 9, 10, 11
ALU_PASS = 15


ADDR_RAM_BASE, ADDR_RAM_LAST = 0x8000_0000, 0x8003_FFFF
ADDR_UART_BASE, ADDR_UART_LAST = 0x9000_0000, 0x9000_003F
ADDR_TIMER_BASE, ADDR_TIMER_LAST = 0x9001_0000, 0x9001_003F
ADDR_SYSC_BASE, ADDR_SYSC_LAST = 0x9002_0000, 0x9002_003F

UART_OF_DATA, UART_OF_STATUS, UART_OF_DIV = 0x0, 0x4, 0x8
TMR_OF_MTIME, TMR_OF_MTIMEHI, TMR_OF_CMP, TMR_OF_CMPHI = 0x0, 0x4, 0x8, 0xC
SYSC_OF_COMMIT, SYSC_OF_CTRL, SYSC_OF_SYSID = 0x0, 0x4, 0x8
SYSC_SYSID = 0xE01C_9A53


EXC_IAFAIL_ALIGN, EXC_IAF, EXC_ILLEGAL, EXC_BREAK = 0, 1, 2, 3
EXC_LAMF, EXC_LAF, EXC_SAMF, EXC_SAF, EXC_ECM = 4, 5, 6, 7, 11
EXC_NAMES = {0: "instr-address-misaligned", 1: "instr-access-fault",
             2: "illegal-instruction", 3: "breakpoint",
             4: "load-address-misaligned", 5: "load-access-fault",
             6: "store-address-misaligned", 7: "store-access-fault",
             11: "ecall-from-machine-mode"}
IRQ_NAMES = {3: "machine-software-interrupt", 7: "machine-timer-interrupt",
             11: "machine-external-interrupt"}


def imm_bad_spec(op, f3, f7):
    return (op == OP_OPIMM) and ((f3 == 1 and f7 != 0x00) or
                                 (f3 == 5 and f7 not in (0x00, 0x20)))


def md_bad_spec(op, f3, f7):
    return False


def imm_bad_rtl(op, f3, f7):
    return imm_bad_spec(op, f3, f7)


def md_bad_rtl(op, f3, f7):
    return md_bad_spec(op, f3, f7)


def imm_bad_legacy(op, f3, f7):
    return (op == OP_OPIMM) and (f3 == 1 or (f3 == 5 and ((f7 >> 5) & 1))
                                 or (f3 == 6 and ((f7 >> 5) & 1)))


def md_bad_legacy(op, f3, f7):
    return (op == OP_OP) and (f7 == 0x01) and \
        not ((f3 <= 3) or (f3 == 6) or (f3 == 7))

MISA_VALUE = 0x4000_1200
IMPID_VALUE = 0x0000_0003


PMP_N = 4
PMPCFG_WARL = 0x3F
PMPADDR_WARL = 0x3FFF_FFFF
MCNTINHIBIT_WARL = 0x5
CSR_COUNTER = (0xB00, 0xB80, 0xB02, 0xB82)
CSR_VCFG = 0x7C0
EPV_VRF_WORDS = 20


EPV_F3_LVB, EPV_F3_SVB, EPV_F3_MVX = 0, 1, 2
EPV_F3_XMV, EPV_F3_CFG, EPV_F3_CFGR = 3, 4, 5
EPV_F7_VDOT8, EPV_F7_VMAC4, EPV_F7_VADD8, EPV_F7_VREQ4 = 1, 2, 3, 4
EPV_F7_VMAX8, EPV_F7_VRELU8, EPV_F7_VSRA4, EPV_F7_VZERO = 5, 6, 7, 8
EPV_F7_VPOOL2, EPV_F7_VSUB8, EPV_F7_VMIN8, EPV_F7_VDOT2T = 9, 10, 11, 12
EPV_F7_VMAC4S = 13
EPV_F7_VREQ4_RELU = 14
EPV_C0_F3_OK = frozenset(range(6))
EPV_C1_F7_OK = frozenset(range(1, 15))


EPV_RD_VEC_C0 = frozenset((EPV_F3_MVX,))
EPV_RS2_VEC_C0 = frozenset((EPV_F3_LVB, EPV_F3_SVB, EPV_F3_XMV))
EPV_RD_VEC_C1 = frozenset((EPV_F7_VDOT2T, EPV_F7_VMAC4S, EPV_F7_VREQ4_RELU)) | frozenset((EPV_F7_VMAC4, EPV_F7_VADD8, EPV_F7_VSUB8, EPV_F7_VMAX8,
                           EPV_F7_VMIN8, EPV_F7_VREQ4, EPV_F7_VRELU8, EPV_F7_VSRA4,
                           EPV_F7_VZERO, EPV_F7_VPOOL2))
EPV_RS2_VEC_C1 = frozenset((EPV_F7_VMAC4S, EPV_F7_VMAC4, EPV_F7_VADD8, EPV_F7_VSUB8, EPV_F7_VMAX8,
                            EPV_F7_VMIN8, EPV_F7_VREQ4, EPV_F7_VDOT2T, EPV_F7_VREQ4_RELU))
EPV_RS1_VEC_C1 = frozenset((EPV_F7_VDOT2T, EPV_F7_VREQ4_RELU)) | frozenset((EPV_F7_VMAC4, EPV_F7_VADD8, EPV_F7_VSUB8, EPV_F7_VMAX8,
                            EPV_F7_VMIN8, EPV_F7_VREQ4, EPV_F7_VRELU8, EPV_F7_VSRA4,
                            EPV_F7_VPOOL2))

MASK32 = 0xFFFF_FFFF
MASK64 = 0xFFFF_FFFF_FFFF_FFFF
MASK128 = (1 << 128) - 1


def u32(v):
    return v & MASK32


def s32(v):
    v &= MASK32
    return v - (1 << 32) if v >> 31 else v


def u64(v):
    return v & MASK64


def s64(v):
    v &= MASK64
    return v - (1 << 64) if v >> 63 else v


def s8(v):
    v &= 0xFF
    return v - 256 if v >> 7 else v


def sext(v, bits):
    m = (1 << bits) - 1
    v &= m
    return v - (1 << bits) if (v >> (bits - 1)) & 1 else v


def v_lane_i8(vec, i):
    return s8(vec >> (8 * i))


def v_lane_w(vec, j):
    return s32(vec >> (32 * j))


def v_put_byte(vec, i, b):
    return (vec & ~(0xFF << (8 * i))) | ((b & 0xFF) << (8 * i))


def v_put_word(vec, j, w):
    return (vec & ~(MASK32 << (32 * j))) | ((w & MASK32) << (32 * j))


def sat8_9(v, sat):
    if sat and v > 127:
        return 0x7F
    if sat and v < -128:
        return 0x80
    return v & 0xFF


def sat8_64(v):
    if v > 127:
        return 0x7F
    if v < -128:
        return 0x80
    return v & 0xFF


def trunc_div(a, b):
    q = abs(a) // abs(b)
    return q if (a < 0) == (b < 0) else -q


class SimHalt(Exception):

    def __init__(self, value, step=None):
        super().__init__("SYSC COMMIT value=0x%08x" % (value & MASK32))
        self.value = value & MASK32
        self.step = step


class Trap(object):

    __slots__ = ("cause", "is_irq", "tval", "pc", "target", "name")

    def __init__(self, cause, is_irq, tval, pc, target):
        self.cause = cause & 0x1F
        self.is_irq = bool(is_irq)
        self.tval = tval & MASK32
        self.pc = pc & MASK32
        self.target = target & MASK32
        self.name = (IRQ_NAMES if self.is_irq else EXC_NAMES).get(
            self.cause, "cause-%d" % self.cause)

    @property
    def mcause(self):
        return ((1 << 31) if self.is_irq else 0) | self.cause

    def __repr__(self):
        return ("Trap(%s cause=%d is_irq=%s tval=0x%08x pc=0x%08x -> 0x%08x)"
                % (self.name, self.cause, self.is_irq, self.tval, self.pc,
                   self.target))


class StepResult(object):

    __slots__ = ("pc", "instr", "rd", "wdata", "mem_addr", "mem_wdata",
                 "mem_be", "stores", "bus_stores", "loads", "trap", "next_pc", "retired",
                 "vregs_written", "vcfg", "vcfg_written", "uart_bytes",
                 "halt", "kind", "csr_addr", "csr_old", "cycles", "epv")

    def __init__(self):
        self.pc = 0
        self.instr = 0
        self.rd = None
        self.wdata = None
        self.mem_addr = None
        self.mem_wdata = None
        self.mem_be = None
        self.stores = []
        self.bus_stores = []
        self.loads = []
        self.trap = None
        self.next_pc = 0
        self.retired = False
        self.vregs_written = []
        self.vcfg = 0
        self.vcfg_written = False
        self.uart_bytes = b""
        self.halt = None
        self.kind = ""
        self.csr_addr = None
        self.csr_old = None
        self.cycles = 0
        self.epv = False

    def __repr__(self):
        if self.trap:
            return "Step(pc=0x%08x instr=0x%08x TRAP %s)" % (
                self.pc, self.instr, self.trap)
        out = ["Step(pc=0x%08x instr=0x%08x" % (self.pc, self.instr)]
        if self.rd is not None:
            out.append("x%d=0x%08x" % (self.rd, self.wdata))
        for a, d, b in self.stores:
            out.append("mem[0x%08x]=0x%08x/be=%x" % (a, d, b))
        for a, d, b in self.bus_stores:
            out.append("bus[0x%08x]=0x%08x/be=%x" % (a, d, b))
        for v in self.vregs_written:
            out.append("v%d=<128b>" % v)
        if self.vcfg_written:
            out.append("vcfg=0x%08x" % self.vcfg)
        out.append("-> 0x%08x)" % self.next_pc)
        return " ".join(out)


class Result(object):

    __slots__ = ("passed", "testnum", "n_instr", "uart_text", "halt_reason",
                 "commit_value", "trap")

    def __init__(self, passed, testnum, n_instr, uart_text, halt_reason,
                 commit_value=None, trap=None):
        self.passed = bool(passed)
        self.testnum = testnum
        self.n_instr = n_instr
        self.uart_text = uart_text
        self.halt_reason = halt_reason
        self.commit_value = commit_value
        self.trap = trap

    def __repr__(self):
        return ("Result(passed=%s testnum=%s n_instr=%d halt=%s uart=%r)"
                % (self.passed, self.testnum, self.n_instr, self.halt_reason,
                   self.uart_text))


class _Dec(object):

    __slots__ = ("opcode", "f3", "f7", "rd", "rs1", "rs2", "imm_i", "imm_s",
                 "imm_b", "imm_u", "imm_j", "sys_code", "illegal",
                 "reg_write", "mem_read", "mem_write", "is_md", "is_epv",
                 "is_csr", "is_jmp", "is_br", "wr_pc4", "jal_is",
                 "do_ebreak", "do_ecall", "do_mret", "do_wfi", "alu_op",
                 "a_pc", "a_immu", "b_imm", "md_op", "imm", "is_c0",
                 "epv_illegal")

    def __init__(self):
        self.illegal = False
        self.reg_write = self.mem_read = self.mem_write = False
        self.is_md = self.is_epv = self.is_csr = False
        self.is_jmp = self.is_br = self.wr_pc4 = self.jal_is = False
        self.do_ebreak = self.do_ecall = self.do_mret = self.do_wfi = False
        self.alu_op = ALU_ADD
        self.a_pc = self.a_immu = self.b_imm = False
        self.md_op = 0
        self.imm = 0
        self.is_c0 = False
        self.epv_illegal = False


class ISS(object):

    def __init__(self, ram_words=65536, enable_epv=True, tmac_enable=True, requant_relu_enable=False):
        self.ram_words = ram_words
        self.enable_epv = enable_epv
        self.tmac_enable = tmac_enable
        self.requant_relu_enable = requant_relu_enable
        self.regs = [0] * 32
        self.vregs = [0] * EPV_VRF_WORDS
        self.vcfg = 0
        self.ram = {}
        self.uart_tx = bytearray()
        self.uart_div = 434
        self.mtimecmp = MASK64
        self.mtime_bias = 0
        self.cycle = 0
        self.n_instr = 0
        self.mcountinhibit = 0
        self.pmpcfg = [0] * PMP_N
        self.pmpaddr = [0] * PMP_N
        self.pc = ADDR_RAM_BASE
        self.mstatus = self.mie = self.mtvec = 0
        self.mscratch = self.mepc = self.mcause = self.mtval = 0
        self.irq_soft = False
        self.irq_ext = False
        self._exact_cycles = True
        self.cycles_per_step = 1
        self._cycle_model = None
        self._init_clock_state()
        self.steps = 0
        self._commit_req = None
        self.reset(ADDR_RAM_BASE)

    def _init_clock_state(self):


        self._last_ex = None
        self._prev = None


        self._u_run = False
        self._u_sh = 0x3FF
        self._u_cnt = 0
        self._u_bit = 0
        self._u_byte = 0
        self._u_start = False
        self._u_clk = 0

        self._mcyc_touched = False
        self._mcyc_base = 0
        self._mcyc_land = 0
        self._mcyc_frozen = False

        self._cur_cross = False
        self._cur_memop = False
        self._cur_redirect = False
        self._cur_load_rd = None
        self._plan = None
        self._cur_ex = 0


    def reset(self, start_pc):
        self.pc = start_pc & MASK32
        self.regs = [0] * 32
        self.vregs = [0] * EPV_VRF_WORDS
        self.vcfg = 0
        self.uart_tx = bytearray()
        self.uart_div = 434
        self.mtimecmp = MASK64
        self.mtime_bias = 0
        self.cycle = 0
        self.n_instr = 0
        self.steps = 0
        self.mcountinhibit = 0
        self.pmpcfg = [0] * PMP_N
        self.pmpaddr = [0] * PMP_N
        self.mstatus = self.mie = self.mtvec = 0
        self.mscratch = self.mepc = self.mcause = self.mtval = 0
        self.irq_soft = self.irq_ext = False
        self._commit_req = None
        self._init_clock_state()

    def set_cycle_model(self, fn):
        self._cycle_model = fn
        self._exact_cycles = fn is None

    def _get_cps(self):
        return self._cps

    def _set_cps(self, v):
        self._cps = v
        self._exact_cycles = self._exact_cycles and (v == 1)

    cycles_per_step = property(_get_cps, _set_cps,
                               doc="flat per-step charge; != 1 switches the "
                                   "ISS to legacy cycle accounting")


    def _uart_edge(self, wr_byte=None):
        c = self._u_clk
        start, run = self._u_start, self._u_run
        cnt, bit, sh, tbyte = self._u_cnt, self._u_bit, self._u_sh, self._u_byte
        div = self.uart_div if self.uart_div else 1
        if wr_byte is not None:
            self._u_byte = wr_byte & 0xFF
            self._u_start = True
        else:
            self._u_start = False
        if start and not run:
            self._u_sh = 0x200 | ((tbyte & 0xFF) << 1)
            self._u_run = True
            self._u_cnt = 0
            self._u_bit = 0
        elif run:
            if cnt == div - 1:
                self._u_sh = 0x200 | (sh >> 1)
                self._u_cnt = 0
                if bit == 9:
                    self._u_run = False
                else:
                    self._u_bit = bit + 1
            else:
                self._u_cnt = cnt + 1
        self._u_clk = c + 1

    def _uart_sync(self, target):
        t = max(0, int(target))
        while self._u_clk < t:
            self._uart_edge()

    @property
    def _tx_idle(self):
        return not self._u_run

    def _mcycle_now(self):
        if not self._mcyc_touched:
            return u64(self.cycle)
        if self._mcyc_frozen:
            return u64(self._mcyc_base)
        return u64(self._mcyc_base + max(0, self.cycle - self._mcyc_land))

    def _mcycle_write(self, addr, data, ex_cycle):
        cur = int(self._mcycle_now())
        if addr == 0xB00:
            val = (cur & 0xFFFF_FFFF_0000_0000) | (data & MASK32)
        else:
            val = (cur & MASK32) | ((data & MASK32) << 32)
        self._mcyc_touched = True
        self._mcyc_frozen = False
        self._mcyc_base = u64(val)
        self._mcyc_land = ex_cycle + 1

    def _mcycle_inhibit(self, data, ex_cycle):
        if data & 1 and not self._mcyc_frozen:

            self._mcyc_touched = True
            self._mcyc_base = u64(int(self._mcycle_now()) + 1)
            self._mcyc_land = ex_cycle + 1
            self._mcyc_frozen = True
        elif not (data & 1) and self._mcyc_frozen:
            self._mcyc_land = ex_cycle + 1
            self._mcyc_frozen = False
        self._mcyc_touched = self._mcyc_touched or bool(data & 1)


    @staticmethod
    def _uses_rs1(d):
        op = d.opcode
        return (op in (OP_OP, OP_OPIMM, OP_BRANCH, OP_LOAD, OP_STORE, OP_JALR)
                or (op == OP_SYSTEM and d.f3 != 0 and not (d.f3 & 4))
                or op in (OP_CUSTOM0, OP_CUSTOM1))

    @staticmethod
    def _uses_rs2(d):
        op = d.opcode
        return (op in (OP_OP, OP_BRANCH, OP_STORE)
                or (op == OP_SYSTEM and d.f3 != 0 and not (d.f3 & 4))
                or op in (OP_CUSTOM0, OP_CUSTOM1))

    def _place_ex(self, d):
        if self._prev is None:

            L, redirect, load_rd, cross, memop = 1, False, None, False, False
        else:
            p = self._prev
            L = p["last"]
            redirect, load_rd = p["redirect"], p["load_rd"]
            cross, memop = p["cross"], p["memop"]


        fe = L + 3 if redirect else L + 1
        if not redirect and load_rd is not None and (
                (self._uses_rs1(d) and d.rs1 == load_rd)
                or (self._uses_rs2(d) and d.rs2 == load_rd)):
            fe += 1
        is_div = d.is_md and d.md_op in (4, 5, 6, 7)
        is_move = (d.is_epv and d.is_c0
                   and d.f3 in (EPV_F3_LVB, EPV_F3_SVB))
        if is_div:


            last = fe + 32
            return {"active": last, "fe": fe, "g0": 0, "last": last}, last
        if is_move:


            g0 = 0
            if memop and not redirect:
                g0 = sum(1 for c in ([L + 1] + ([L + 2] if cross else []))
                         if c >= fe)
            last = fe + g0 + 3
            return {"active": last, "fe": fe, "g0": g0, "last": last}, last


        active = fe + (1 if (cross and not redirect) else 0)
        return {"active": active, "fe": active, "g0": 0, "last": active}, active

    def _record_prev(self, plan):
        self._prev = {
            "last": plan["last"],
            "redirect": bool(self._cur_redirect),
            "load_rd": self._cur_load_rd,
            "cross": bool(self._cur_cross),
            "memop": bool(self._cur_memop),
        }

    def load_image(self, base_addr, data):
        a = base_addr & MASK32
        for i, b in enumerate(data):
            addr = (a + i) & MASK32
            w = (addr >> 2) & (self.ram_words - 1)
            sh = (addr & 3) * 8
            cur = self.ram.get(w, 0)
            self.ram[w] = u32((cur & ~(0xFF << sh)) | ((b & 0xFF) << sh))


    @staticmethod
    def _in(a, lo, hi):
        return lo <= a <= hi

    def addr_ok(self, a):
        a &= MASK32
        if ADDR_OK_OLDED_ALIGNMENT and (a & 3):
            return False
        return (self._in(a, ADDR_RAM_BASE, ADDR_RAM_LAST)
                or self._in(a, ADDR_UART_BASE, ADDR_UART_LAST)
                or self._in(a, ADDR_TIMER_BASE, ADDR_TIMER_LAST)
                or self._in(a, ADDR_SYSC_BASE, ADDR_SYSC_LAST))

    def _pmp_match(self, k, a):
        cfg = self.pmpcfg[k]
        mode = (cfg >> 4) & 3
        a2 = (a & MASK32) >> 2
        addr = self.pmpaddr[k] & PMPADDR_WARL
        if mode == 0:
            return False
        if mode == 1:
            lo = 0 if k == 0 else (self.pmpaddr[k-1] & PMPADDR_WARL)
            return lo <= a2 < addr
        if mode == 2:
            return a2 == addr
        mask = (addr ^ u32(addr + 1)) & PMPADDR_WARL
        return ((a2 ^ addr) & ((~mask) & PMPADDR_WARL)) == 0

    def _pmp_deny(self, a, want):
        found = False
        any_lock = False
        deny = False
        for k in range(PMP_N):
            cfg = self.pmpcfg[k]
            if cfg & 1:
                any_lock = True
            if not found and self._pmp_match(k, a):
                found = True
                if cfg & 1:
                    deny = not bool(cfg & (2 if want == 1 else 4))
        if not found and any_lock:
            deny = True
        return deny

    def _ram_peek(self, a):
        return self.ram.get((a >> 2) & (self.ram_words - 1), 0)

    def _fetch(self, a):
        return self._ram_peek(a)

    def _read_word(self, a):
        a &= MASK32
        off = a & 0x3F
        if self._in(a, ADDR_UART_BASE, ADDR_UART_LAST):
            if off == UART_OF_DATA:
                return 0
            if off == UART_OF_STATUS:
                self._uart_sync(self.cycle)
                return 1 if self._tx_idle else 0
            if off == UART_OF_DIV:
                return self.uart_div & MASK32
            return 0
        if self._in(a, ADDR_TIMER_BASE, ADDR_TIMER_LAST):
            m = self.mtime
            if off == TMR_OF_MTIME:
                return m & MASK32
            if off == TMR_OF_MTIMEHI:
                return (m >> 32) & MASK32
            if off == TMR_OF_CMP:
                return self.mtimecmp & MASK32
            if off == TMR_OF_CMPHI:
                return (self.mtimecmp >> 32) & MASK32
            return 0
        if self._in(a, ADDR_SYSC_BASE, ADDR_SYSC_LAST):
            return SYSC_SYSID if off == SYSC_OF_SYSID else 0
        return self._ram_peek(a)

    def _write_word(self, a, data, be):
        a &= MASK32
        data &= MASK32
        off = a & 0x3F
        if self._in(a, ADDR_UART_BASE, ADDR_UART_LAST):
            if off == UART_OF_DATA:
                b = data & 0xFF
                self._uart_sync(self.cycle)
                self._uart_edge(b)
                self.cycle += 1
                self.uart_tx.append(b)
                return bytes((b,))
            if off == UART_OF_DIV:
                d = data & 0xFFFF
                self._uart_sync(self.cycle)
                self._uart_edge()
                self.cycle += 1
                self.uart_div = 1 if d == 0 else d
            return b""
        if self._in(a, ADDR_TIMER_BASE, ADDR_TIMER_LAST):


            m_now = u64(self.mtime + 1)
            if off in (TMR_OF_MTIME, TMR_OF_MTIMEHI):
                if off == TMR_OF_MTIME:
                    m = u64((m_now & 0xFFFF_FFFF_0000_0000) | data)
                else:
                    m = u64((m_now & MASK32) | ((data & MASK32) << 32))
                self.cycle += 1
                self.mtime_bias = u64(m - self.cycle)
            elif off == TMR_OF_CMP:
                self.mtimecmp = u64((self.mtimecmp & ~MASK32) | data)
            elif off == TMR_OF_CMPHI:
                self.mtimecmp = u64((self.mtimecmp & MASK32)
                                    | ((data & MASK32) << 32))
            return b""
        if self._in(a, ADDR_SYSC_BASE, ADDR_SYSC_LAST):

            if off == SYSC_OF_COMMIT:
                self._commit_req = data
            return b""
        w = (a >> 2) & (self.ram_words - 1)
        cur = self.ram.get(w, 0)
        new = cur
        for i in range(4):
            if (be >> i) & 1:
                sh = i * 8
                new = u32((new & ~(0xFF << sh)) | (((data >> sh) & 0xFF) << sh))
        self.ram[w] = new
        return b""


    @property
    def mtime(self):
        return u64(self.cycle + self.mtime_bias)

    @property
    def timer_pending(self):
        return self.mtime >= self.mtimecmp

    @property
    def mip(self):
        v = 0
        if self.irq_soft:
            v |= 1 << 3
        if self.timer_pending:
            v |= 1 << 7
        if self.irq_ext:
            v |= 1 << 11
        return v


    def _csr_read(self, addr):
        addr &= 0xFFF
        if addr == 0x300:
            return self.mstatus & 0x1888
        if addr == 0x301:
            return MISA_VALUE
        if addr == 0x304:
            return self.mie
        if addr == 0x305:
            return self.mtvec
        if addr == 0x340:
            return self.mscratch
        if addr == 0x341:
            return self.mepc
        if addr == 0x342:
            return self.mcause
        if addr == 0x343:
            return self.mtval
        if addr == 0x344:
            return self.mip
        if addr == CSR_VCFG:
            return self.vcfg if self.enable_epv else 0
        if addr in (0xB00, 0xC00):
            return self._mcycle_now() & MASK32
        if addr in (0xB80, 0xC80):
            return (self._mcycle_now() >> 32) & MASK32
        if addr in (0xB02, 0xC02):
            return self.n_instr & MASK32
        if addr in (0xB82, 0xC82):
            return (self.n_instr >> 32) & MASK32
        if addr == 0x320:
            return self.mcountinhibit & MCNTINHIBIT_WARL
        if addr == 0x3A0:
            return sum((self.pmpcfg[k] & PMPCFG_WARL) << (8 * k)
                       for k in range(PMP_N))
        if 0x3B0 <= addr <= 0x3B0 + PMP_N - 1:
            return self.pmpaddr[addr - 0x3B0] & PMPADDR_WARL
        if addr in (0xF11, 0xF12, 0xF14):
            return 0
        if addr == 0xF13:
            return IMPID_VALUE
        return 0

    def _csr_write(self, addr, data):
        addr &= 0xFFF
        data &= MASK32
        if addr == 0x300:
            self.mstatus = u32((self.mstatus & ~0x1888) | (data & 0x88)
                               | 0x1800)
        elif addr == 0x304:
            self.mie = data
        elif addr == 0x305:
            self.mtvec = data
        elif addr == 0x340:
            self.mscratch = data
        elif addr == 0x341:
            self.mepc = u32(data & 0xFFFF_FFFE)
        elif addr == 0x342:
            self.mcause = data
        elif addr == 0x343:
            self.mtval = data
        elif addr in CSR_COUNTER:


            if addr in (0xB00, 0xB80):


                self._mcycle_write(addr, data, getattr(self, "_cur_ex", 0))
            elif addr == 0xB02:
                self.n_instr = (self.n_instr & 0xFFFF_FFFF_0000_0000) | data
            else:
                self.n_instr = (self.n_instr & 0xFFFF_FFFF) | (data << 32)
        elif addr == 0x320:
            self.mcountinhibit = data & MCNTINHIBIT_WARL
            self._mcycle_inhibit(data, getattr(self, "_cur_ex", 0))
        elif addr == 0x3A0:
            for k in range(PMP_N):
                if not (self.pmpcfg[k] & 1):
                    self.pmpcfg[k] = ((data >> (8 * k)) & 0xFF) & PMPCFG_WARL
        elif 0x3B0 <= addr <= 0x3B0 + PMP_N - 1:
            k = addr - 0x3B0
            if not (self.pmpcfg[k] & 1):
                self.pmpaddr[k] = data & PMPADDR_WARL


    def _decode(self, instr):
        d = _Dec()
        op = d.opcode = instr & 0x7F
        f3 = d.f3 = (instr >> 12) & 7
        f7 = d.f7 = (instr >> 25) & 0x7F
        d.rd = (instr >> 7) & 0x1F
        d.rs1 = (instr >> 15) & 0x1F
        d.rs2 = (instr >> 20) & 0x1F
        d.imm_i = u32(sext(instr >> 20, 12))
        d.imm_s = u32(sext(((instr >> 25) << 5) | ((instr >> 7) & 0x1F), 12))
        b31 = (instr >> 31) & 1
        d.imm_b = u32(sext((b31 << 12) | (((instr >> 7) & 1) << 11)
                           | (((instr >> 25) & 0x3F) << 5)
                           | (((instr >> 8) & 0xF) << 1), 13))
        d.imm_u = u32(instr & 0xFFFF_F000)
        d.imm_j = u32(sext((b31 << 20) | (((instr >> 12) & 0xFF) << 12)
                           | (((instr >> 20) & 1) << 11)
                           | (((instr >> 21) & 0x3FF) << 1), 21))
        d.sys_code = (instr >> 20) & 0xFFFFF
        d.imm = d.imm_i

        op_known = op in (OP_LUI, OP_AUIPC, OP_JAL, OP_JALR, OP_LOAD,
                          OP_STORE, OP_OPIMM, OP_OP, OP_FENCE, OP_SYSTEM,
                          OP_BRANCH)
        op_custom = op in (OP_CUSTOM0, OP_CUSTOM1)


        imm_op_bad = (imm_bad_rtl(op, f3, f7) if MIRROR_RTL_DECODE_BUGS
                      else imm_bad_spec(op, f3, f7))
        muldiv_bad = (md_bad_rtl(op, f3, f7) if MIRROR_RTL_DECODE_BUGS
                      else md_bad_spec(op, f3, f7))

        reg_op_bad = (op == OP_OP) and f7 not in (0x00, 0x20, 0x01)
        sys_bad = ((op == OP_SYSTEM) and f3 == 0
                   and d.sys_code not in (0x00000, 0x00001, 0x00302, 0x00105))
        csr_f3_bad = (op == OP_SYSTEM) and f3 not in (0, 1, 2, 3, 5, 6, 7)
        br_f3_bad = (op == OP_BRANCH) and f3 in (2, 3)
        ld_f3_bad = (op == OP_LOAD) and f3 in (3, 6)
        st_f3_bad = (op == OP_STORE) and f3 > 2


        other_f3_bad = (op == OP_JALR and f3 != 0)
        illegal_id = ((not op_known and not op_custom) or imm_op_bad
                      or reg_op_bad or muldiv_bad or sys_bad or csr_f3_bad
                      or br_f3_bad or ld_f3_bad or st_f3_bad or other_f3_bad)

        if illegal_id or (not self.enable_epv and op_custom):
            d.illegal = True
            d.alu_op = ALU_PASS
            return d

        if op == OP_LUI:
            d.reg_write, d.a_immu = True, True
            d.imm, d.alu_op = d.imm_u, ALU_PASS
        elif op == OP_AUIPC:
            d.reg_write = True
            d.a_pc, d.b_imm, d.imm = True, True, d.imm_u
        elif op == OP_JAL:
            d.reg_write = d.is_jmp = d.jal_is = d.wr_pc4 = True
            d.a_pc = d.b_imm = True
            d.imm = d.imm_j
        elif op == OP_JALR:
            d.reg_write = d.is_jmp = d.wr_pc4 = d.b_imm = True
            d.imm = d.imm_i
        elif op == OP_BRANCH:
            d.is_br = d.b_imm = True
            d.imm = d.imm_b
            d.alu_op = (ALU_SLTU if f3 & 2 else ALU_SLT) if f3 & 4 else ALU_SUB
        elif op == OP_LOAD:
            d.reg_write = d.mem_read = d.b_imm = True
            d.imm = d.imm_i
        elif op == OP_STORE:
            d.mem_write = d.b_imm = True
            d.imm = d.imm_s
        elif op == OP_OPIMM:
            d.reg_write = d.b_imm = True
            d.imm = d.imm_i
            d.alu_op = {0: ALU_ADD, 1: ALU_SLL, 2: ALU_SLT, 3: ALU_SLTU,
                        4: ALU_XOR,
                        5: (ALU_SRA if (f7 >> 5) & 1 else ALU_SRL),
                        6: ALU_OR, 7: ALU_AND}.get(f3, ALU_ADD)
        elif op == OP_OP:
            d.reg_write = True
            if f7 == 0x01:
                d.is_md = True
                d.md_op = f3 & 7
            else:
                d.alu_op = {0: (ALU_SUB if (f7 >> 5) & 1 else ALU_ADD),
                            1: ALU_SLL, 2: ALU_SLT, 3: ALU_SLTU, 4: ALU_XOR,
                            5: (ALU_SRA if (f7 >> 5) & 1 else ALU_SRL),
                            6: ALU_OR, 7: ALU_AND}.get(f3, ALU_ADD)
        elif op == OP_FENCE:
            d.alu_op = ALU_PASS
        elif op == OP_SYSTEM:
            if f3 == 0:
                d.imm = d.imm_i
                if d.sys_code == 0x00000:
                    d.do_ecall = True
                elif d.sys_code == 0x00001:
                    d.do_ebreak = True
                elif d.sys_code == 0x00302:
                    d.do_mret = True
                else:
                    d.do_wfi = True
            else:
                d.is_csr = d.reg_write = True
                d.alu_op = ALU_PASS
                d.imm = ((d.rs1 & 0x1F) if (f3 & 4) else d.imm_i) & MASK32
        elif op_custom:
            d.is_epv = d.b_imm = True
            d.imm = d.imm_i
            d.is_c0 = (op == OP_CUSTOM0)
            d.epv_illegal = (self._epv_illegal(d) or
                            (f7 == EPV_F7_VDOT2T and not self.tmac_enable) or
                            (not d.is_c0 and f7 == EPV_F7_VREQ4_RELU and not self.requant_relu_enable))
            if op == OP_CUSTOM1:
                d.reg_write = (f7 == EPV_F7_VDOT8)
            else:
                d.reg_write = (f3 in (EPV_F3_XMV, EPV_F3_CFGR))
        else:
            d.alu_op = ALU_PASS
        return d

    @staticmethod
    def _epv_illegal(d):
        if d.is_c0:
            if d.f3 not in EPV_C0_F3_OK:
                return True
            if d.f3 in EPV_RD_VEC_C0 and d.rd >= EPV_VRF_WORDS:
                return True
            return d.f3 in EPV_RS2_VEC_C0 and d.rs2 >= EPV_VRF_WORDS
        if (d.f3 != 0 or d.f7 not in EPV_C1_F7_OK
                or ((d.f7 in EPV_RD_VEC_C1) and d.rd >= EPV_VRF_WORDS)
                or ((d.f7 in EPV_RS2_VEC_C1) and d.rs2 >= EPV_VRF_WORDS)):
            return True
        return d.f7 in EPV_RS1_VEC_C1 and d.rs1 >= EPV_VRF_WORDS


    @staticmethod
    def alu(op, a, b):
        a, b = u32(a), u32(b)
        if op == ALU_ADD:
            return u32(a + b)
        if op == ALU_SUB:
            return u32(a - b)
        if op == ALU_SLL:
            return u32(a << (b & 0x1F))
        if op == ALU_SLT:
            return 1 if s32(a) < s32(b) else 0
        if op == ALU_SLTU:
            return 1 if a < b else 0
        if op == ALU_XOR:
            return a ^ b
        if op == ALU_SRL:
            return a >> (b & 0x1F)
        if op == ALU_SRA:
            return u32(s32(a) >> (b & 0x1F))
        if op == ALU_OR:
            return a | b
        if op == ALU_AND:
            return a & b
        if op == ALU_PASS:
            return a
        return 0


    @staticmethod
    def muldiv(op, a, b):
        a, b = u32(a), u32(b)
        sa, sb = s32(a), s32(b)
        if op == 0:
            return u32(sa * sb)
        if op == 1:
            return u32((sa * sb) >> 32)
        if op == 2:
            return u32((sa * b) >> 32)
        if op == 3:
            return u32((a * b) >> 32)
        is_rem = op in (6, 7)
        is_u = op in (5, 7)
        if b == 0:
            return a if is_rem else MASK32
        if (not is_u) and a == 0x8000_0000 and b == MASK32:
            return 0 if is_rem else 0x8000_0000
        if is_u:
            q, r = a // b, a % b
        else:
            q = trunc_div(sa, sb)
            r = sa - q * sb
        return u32(r if is_rem else q)


    @staticmethod
    def _vcfg_fields(vcfg):
        s_raw = vcfg & 0xFF
        s = 31 if s_raw > 31 else (vcfg & 0x1F)
        return s, (vcfg >> 16) & 1, (vcfg >> 17) & 1, (vcfg >> 8) & 0xFF

    def _epv_op(self, d):
        s, rnd, sat, rb = self._vcfg_fields(self.vcfg)
        vd, vs1, vs2 = d.rd & 31, d.rs1 & 31, d.rs2 & 31


        s1 = self.vregs[vs1] if vs1 < EPV_VRF_WORDS else 0
        s2 = self.vregs[vs2] if vs2 < EPV_VRF_WORDS else 0
        sdst = self.vregs[vd] if vd < EPV_VRF_WORDS else 0
        wv, val, xwr, xres = False, 0, False, 0

        if d.is_c0:
            if d.f3 == EPV_F3_MVX:
                g = u32(self._x(d.rs1))
                val = (g | (g << 32) | (g << 64) | (g << 96)) & MASK128
                wv = True
            elif d.f3 == EPV_F3_XMV:


                xwr, xres = True, u32(s2)
            elif d.f3 == EPV_F3_CFGR:
                xwr, xres = True, self.vcfg
            return wv, vd, val, xwr, xres

        if d.f7 == EPV_F7_VDOT8:
            acc = 0
            for i in range(16):
                acc += v_lane_i8(s1, i) * v_lane_i8(s2, i)
            xwr, xres = True, u32(acc)
        elif d.f7 == EPV_F7_VDOT2T:
            val = sdst
            for k in range(4):
                dot = 0
                for i in range(16):
                    code = (s2 >> (32*k + 2*i)) & 3
                    w = -1 if code == 0 else (1 if code == 2 else 0)
                    dot += v_lane_i8(s1, i) * w
                val = v_put_word(val, k, u32(v_lane_w(sdst, k) + dot))
            wv = True
        elif d.f7 in (EPV_F7_VMAC4, EPV_F7_VMAC4S):
            left = s1 if d.f7 == EPV_F7_VMAC4 else 0x1000000010000000100000001 * u32(self._x(d.rs1))
            val = sdst
            for j in range(4):
                acc = v_lane_w(sdst, j)
                for m in range(4):
                    k = 4 * j + m
                    acc += v_lane_i8(left, k) * v_lane_i8(s2, k)
                val = v_put_word(val, j, u32(acc))
            wv = True
        elif d.f7 in (EPV_F7_VADD8, EPV_F7_VSUB8):
            add = d.f7 == EPV_F7_VADD8
            val = 0
            for i in range(16):
                x, y = v_lane_i8(s1, i), v_lane_i8(s2, i)
                val = v_put_byte(val, i, sat8_9(x + y if add else x - y, sat))
            wv = True
        elif d.f7 in (EPV_F7_VREQ4, EPV_F7_VREQ4_RELU):
            val = 0
            bias = (1 << (s - 1)) if (rnd and s != 0) else 0
            rb_signed = (rb ^ 0x80) - 0x80
            for g in range(4):
                av, mv = v_lane_w(s1, g), v_lane_w(s2, g)
                prd = s64(av * mv)
                hi = s64(prd + (1 << 30)) >> 31
                sh = s64(hi + bias) >> s
                output = s64(sh + rb_signed)
                if d.f7 == EPV_F7_VREQ4_RELU:
                    output = max(0, output)
                val = v_put_byte(val, g, sat8_64(output))
            wv = True
        elif d.f7 in (EPV_F7_VMAX8, EPV_F7_VMIN8):
            want_max = d.f7 == EPV_F7_VMAX8
            val = 0
            for i in range(16):
                x, y = v_lane_i8(s1, i), v_lane_i8(s2, i)
                pick = x if ((x > y) if want_max else (x < y)) else y
                val = v_put_byte(val, i, pick & 0xFF)
            wv = True
        elif d.f7 == EPV_F7_VRELU8:
            val = 0
            for i in range(16):
                x = v_lane_i8(s1, i)
                val = v_put_byte(val, i, (0 if x < 0 else x) & 0xFF)
            wv = True
        elif d.f7 == EPV_F7_VSRA4:
            val = 0
            bias = (1 << (s - 1)) if (rnd and s != 0) else 0
            for g in range(4):
                val = v_put_word(val, g, u32((v_lane_w(s1, g) + bias) >> s))
            wv = True
        elif d.f7 == EPV_F7_VZERO:
            val, wv = 0, True
        elif d.f7 == EPV_F7_VPOOL2:
            val = 0
            for g in range(8):
                p, q = v_lane_i8(s1, 2 * g), v_lane_i8(s1, 2 * g + 1)
                val = v_put_byte(val, g, (p if p > q else q) & 0xFF)
            wv = True
        return wv, vd, val, xwr, xres

    def _epv_base(self, d):
        if EPV_MEM_IMM_UNUSED:
            return u32(self._x(d.rs1))
        raw = d.imm & 0xFFF
        off = raw if EPV_IMM_ZERO_EXTENDS else sext(raw, 12)
        return u32(self._x(d.rs1) + off)

    @staticmethod
    def _epv_stride(k):
        return (4 * k) if EPV_MEM_ADDR_STRIDE_X4 else k


    def _x(self, i):
        return self.regs[i & 31] if (i & 31) else 0

    def _set_x(self, i, v):
        if (i & 31):
            self.regs[i & 31] = u32(v)


    def _enter_trap(self, sr, cause, is_irq, tval):
        mie = (self.mstatus >> 3) & 1
        self.mstatus = u32((self.mstatus & ~0x1888) | (mie << 7) | 0x1800)
        self.mepc = u32(sr.pc & 0xFFFF_FFFE)
        self.mcause = u32(((1 << 31) if is_irq else 0) | (cause & 0x1F))
        self.mtval = u32(tval)
        if is_irq:
            base = u32(self.mtvec & 0xFFFF_FFFC)
            if MIRROR_RTL_MTVEC_MODE_BIT:
                vectored = bool((self.mtvec >> 1) & 1)
            else:
                vectored = (self.mtvec & 3) == 1
            target = u32(base + 4 * (cause & 0x1F)) if vectored else base
        else:


            target = u32(self.mtvec & 0xFFFF_FFFC)
        self.pc = target
        sr.trap = Trap(cause, is_irq, tval, sr.pc, target)
        sr.next_pc = target
        return sr

    def _irq_pending(self):
        if not ((self.mstatus >> 3) & 1):
            return None
        pend = (self.mie & self.mip) & MASK32
        if pend == 0:
            return None
        for bit in (11, 7, 3):
            if (pend >> bit) & 1:
                return bit
        return None


    def step(self):
        pc = self.pc
        instr = self._fetch(pc)
        d = self._decode(instr)
        sr = StepResult()
        sr.pc, sr.instr = pc, instr
        idx = self.steps
        self.steps += 1
        plan = None
        if self._exact_cycles:


            plan, _last = self._place_ex(d)
            self._plan = plan
            self._cur_ex = plan["active"]
            self.cycle = plan["active"]
            self._cur_cross = self._cur_memop = False
            self._cur_redirect = False
            self._cur_load_rd = d.rd if d.mem_read else None
        try:
            self._step_body(pc, instr, d, sr)
        finally:
            if plan is not None:
                self._record_prev(plan)
                base = self._last_ex if self._last_ex is not None else 1
                sr.cycles = plan["last"] - base
                self._last_ex = plan["last"]
            else:
                cyc = self._cycles_for(idx, pc, instr)
                self.cycle += cyc
                sr.cycles = cyc
        return sr

    def _cycles_for(self, idx, pc, instr):
        if self._cycle_model is not None:
            return int(self._cycle_model(self, idx, pc, instr))
        return self.cycles_per_step


    def _step_body(self, pc, instr, d, sr):
        rs1v, rs2v = self._x(d.rs1), self._x(d.rs2)
        alu_a = pc if d.a_pc else (d.imm if d.a_immu else rs1v)


        use_imm_b = d.b_imm and not (d.is_br and not MIRROR_RTL_BRANCH_OPERAND_BUG)
        alu_b = d.imm if use_imm_b else rs2v
        alu_y = self.alu(d.alu_op, alu_a, alu_b)
        mem_addr = u32(alu_y)
        br_target = u32(pc + s32(d.imm))
        jr_target = u32((pc + s32(d.imm) if d.jal_is else u32(rs1v + d.imm))
                        & 0xFFFF_FFFE)
        f3 = d.f3
        c_ld, c_st = d.mem_read, d.mem_write


        word_acc = (f3 == 2)
        half_acc = (f3 in (1, 5))
        misaligned = (c_ld or c_st) and (
            (half_acc and (mem_addr & 1))
            or (word_acc and (mem_addr & 3) != 0))
        ma_trap = misaligned and not SUPPORT_MISALIGNED
        x_wb = 4 if word_acc else (2 if half_acc else 1)
        x_cross = bool((c_ld or c_st) and SUPPORT_MISALIGNED
                       and ((mem_addr & 3) + x_wb) > 4)


        plan = getattr(self, "_plan", None)
        self._cur_cross = x_cross
        self._cur_memop = bool(c_ld or c_st)
        x_hi_addr = ((mem_addr & ~3) + 4) & MASK32
        bus_err = (c_ld or c_st) and (not self.addr_ok(mem_addr)
                                      or (x_cross and not self.addr_ok(x_hi_addr)))
        epv_mem = bool(d.is_epv and d.is_c0 and f3 in (EPV_F3_LVB, EPV_F3_SVB))
        epv_is_load = epv_mem and f3 == EPV_F3_LVB
        epv_base = self._epv_base(d) if epv_mem else 0
        epv_bad = False
        if epv_mem:
            want = 1 if epv_is_load else 2
            epv_bad = ((epv_base & 3) != 0 or
                       any(not self.addr_ok(u32(epv_base + 4*k)) or
                           self._pmp_deny(u32(epv_base + 4*k), want)
                           for k in range(4)))
        fetch_err = not self.addr_ok(pc)
        ill_exc = d.illegal or (d.is_epv and d.epv_illegal)


        br_take = d.is_br and self._br_taken(d, rs1v, rs2v, alu_y)
        br_err = d.is_br and br_take and (not self.addr_ok(br_target)
                                          or bool((br_target >> 1) & 1))
        jr_err = d.is_jmp and (not self.addr_ok(jr_target)
                               or bool((jr_target >> 1) & 1))


        exc = None
        if ill_exc:
            exc = (EXC_ILLEGAL, instr)
        elif fetch_err:
            exc = (EXC_IAF, pc)
        elif br_err:
            exc = (EXC_IAFAIL_ALIGN, br_target)
        elif jr_err:
            exc = (EXC_IAFAIL_ALIGN, jr_target)
        elif d.do_ebreak:
            exc = (EXC_BREAK, pc)
        elif d.do_ecall:
            exc = (EXC_ECM, 0)
        elif ma_trap:
            exc = (EXC_LAMF if c_ld else EXC_SAMF, mem_addr)
        elif bus_err or epv_bad:
            exc = (EXC_LAF if (c_ld or epv_is_load) else EXC_SAF,
                   epv_base if epv_mem else mem_addr)
        if exc is not None:
            self._commit_req = None
            self._cur_redirect = True
            return self._enter_trap(sr, exc[0], False, exc[1])


        irq = self._irq_pending()
        if irq is not None:
            self._commit_req = None
            self._cur_redirect = True
            return self._enter_trap(sr, irq, True, 0)


        tx0 = len(self.uart_tx)
        self._commit_req = None


        def _retire():
            if not d.do_mret:


                if not (csr_do_wr and csr_addr in CSR_COUNTER):
                    if not (self.mcountinhibit & 0x4):
                        self.n_instr += 1
                sr.retired = True


        csr_old, csr_do_wr, csr_nxt, csr_addr = 0, False, 0, None
        if d.is_csr:
            csr_addr = (instr >> 20) & 0xFFF
            cop = f3 & 3
            imm_form = bool(f3 & 4)
            wdata = ((d.rs1 & 0x1F) if imm_form else rs1v) & MASK32
            csr_old = self._csr_read(csr_addr)
            csr_do_wr = cop == 1 or (cop in (2, 3)
                                     and not (wdata == 0 and not imm_form))
            csr_nxt = ((csr_old & ~wdata) if cop == 3 else
                       (csr_old | wdata) if cop == 2 else wdata) & MASK32
            sr.csr_addr, sr.csr_old = csr_addr, csr_old
        _retire()


        epv_xwr, epv_xres = False, 0
        if d.is_epv:
            sr.epv = True
            sr.vcfg = self.vcfg
            if d.is_c0 and d.f3 in (EPV_F3_LVB, EPV_F3_SVB):
                base = self._epv_base(d)
                if d.f3 == EPV_F3_LVB:
                    v = 0
                    for k in range(4):
                        if plan is not None:


                            self.cycle = plan["fe"] + plan["g0"] + k
                        a = u32(base + self._epv_stride(k))
                        w = self._read_word(a)
                        v = v_put_word(v, k, w)
                        sr.loads.append((a, w))

                    self.vregs[d.rs2 & 31] = v
                    sr.vregs_written.append(d.rs2 & 31)
                else:
                    src = self.vregs[d.rs2 & 31]
                    for k in range(4):
                        if plan is not None:
                            self.cycle = plan["fe"] + plan["g0"] + k
                        a = u32(base + self._epv_stride(k))
                        w = u32(src >> (32 * k))
                        self._write_word(a, w, 0xF)
                        sr.bus_stores.append((a, w, 0xF))


            else:
                wv, vd, val, epv_xwr, epv_xres = self._epv_op(d)
                if wv:
                    self.vregs[vd] = val & MASK128
                    sr.vregs_written.append(vd)
                if d.is_c0 and d.f3 == EPV_F3_CFG:
                    self.vcfg = u32(rs1v) & 0x0003_FFFF
                    sr.vcfg_written = True
                    sr.vcfg = self.vcfg


        if d.is_md:
            ex_result = self.muldiv(d.md_op, rs1v, rs2v)
        elif d.is_epv:
            ex_result = u32(epv_xres) if epv_xwr else 0
        elif d.is_csr:
            ex_result = csr_old
        elif d.wr_pc4:
            ex_result = u32(pc + 4)
        elif d.a_immu:
            ex_result = u32(d.imm)
        else:
            ex_result = u32(alu_y)


        load_val = None
        off_b = mem_addr & 3
        sh = 8 * off_b
        word0 = mem_addr & ~3
        if c_ld:


            if plan is not None:
                self.cycle = plan["active"] + 1
            if x_cross:
                lo = self._read_word(word0)
                if plan is not None:
                    self.cycle = plan["active"] + 2
                hi = self._read_word(word0 + 4)
                raw = (((hi << 32) | lo) >> sh) & MASK32
            else:
                raw = (self._read_word(word0) >> sh) & MASK32
            if f3 == 0:
                load_val = u32(sext(raw & 0xFF, 8))
            elif f3 == 1:
                load_val = u32(sext(raw & 0xFFFF, 16))
            elif f3 == 4:
                load_val = raw & 0xFF
            elif f3 == 5:
                load_val = raw & 0xFFFF
            else:
                load_val = raw
            sr.loads.append((mem_addr, load_val))
        if c_st:
            width = x_wb
            v = (rs2v & 0xFF) if width == 1 else ((rs2v & 0xFFFF) if width == 2
                                                  else (rs2v & MASK32))
            val64 = (v << sh) & ((1 << 64) - 1)
            be64 = (((1 << (8 * width)) - 1) << sh) & ((1 << 64) - 1)

            lanes = [1 if (be64 >> (8 * i)) & 0xFF else 0 for i in range(8)]
            be_lo = lanes[0] | (lanes[1] << 1) | (lanes[2] << 2) | (lanes[3] << 3)
            be_hi = lanes[4] | (lanes[5] << 1) | (lanes[6] << 2) | (lanes[7] << 3)
            if plan is not None:
                self.cycle = plan["active"] + 1
            self._write_word(word0, (val64 >> 0) & MASK32, be_lo)
            if be_hi:
                if plan is not None:
                    self.cycle = plan["active"] + 2
                self._write_word(word0 + 4, (val64 >> 32) & MASK32, be_hi)


            sr.stores.append((mem_addr, rs2v, be_lo | be_hi))
        if d.is_csr and csr_do_wr:
            self._csr_write(csr_addr, csr_nxt)


        w = load_val if c_ld else ex_result
        if d.reg_write and d.rd != 0:
            self._set_x(d.rd, w)
            sr.rd, sr.wdata = d.rd, u32(w)
        if sr.stores:
            sr.mem_addr, sr.mem_wdata, sr.mem_be = sr.stores[0]
        sr.uart_bytes = bytes(self.uart_tx[tx0:])


        if d.do_mret:
            mpie = (self.mstatus >> 7) & 1
            self.mstatus = u32((self.mstatus & ~0x1888) | (mpie << 3) | 0x80
                               | 0x1800)
            self.pc = u32(self.mepc & 0xFFFF_FFFE)
            sr.kind = "mret"
            self._cur_redirect = True
        else:
            if d.is_jmp:
                self.pc = jr_target
                self._cur_redirect = True
            elif d.is_br and self._br_taken(d, rs1v, rs2v, alu_y):
                self.pc = br_target
                self._cur_redirect = True
            else:
                self.pc = u32(pc + 4)
            sr.kind = ("epv" if d.is_epv else "csr" if d.is_csr
                       else "mem" if (c_ld or c_st) else "int")
        sr.next_pc = self.pc

        if self._commit_req is not None:
            v, self._commit_req = self._commit_req, None
            sr.halt = v
            raise SimHalt(v, sr)
        return sr

    @staticmethod
    def _br_taken(d, a, b, y):
        f3 = d.f3
        eq = (y == 0)
        lt = y & 1
        if f3 == 0:
            return eq
        if f3 == 1:
            return not eq
        if f3 == 4:
            return bool(lt)
        if f3 == 5:
            return not lt
        if f3 == 6:
            return u32(a) < u32(b)
        return u32(a) >= u32(b)

    @staticmethod
    def _be_of(f3, off):
        if f3 == 0:
            return 1 << off
        if f3 == 1:
            return 0b1100 if (off & 1) else 0b0011
        return 0b1111


    def run(self, max_instr, tohost_addr, max_steps=None):
        if max_steps is None:
            max_steps = 4 * max_instr + 64
        reason = "max_instr"
        start_steps = self.steps
        passed, testnum, commit_value, last_trap = False, None, None, None
        while self.n_instr < max_instr and (self.steps - start_steps) < max_steps:
            try:
                sr = self.step()
            except SimHalt as h:
                commit_value = h.value
                reason = "commit"
                passed = (commit_value == 1)
                testnum = 0 if commit_value == 1 else (commit_value >> 1)
                break
            if sr.trap is not None:
                last_trap = sr.trap
            if tohost_addr:
                th = self._ram_peek(tohost_addr)
                if th != 0:
                    passed = (th == 1)
                    testnum = 0 if th == 1 else (th >> 1)
                    reason = "tohost"
                    break
        if (self.n_instr >= max_instr and reason == "max_instr"
                or (self.steps - start_steps) >= max_steps
                and reason == "max_instr" and self.n_instr < max_instr):
            reason = "max_steps" if self.n_instr < max_instr else "max_instr"
        return Result(passed, testnum, self.n_instr,
                      bytes(self.uart_tx).decode("utf-8", "replace"),
                      reason, commit_value, last_trap)


def _fmt(v):
    if isinstance(v, bool):
        return "True" if v else "False"
    if isinstance(v, int):
        if v < 0:
            return "0x%08x (%d) [negative]" % (v & MASK32, v)
        if v > 0xFFFFFFFF:
            return "0x%032x (%d)" % (v, v)
        return "0x%08x (%d)" % (v, v)
    if isinstance(v, (list, tuple)):
        inner = ", ".join(_fmt(x) for x in v)
        return "(%s)" % inner if isinstance(v, tuple) else "[%s]" % inner
    return repr(v)


class _Check(object):

    def __init__(self):
        self.passed = 0
        self.failed = 0
        self.failures = []

    def ck(self, name, got, want, why=""):
        if got == want:
            self.passed += 1
            print("ok    %-64s %s" % (name, _fmt(got)))
            return True
        self.failed += 1
        print("FAIL  %s" % name)
        print("      expected: %s" % _fmt(want))
        print("      actual  : %s" % _fmt(got))
        if why:
            print("      note    : %s" % why)
        self.failures.append(name)
        return False


def enc_r(f7, rs2, rs1, f3, rd, op):
    return (((f7 & 0x7F) << 25) | ((rs2 & 0x1F) << 20) | ((rs1 & 0x1F) << 15)
            | ((f3 & 7) << 12) | ((rd & 0x1F) << 7) | (op & 0x7F))


def enc_i(imm12, rs1, f3, rd, op):
    return (((imm12 & 0xFFF) << 20) | ((rs1 & 0x1F) << 15) | ((f3 & 7) << 12)
            | ((rd & 0x1F) << 7) | (op & 0x7F))


def enc_s(imm12, rs1, rs2, f3, op):
    return ((((imm12 >> 5) & 0x7F) << 25) | ((rs2 & 0x1F) << 20)
            | ((rs1 & 0x1F) << 15) | ((f3 & 7) << 12)
            | ((imm12 & 0x1F) << 7) | (op & 0x7F))


def enc_b(off, rs1, rs2, f3):
    o = (off >> 1) & 0xFFF
    return ((((o >> 11) & 1) << 31) | (((o >> 4) & 0x3F) << 25)
            | ((rs2 & 0x1F) << 20) | ((rs1 & 0x1F) << 15) | ((f3 & 7) << 12)
            | ((o & 0xF) << 8) | (((o >> 10) & 1) << 7) | OP_BRANCH)


def enc_u(imm20, rd, op):
    return (((imm20 & 0xFFFFF) << 12) | ((rd & 0x1F) << 7) | (op & 0x7F))


def enc_j(off, rd):
    imm = off & 0x1F_FFFF
    return ((((imm >> 20) & 1) << 31) | (((imm >> 1) & 0x3FF) << 21)
            | (((imm >> 11) & 1) << 20) | (((imm >> 12) & 0xFF) << 12)
            | ((rd & 0x1F) << 7) | OP_JAL)


def epv_c0(f3, vd, rs1, imm12, rs2=0):
    return enc_i(imm12, rs1, f3, vd, OP_CUSTOM0) | ((rs2 & 0x1F) << 20)


def epv_c1(f7, vd, vs1, vs2, f3=0):
    return enc_r(f7, vs2, vs1, f3, vd, OP_CUSTOM1)


def bytes16(*vals):
    v = 0
    for i, x in enumerate(vals):
        v |= (x & 0xFF) << (8 * i)
    return v


def words4(*vals):
    v = 0
    for i, x in enumerate(vals):
        v |= (x & MASK32) << (32 * i)
    return v


def lanes_w(vec):
    return [u32(vec >> (32 * j)) for j in range(4)]


def lanes_b(vec):
    return [(vec >> (8 * i)) & 0xFF for i in range(16)]


def selftest():
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    C = _Check()
    RAM = ADDR_RAM_BASE

    def new(epv=True):
        i = ISS(ram_words=65536, enable_epv=epv)
        i.reset(RAM)
        return i

    def poke(i, addr, val):
        i.ram[widx(addr)] = u32(val)

    def widx(addr):
        return ((addr & MASK32) >> 2) & (65536 - 1)

    def prog(i, words, start=RAM):
        for k, w in enumerate(words):
            poke(i, start + 4 * k, w)

    def must_not_trap(i, n, tag):
        out = []
        for _ in range(n):
            sr = i.step()
            if sr.trap is not None:
                C.ck("%s: unexpected trap at pc=0x%08x instr=0x%08x"
                     % (tag, sr.pc, sr.instr),
                     "%s" % sr.trap, "no trap")
                return out, False
            out.append(sr)
        return out, True


    print("\n=== 0. hand encoders vs published RISC-V encodings ===")
    C.ck("add x1,x1,x2 == 0x002080B3", enc_r(0, 2, 1, 0, 1, OP_OP), 0x002080B3)
    C.ck("nop == 0x00000013", enc_i(0, 0, 0, 0, OP_OPIMM), 0x00000013)
    C.ck("ebreak == 0x00100073", enc_i(1, 0, 0, 0, OP_SYSTEM), 0x00100073)
    C.ck("ecall == 0x00000073", enc_i(0, 0, 0, 0, OP_SYSTEM), 0x00000073)
    C.ck("mret == 0x30200073", enc_i(0x302, 0, 0, 0, OP_SYSTEM), 0x30200073)
    C.ck("wfi == 0x10500073", enc_i(0x105, 0, 0, 0, OP_SYSTEM), 0x10500073)
    C.ck("jal x0,0 == 0x0000006F", enc_j(0, 0), 0x0000006F)
    C.ck("bne x0,x0,-4 == 0xFE001EE3", enc_b(-4, 0, 0, 1), 0xFE001EE3)
    i = new()
    prog(i, [enc_b(0, 0, 0, 0), enc_i(0, 0, 0, 1, OP_OPIMM)])
    i.step()
    C.ck("beq x0,x0,0 really decodes to offset 0 (spin in place)", i.pc, RAM)
    i = new()
    prog(i, [enc_b(-8, 1, 2, 1)], start=RAM + 0x40)
    i.regs[1], i.regs[2] = 1, 2
    i.pc = RAM + 0x40
    i.step()
    C.ck("BNE taken with offset -8 really goes to pc-8", i.pc, RAM + 0x38)
    i = new()
    prog(i, [enc_j(-8, 0)])
    i.mtvec = RAM + 0x40
    sr = i.step()
    C.ck("jal x0,-8 from RAM leaves the map -> cause 0",
         (sr.trap.cause if sr.trap else None, i.mtval, i.pc),
         (EXC_IAFAIL_ALIGN, 0x7FFF_FFF8, RAM + 0x40))
    i = new()
    prog(i, [enc_j(0x1000, 1)])
    i.mtvec = RAM + 0x40
    sr = i.step()
    C.ck("JAL with inst[14:12] != 0 is legal (RTL: other_f3_bad bug)",
         (sr.trap, sr.wdata, i.pc), (None, RAM + 4, RAM + 0x1000),
         "inst[14:12] is imm[14:12] for the J-type format, not a funct3")


    print("\n=== 1. RV32I base ALU ===")
    i = new()
    prog(i, [enc_r(0, 2, 1, 0, 3, OP_OP)])
    i.regs[1], i.regs[2] = 0xFFFF_FFF0, 0x0000_0020
    sr = i.step()
    C.ck("ADD wraps mod 2^32: 0xFFFFFFF0 + 0x20", sr.wdata, 0x0000_0010,
         "expect 0x10 (=-16+32); got %s" % _fmt(sr.wdata))
    C.ck("ADD commits rd=3, retires 1, pc -> pc+4",
         (sr.rd, sr.kind, i.n_instr, i.pc), (3, "int", 1, RAM + 4))
    i = new()
    prog(i, [enc_r(0, 2, 1, 0, 0, OP_OP)])
    i.regs[1], i.regs[2] = 1, 2
    sr = i.step()
    C.ck("a write to x0 is not a commit (rd/wdata None)",
         (sr.rd, sr.wdata, sr.retired), (None, None, True),
         "mirrors rf_we = ... && memwb_rd != 0 (epv32_core.v:542)")
    i = new()
    prog(i, [enc_r(0, 2, 1, 2, 4, OP_OP)])
    i.regs[1], i.regs[2] = u32(-5), u32(-2)
    C.ck("SLT both negative: -5 < -2 -> 1", i.step().wdata, 1,
         "an unsigned compare would give 0: 0xFFFFFFFB !< 0xFFFFFFFE")
    i = new()
    prog(i, [enc_r(0, 2, 1, 3, 4, OP_OP)])
    i.regs[1], i.regs[2] = u32(-5), u32(-2)
    C.ck("SLTU 0xFFFFFFFB < 0xFFFFFFFE -> 1", i.step().wdata, 1)
    for f3, a, b, want, nm in ((4, 0xFFFF_FFF0, 0x0000_0020, 0xFFFF_FFD0, "XOR"),
                               (6, 0x0000_00F0, 0x0000_000F, 0x0000_00FF, "OR"),
                               (7, 0x0000_00FF, 0x0000_000F, 0x0000_000F, "AND"),
                               (3, 0x0000_0001, 0xFFFF_FFFF, 1, "SLTU 1 vs -1"),
                               (2, 0x0000_0001, 0xFFFF_FFFF, 0, "SLT 1 vs -1")):
        i = new()
        prog(i, [enc_r(0, 2, 1, f3, 5, OP_OP)])
        i.regs[1], i.regs[2] = a, b
        C.ck("OP funct3=%d is %s" % (f3, nm), i.step().wdata, want)
    for f3, a, imm, want, nm in ((0, 0xFFFF_FFFB, 3, 0xFFFF_FFFE, "ADDI -5+3"),
                                 (2, 0xFFFF_FFFB, 3, 1, "SLTI -5<3"),
                                 (3, 0xFFFF_FFFB, 3, 0, "SLTIU -5<3"),
                                 (4, 0x0F0F_0F0F, 0x0F0, 0x0F0F_0FFF, "XORI"),
                                 (6, 0x0000_00F0, 0x00F, 0x0000_00FF, "ORI"),
                                 (7, 0x0000_00FF, -16, 0x0000_00F0, "ANDI -16")):
        i = new()
        prog(i, [enc_i(imm & 0xFFF, 1, f3, 5, OP_OPIMM)])
        i.regs[1] = a
        C.ck("OP-IMM funct3=%d is %s" % (f3, nm), i.step().wdata, u32(want))
    i = new()
    prog(i, [enc_r(0, 2, 1, 2, 4, OP_OP)])
    i.regs[1], i.regs[2] = 5, u32(-2)
    C.ck("SLT 5 < -2 -> 0", i.step().wdata, 0)
    i = new()
    prog(i, [enc_r(0x20, 2, 1, 0, 3, OP_OP)])
    i.regs[1], i.regs[2] = 5, 9
    C.ck("SUB 5 - 9", i.step().wdata, u32(-4))
    i = new()
    prog(i, [enc_r(0x20, 2, 1, 5, 3, OP_OP)])
    i.regs[1], i.regs[2] = 0x8000_0000, 4
    C.ck("SRA 0x80000000 >> 4 (register form)", i.step().wdata, 0xF800_0000)
    i = new()
    prog(i, [enc_r(0x00, 2, 1, 5, 3, OP_OP)])
    i.regs[1], i.regs[2] = 0x8000_0000, 4
    C.ck("SRL 0x80000000 >> 4", i.step().wdata, 0x0800_0000)
    i = new()
    prog(i, [enc_r(0, 2, 1, 1, 3, OP_OP)])
    i.regs[1], i.regs[2] = 0x8000_0001, 31
    C.ck("SLL shift amount taken mod 32 (shamt 31)", i.step().wdata, 0x8000_0000)
    i = new()
    prog(i, [enc_i(4, 1, 1, 3, OP_OPIMM)])
    i.regs[1] = 0x0000_00AB
    C.ck("SLLI x3 = x1 << 4  (legal: inst[31:25]==0)", i.step().wdata,
         0x0000_0AB0)
    i = new()
    prog(i, [enc_i(0x400 | 3, 1, 5, 3, OP_OPIMM)])
    i.regs[1] = u32(-32)
    C.ck("SRAI -32 >>i 3 = -4  (inst[30]=1 IS a legal SRAI)", i.step().wdata,
         u32(-4))
    i = new()
    prog(i, [enc_i(0x400, 1, 6, 3, OP_OPIMM)])
    i.regs[1] = 1
    C.ck("ORI imm=0x400 stays legal (inst[30] 属于立即数, 不是 funct)",
         i.step().wdata, 0x0000_0401)


    i = new()
    bad_slli = enc_i(32, 1, 1, 3, OP_OPIMM)
    prog(i, [bad_slli])
    i.regs[1] = 1
    i.mtvec = RAM + 0x40
    sr = i.step()
    C.ck("SLLI shamt[5]=1 -> illegal (rv32mi/shamt 的 0x02051513)",
         (sr.trap.cause if sr.trap else None, i.mtval),
         (EXC_ILLEGAL, u32(bad_slli)))
    i = new()
    bad_srli = enc_i(0x20 | 32, 1, 5, 3, OP_OPIMM)
    prog(i, [bad_srli])
    sr = i.step()
    C.ck("SRLI shamt[5]=1 -> illegal (旧 RTL 只看 inst[31:26], 漏的就是这一位)",
         (sr.trap.cause if sr.trap else None), EXC_ILLEGAL)
    i = new()
    prog(i, [enc_i(16, 1, 1, 3, OP_OPIMM)])
    i.regs[1] = 1
    C.ck("SLLI x3,x1,16 仍然合法 (shamt[4] 置位不该陷入)", i.step().wdata, 65536)
    i = new()
    prog(i, [enc_r(1, 2, 1, 4, 3, OP_OP)])
    i.regs[1], i.regs[2] = u32(-2), 3
    C.ck("DIV 仍然合法 (旧 RTL 把 f3=4/5 判非法, rv32um/div 栽过)",
         i.step().wdata, 0)


    probe = ((OP_OPIMM, 1, 0x01), (OP_OPIMM, 5, 0x01), (OP_OPIMM, 1, 0x00),
             (OP_OPIMM, 5, 0x20), (OP_OPIMM, 6, 0x40), (OP_OP, 1, 0x01))
    spec = [imm_bad_spec(*p) for p in probe]
    rtl = [imm_bad_rtl(*p) for p in probe]
    leg = [imm_bad_legacy(*p) for p in probe]
    C.ck("M8 之后 RTL 镜像 == 规范 (六条编码逐位相同)", (spec == rtl, spec),
         (True, [True, True, False, False, False, False]))
    C.ck("旧 RTL 形状确实与规范不同 (否则这条合流断言是空跑)", leg != spec, True)
    i = new()
    prog(i, [enc_u(0x12345, 3, OP_LUI), enc_u(0x00001, 4, OP_AUIPC)])
    C.ck("LUI x3, 0x12345", i.step().wdata, 0x1234_5000)
    C.ck("AUIPC x4, 1 at pc=0x80000004", i.step().wdata, 0x8000_1004)


    print("\n=== 2. branches, jumps, and the branch-to-nowhere quirk ===")
    i = new()
    prog(i, [enc_b(16, 1, 2, 0)])
    i.regs[1], i.regs[2] = 5, 6
    sr = i.step()
    C.ck("BRANCH NOT TAKEN: pc+4, no redirect, no reg write",
         (sr.rd, sr.wdata, i.pc), (None, None, RAM + 4),
         "expect pc 0x%08x, got 0x%08x" % (RAM + 4, i.pc))
    C.ck("... a not-taken branch still retires (minstret +1)", i.n_instr, 1)
    i = new()
    prog(i, [enc_b(16, 1, 2, 0)])
    i.regs[1], i.regs[2] = 5, 5
    i.step()
    C.ck("BEQ taken -> pc + 16", i.pc, RAM + 16)
    for f3, a, b, taken, nm in ((1, 1, 1, False, "BNE equal"),
                                (1, 1, 2, True, "BNE differ"),
                                (4, u32(-1), 1, True, "BLT -1 < 1"),
                                (5, u32(-1), 1, False, "BGE -1, 1"),
                                (4, 1, u32(-1), False, "BLT 1 < -1"),
                                (5, 1, u32(-1), True, "BGE 1, -1"),
                                (6, u32(-1), 1, False, "BLTU 0xFFFFFFFF < 1"),
                                (7, u32(-1), 1, True, "BGEU 0xFFFFFFFF, 1")):
        i = new()
        prog(i, [enc_b(8, 1, 2, f3)])
        i.regs[1], i.regs[2] = a, b
        i.step()
        C.ck("%s -> taken=%s" % (nm, taken), i.pc, RAM + (8 if taken else 4))
    i = new()
    prog(i, [enc_b(-8, 1, 2, 0)], start=RAM + 0x40)
    i.regs[1], i.regs[2] = 3, 3
    i.pc = RAM + 0x40
    i.step()
    C.ck("BEQ taken with offset -8: 0x80000040 -> 0x80000038", i.pc, RAM + 0x38)
    i = new()
    prog(i, [enc_j(8, 3)])
    sr = i.step()
    C.ck("JAL: rd = pc+4, pc = pc + imm", (sr.wdata, i.pc), (RAM + 4, RAM + 8))
    i = new()
    prog(i, [enc_j(-0x1000, 3)], start=RAM + 0x1000)
    i.pc = RAM + 0x1000
    sr = i.step()
    C.ck("JAL backwards: link = pc+4, target = pc-4096",
         (sr.wdata, i.pc), (RAM + 0x1004, RAM))
    i = new()
    prog(i, [enc_i(0, 1, 0, 3, OP_JALR)])
    i.regs[1] = RAM + 0x11
    sr = i.step()
    C.ck("JALR clears target bit0 (x1 = 0x80000011, imm = 0)",
         (sr.wdata, i.pc), (RAM + 4, RAM + 0x10))
    i = new()
    prog(i, [enc_i(-2, 1, 0, 3, OP_JALR)])
    i.regs[1] = RAM + 0x13
    i.step()
    C.ck("JALR 0x80000013-2 = 0x80000011 -> 0x80000010", i.pc, RAM + 0x10)
    i = new()
    prog(i, [enc_i(1, 1, 0, 3, OP_JALR)])
    i.regs[1] = RAM + 1
    i.mtvec = RAM + 0x40
    sr = i.step()
    C.ck("JALR to a halfword-misaligned target -> cause 0, mtval = target",
         (sr.trap.cause if sr.trap else None, i.mcause, i.mtval),
         (EXC_IAFAIL_ALIGN, 0, RAM + 2),
         "M7: target = (0x80000001+1) & ~1 = 0x80000002, 在地址图上但违 IALIGN=32")
    C.ck("... the jumping instruction does not retire", (i.n_instr, i.pc),
         (0, RAM + 0x40))

    i = new()
    prog(i, [enc_b(-0x1000, 1, 2, 0)])
    i.regs[1], i.regs[2] = 1, 2
    i.mtvec = RAM + 0x40
    sr = i.step()
    C.ck("not-taken BEQ to an unmapped target does NOT trap (M5)",
         (sr.trap, i.n_instr, i.pc), (None, 1, RAM + 4),
         "epv32_core.v 的 br_err 里 AND 了 cond_take; 早先的核不 AND, 那是缺陷")

    i = new()
    prog(i, [enc_b(-0x1000, 1, 2, 0)])
    i.regs[1], i.regs[2] = 1, 1
    i.mtvec = RAM + 0x40
    sr = i.step()
    C.ck("taken BEQ to an unmapped target traps cause 0",
         (sr.trap.cause if sr.trap else None, i.mcause, i.mtval),
         (EXC_IAFAIL_ALIGN, 0, 0x7FFF_F000))
    C.ck("... mepc = the branch pc, bit0 cleared", i.mepc, RAM)


    print("\n=== 3. loads, stores, byte enables ===")
    i = new()
    prog(i, [enc_s(0x100, 1, 3, 2, OP_STORE),
              enc_i(0x100, 1, 2, 4, OP_LOAD)])
    i.regs[1], i.regs[3] = RAM, 0xDEAD_BEEF
    sr = i.step()
    C.ck("SW commit tuple (addr, wdata, be)",
         (sr.mem_addr, sr.mem_wdata, sr.mem_be, len(sr.stores)),
         (RAM + 0x100, 0xDEAD_BEEF, 0xF, 1))
    C.ck("SW really wrote the RAM array", i.ram[widx(RAM + 0x100)], 0xDEAD_BEEF)
    C.ck("SW commits no register write and no loads",
         (sr.rd, sr.loads), (None, []))
    sr = i.step()
    C.ck("LW round trip: rd/wdata, stores empty",
         (sr.rd, sr.wdata, sr.stores, sr.loads),
         (4, 0xDEAD_BEEF, [], [(RAM + 0x100, 0xDEAD_BEEF)]))
    i = new()
    prog(i, [enc_i(0, 1, 0, 3, OP_LOAD), enc_i(0, 1, 4, 3, OP_LOAD),
              enc_i(0, 1, 1, 3, OP_LOAD), enc_i(0, 1, 5, 3, OP_LOAD)])
    poke(i, RAM + 0x100, 0x1234_7899)
    i.regs[1] = RAM + 0x100
    r = [i.step().wdata for _ in range(4)]
    C.ck("LB 0x99 -> 0xFFFFFF99", r[0], u32(-103))
    C.ck("LBU 0x99 -> 0x99", r[1], 0x99)
    C.ck("LH 0x7899 -> 0x7899", r[2], 0x7899)
    C.ck("LHU 0x7899 -> 0x7899", r[3], 0x7899)
    i = new()
    prog(i, [enc_s(0, 1, 2, 0, OP_STORE),
              enc_s(0, 1, 2, 1, OP_STORE)])
    poke(i, RAM + 0x100, 0xFFFF_FFFF)
    i.regs[1] = RAM + 0x100
    i.regs[2] = 0x0000_00AB
    sr = i.step()
    C.ck("SB at addr%4==0 -> be=0b0001",
         (sr.mem_be, i.ram[widx(RAM + 0x100)]), (0b0001, 0xFFFF_FFAB))
    i.regs[2] = 0x1234_CDDE
    sr = i.step()
    C.ck("SH at addr%4==0 -> be=0b0011",
         (sr.mem_be, i.ram[widx(RAM + 0x100)]), (0b0011, 0xFFFF_CDDE),
         "epv32_core.v:70's off[0] arm is unreachable: addr%4==2 never commits")
    i = new()
    prog(i, [enc_i(1, 1, 0, 5, OP_LOAD)])
    i.regs[1] = RAM + 0x100
    poke(i, RAM + 0x100, 0xFFFF_FFAB)
    sr = i.step()
    C.ck("LB at addr%4==1 does NOT fault and reads byte 1 (M6 hardware path)",
         (sr.trap, sr.wdata), (None, 0xFFFF_FFFF))


    pat_w, pat_w1 = 0x4433_2211, 0x8877_6655
    for f3v, nmv, offv, wantv in (
            (0, "lb", 0, 0x0000_0011), (0, "lb", 1, 0x0000_0022),
            (0, "lb", 3, 0x0000_0044), (4, "lbu", 3, 0x0000_0044),
            (1, "lh", 0, 0x0000_2211), (1, "lh", 2, 0x0000_4433),
            (1, "lh", 1, 0x0000_3322), (5, "lhu", 1, 0x0000_3322),
            (5, "lhu", 3, 0x0000_5544), (2, "lw", 0, 0x4433_2211),
            (2, "lw", 1, 0x5544_3322), (2, "lw", 2, 0x6655_4433),
            (2, "lw", 3, 0x7766_5544)):
        z = new()
        prog(z, [enc_i(offv, 1, f3v, 5, OP_LOAD)])
        poke(z, RAM + 0x100, pat_w)
        poke(z, RAM + 0x104, pat_w1)
        z.regs[1] = RAM + 0x100
        C.ck("%s @addr%%4==%d (off=%d 取字节 %d..%d)"
             % (nmv, offv, offv, offv, offv + (1 if f3v in (0, 4) else
                                               (2 if f3v in (1, 5) else 3))),
             (z.step().trap, z.regs[5]), (None, wantv))

    global ADDR_OK_OLDED_ALIGNMENT
    keep3 = ADDR_OK_OLDED_ALIGNMENT
    ADDR_OK_OLDED_ALIGNMENT = True
    i2 = new()
    prog(i2, [enc_i(1, 1, 0, 5, OP_LOAD)])
    i2.regs[1] = RAM + 0x100
    poke(i2, RAM + 0x100, 0xFFFF_FFAB)
    C.ck("quirk 3 (legacy addr_ok demanded %4==0) still reproducible on demand",
         i2.step().trap.cause, EXC_LAF, "quirk 3")
    ADDR_OK_OLDED_ALIGNMENT = keep3
    i3 = new()
    prog(i3, [enc_i(1, 1, 2, 5, OP_LOAD)])
    i3.regs[1] = RAM + 0x100
    poke(i3, RAM + 0x100, 0xFFFF_FFAB)
    poke(i3, RAM + 0x104, 0xDDCC_BBAA)
    sr = i3.step()
    C.ck("LW across a word boundary is assembled from two aligned reads (M6)",
         (sr.trap, sr.wdata), (None, 0xAAFF_FFFF))
    i4 = new()
    prog(i4, [enc_s(1, 1, 5, 2, OP_STORE)])
    i4.regs[1] = RAM + 0x100
    i4.regs[5] = 0x4433_2211
    poke(i4, RAM + 0x100, 0x0000_0000)
    poke(i4, RAM + 0x104, 0x0000_0000)
    sr = i4.step()


    C.ck("SW at addr%4==1 lands across two words, be is the byte-lane union",
         (sr.mem_addr, sr.mem_wdata, sr.mem_be,
          i4.ram[widx(RAM + 0x100)], i4.ram[widx(RAM + 0x104)]),
         (RAM + 0x101, 0x4433_2211, 0b1111, 0x3322_1100, 0x0000_0044))
    i = new()
    prog(i, [enc_i(0x10, 0, 2, 3, OP_LOAD)])
    poke(i, RAM + 0x10, 0xCAFE_F00D)
    C.ck("rs1=x0 bases the address at 0, so 16(x0) is off the map -> cause 5",
         i.step().trap.cause, EXC_LAF)
    i = new()
    prog(i, [enc_i(-4, 1, 2, 3, OP_LOAD)])
    poke(i, RAM + 0x100, 0xCAFE_F00D)
    i.regs[1] = RAM + 0x104
    C.ck("LW with a negative imm_i reads x1-4", i.step().wdata, 0xCAFE_F00D)
    i = new()
    prog(i, [enc_s(-4, 1, 2, 2, OP_STORE)])
    i.regs[1], i.regs[2] = RAM + 0x104, 0xFEED_FACE
    sr = i.step()
    C.ck("SW with a negative imm_s writes x1-4",
         (sr.mem_addr, i.ram[widx(RAM + 0x100)]), (RAM + 0x100, 0xFEED_FACE))
    C.ck("load_image is little-endian and byte granular",
         (lambda z: (z.load_image(RAM + 0x20, bytes([1, 2, 3, 4, 5])),
                     [z.ram[widx(RAM + 0x20)], z.ram[widx(RAM + 0x24)]])[1])
         (new()), [0x0403_0201, 5])
    C.ck("reads of unwritten words return 0 (sparse RAM)", new().ram.get(4095, 0), 0)


    print("\n=== 4. precise traps and RTL priority order ===")


    global SUPPORT_MISALIGNED
    i = new()
    prog(i, [enc_i(2, 1, 2, 3, OP_LOAD)])
    poke(i, RAM + 0x100, 0x1122_3344)
    i.regs[1] = RAM + 0x100
    i.mtvec = RAM + 0x80
    sr = i.step()
    C.ck("hardware tier (M6): LW at addr%4==2 splits across two words, no trap",
         (sr.trap, sr.wdata), (None, 0x0000_1122))
    keep_ms = SUPPORT_MISALIGNED
    SUPPORT_MISALIGNED = False
    i = new()
    prog(i, [enc_i(2, 1, 2, 3, OP_LOAD)])
    poke(i, RAM + 0x100, 0x1122_3344)
    i.regs[1] = RAM + 0x100
    i.mtvec = RAM + 0x80
    sr = i.step()
    C.ck("trapping tier (=SUPPORT_UNALIGNED 0): cause 4, mtval = faulting address",
         (sr.trap.cause if sr.trap else None, i.mcause, i.mtval),
         (EXC_LAMF, 4, RAM + 0x102))
    C.ck("... nothing commits: rd None, retired False, minstret 0",
         (sr.rd, sr.retired, i.n_instr, sr.loads), (None, False, 0, []))
    C.ck("... mepc = pc with bit0 cleared, pc = mtvec_base (mode bits masked)",
         (i.mepc, sr.next_pc), (RAM, RAM + 0x80))
    i = new()
    prog(i, [enc_s(2, 1, 3, 2, OP_STORE)])
    i.regs[1], i.regs[3] = RAM + 0x100, 7
    sr = i.step()
    C.ck("trapping tier: UNALIGNED SW reports cause 6 and writes nothing",
         (sr.trap.cause, i.ram.get((RAM + 0x100) >> 2, 0)), (EXC_SAMF, 0))
    SUPPORT_MISALIGNED = keep_ms
    i = new()
    prog(i, [enc_i(0, 1, 2, 3, OP_LOAD)])
    i.regs[1] = 0xC000_0000
    C.ck("LW from aligned-but-unmapped -> cause 5", i.step().trap.cause, EXC_LAF)
    i = new()
    prog(i, [enc_s(0, 1, 2, 2, OP_STORE)])
    i.regs[1] = ADDR_RAM_BASE + 0x40000
    i.regs[2] = 1
    C.ck("aligned SW one word past the last RAM word -> cause 7",
         i.step().trap.cause, EXC_SAF)
    i = new()
    prog(i, [enc_i(2, 1, 1, 3, OP_LOAD)])
    poke(i, RAM + 0x100, 0x1122_3344)
    i.regs[1] = RAM + 0x100
    C.ck("M6 tier: LH at addr%4==2 is aligned for a halfword -> reads, no fault",
         i.step().wdata, 0x0000_1122,
         "旧核在这里报 5 而不是取值: 那是 legacy addr_ok 的档位, 下面单独复现")
    i = new()
    prog(i, [enc_i(3, 1, 5, 3, OP_LOAD)])
    poke(i, RAM + 0x100, 0x1122_3344)
    poke(i, RAM + 0x104, 0x0000_0077)
    i.regs[1] = RAM + 0x100
    C.ck("M6 tier: LHU at addr%4==3 splits across the two words",
         i.step().wdata, 0x0000_7711)
    keep3b = ADDR_OK_OLDED_ALIGNMENT
    ADDR_OK_OLDED_ALIGNMENT = True
    i = new()
    prog(i, [enc_i(2, 1, 1, 3, OP_LOAD)])
    poke(i, RAM + 0x100, 0x1122_3344)
    i.regs[1] = RAM + 0x100
    C.ck("legacy tier: LH at addr%4==2 -> LOAD ACCESS FAULT, not misaligned",
         i.step().trap.cause, EXC_LAF,
         "quirk 3: 老核的 addr_ok 要求每个访问 %4==0")
    ADDR_OK_OLDED_ALIGNMENT = keep3b
    i = new()
    prog(i, [0xFFFF_FFFF])
    i.mtvec = RAM + 0x40
    sr = i.step()
    C.ck("ILLEGAL instruction -> cause 2, mtval = whole instruction word",
         (sr.trap.cause if sr.trap else None, i.mcause, i.mtval),
         (EXC_ILLEGAL, 2, 0xFFFF_FFFF))
    for w, nm, want in (
            (enc_i(0, 0, 4, 0, OP_SYSTEM), "SYSTEM funct3=4 (csr_f3_bad)", 2),
            (enc_r(0x7F, 0, 1, 0, 2, OP_OP), "OP funct7=0x7F (reg_op_bad)", 2),
            (enc_r(0, 0, 1, 4, 2, OP_OP), "OP funct3=4 f7=0 = XOR (legal)", None),
            (enc_b(4, 1, 2, 2), "BRANCH funct3=2 (br_f3_bad)", 2),
            (enc_i(0, 1, 3, 2, OP_LOAD), "LOAD funct3=3 (ld_f3_bad)", 2),
            (enc_s(0, 1, 2, 3, OP_STORE), "STORE funct3=3 (st_f3_bad)", 2),
            (enc_i(0, 1, 1, 3, OP_JALR), "JALR funct3=1 (other_f3_bad)", 2),
            (enc_i(0x123, 0, 0, 0, OP_SYSTEM), "SYSTEM code 0x123 (sys_bad)", 2),
            (enc_i(0, 1, 7, 2, OP_LOAD), "LOAD funct3=7 NOT rejected (quirk 5)", None),
            (0x0000_007F, "opcode 0x7F unknown", 2),
            (enc_r(1, 2, 1, 4, 4, OP_OP), "OP f7=1 funct3=4 = DIV (legal)", None)):
        i = new()
        prog(i, [w])
        i.regs[1], i.regs[2] = RAM + 0x100, 4
        sr = i.step()
        C.ck(nm, sr.trap.cause if sr.trap else None, want)

    i = new()
    poke(i, RAM, 0xFFFF_FFFF)
    i.pc = 0xC000_0000
    i.mtvec = RAM + 0x40
    sr = i.step()
    C.ck("priority: illegal decode beats instruction access fault",
         (sr.trap.cause, i.mtval), (EXC_ILLEGAL, 0xFFFF_FFFF),
         "epv32_core.v:426 tests ill_exc before fetch_err")
    i = new()
    poke(i, RAM, enc_i(0, 0, 0, 0, OP_OPIMM))
    i.pc = 0xC000_0000
    i.mtvec = RAM + 0x40
    sr = i.step()
    C.ck("instruction access fault: bad EX pc -> cause 1, mtval = pc",
         (sr.trap.cause, i.mcause, i.mtval), (EXC_IAF, 1, 0xC000_0000))
    i = new()
    prog(i, [0x30200073])
    i._csr_write(0x341, 0xC000_0001)
    i.mtvec = RAM + 0x40
    i.step()
    C.ck("mret to a bad address: mepc write cleared bit0, pc = mepc",
         (i.pc, i.mepc), (0xC000_0000, 0xC000_0000))
    sr = i.step()
    C.ck("... and the next fetch faults with cause 1", sr.trap.cause, EXC_IAF)


    print("\n=== 5. ebreak / ecall / mret / wfi ===")
    i = new()
    prog(i, [0x00100073])
    i.mtvec = RAM + 0x40
    sr = i.step()
    C.ck("EBREAK -> cause 3, mtval = pc", (sr.trap.cause, i.mtval, i.mcause),
         (EXC_BREAK, RAM, 3))
    C.ck("... trapped instruction does not retire", i.n_instr, 0)
    i = new()
    prog(i, [0x00000073])
    i.mtvec = RAM + 0x40
    i.mstatus = 1 << 3
    sr = i.step()
    C.ck("ECALL from M -> cause 11, mtval 0", (sr.trap.cause, i.mtval), (EXC_ECM, 0))
    C.ck("... MIE cleared, MPIE <- MIE, MPP forced to 11", i.mstatus,
         0x1800 | 0x80, "mstatus = 0x%08x" % i.mstatus)
    i.mstatus = 0
    i._enter_trap(StepResult(), 11, False, 0)
    C.ck("... MPIE <- 0 when MIE was already 0", i.mstatus, 0x1800)
    i = new()
    prog(i, [0x00000073])
    poke(i, RAM + 0x40, 0x30200073)
    i.mtvec = RAM + 0x40
    i.mstatus = 1 << 3
    i.step()
    C.ck("handler entry: pc = mtvec, mepc = ecall pc", (i.pc, i.mepc),
         (RAM + 0x40, RAM))
    before = i.n_instr
    sr = i.step()
    C.ck("MRET: pc <- mepc[31:1]0, MIE <- MPIE, MPIE <- 1",
         (i.pc, i.mstatus), (RAM, 0x1800 | 0x08 | 0x80))
    C.ck("MRET never retires (ex_commit excludes mret_go)",
         (i.n_instr, before, sr.retired, sr.rd), (0, 0, False, None))
    i = new()
    prog(i, [0x10500073])
    sr = i.step()
    C.ck("WFI = NOP (retires, pc+4, no reg write)",
         (sr.rd, i.pc, i.n_instr), (None, RAM + 4, 1))
    i = new()
    prog(i, [enc_i(0, 0, 0, 0, OP_FENCE), enc_i(0, 0, 1, 0, OP_FENCE)])
    sr = i.step()
    C.ck("FENCE = NOP", (sr.rd, i.pc, i.n_instr), (None, RAM + 4, 1))
    sr = i.step()
    C.ck("FENCE.I (funct3=1) = NOP", (sr.rd, i.pc, i.n_instr), (None, RAM + 8, 2))


    print("\n=== 6. Zicsr + machine-mode CSRs ===")
    i = new()
    prog(i, [enc_i(0x340, 1, 1, 0, OP_SYSTEM),
              enc_i(0x340, 0, 2, 2, OP_SYSTEM),
              enc_i(0x340, 3, 3, 0, OP_SYSTEM)])
    i.regs[1] = 0xCAFE_BABE
    sr = i.step()
    C.ck("CSRRW with rd=x0: no commit, CSR still written",
         (sr.rd, i.mscratch), (None, 0xCAFE_BABE))
    sr = i.step()
    C.ck("CSRRS with rs1=x0: reads the old value, write suppressed",
         (sr.wdata, i.mscratch), (0xCAFE_BABE, 0xCAFE_BABE))
    i.regs[3] = 0xCAFE_BABE
    sr = i.step()
    C.ck("CSRRC clears exactly the bits it read", (sr.rd, i.mscratch),
         (None, 0))
    i = new()
    prog(i, [enc_i(0x340, 9, 6, 2, OP_SYSTEM)])
    sr = i.step()
    C.ck("CSRRWI writes the 5-bit zimm, rd gets the old value",
         (sr.wdata, i.mscratch), (0, 9))
    i = new()
    prog(i, [enc_i(0x340, 9, 7, 2, OP_SYSTEM)])
    i.mscratch = 0x0000_000F
    C.ck("CSRRCI clears the zimm bits", (i.step().wdata, i.mscratch), (0x0F, 0x06))
    i = new()
    prog(i, [enc_i(0x5FF, 1, 1, 2, OP_SYSTEM)])
    i.regs[1] = 0xDEAD
    sr = i.step()
    C.ck("undefined CSR: NO TRAP, rd <- 0, write ignored",
         (sr.trap, sr.wdata, i._csr_read(0x5FF)), (None, 0, 0),
         "deliberate documented boundary, epv32_csr.v:10-12")
    i = new()
    C.ck("misa == 0x40001200", i._csr_read(0x301), 0x4000_1200)
    C.ck("mvendorid/marchid/mhartid = 0, mimpid = IMPID",
         [i._csr_read(a) for a in (0xF11, 0xF12, 0xF14, 0xF13)], [0, 0, 0, 3])
    i = new()
    C.ck("mstatus reads 0 out of reset (MPP not forced until written)",
         (i.mstatus, i._csr_read(0x300)), (0, 0))
    i._csr_write(0x300, 0xFFFF_FFFF)
    C.ck("a mstatus write only ever lands MIE / MPIE / MPP=11",
         (i.mstatus, i._csr_read(0x300)), (0x1888, 0x1888))
    i._csr_write(0x300, 0)
    C.ck("... and clearing it can never clear MPP", i.mstatus, 0x1800)
    i._csr_write(0x300, 0x8)
    C.ck("MIE is settable, MPIE stays 0, MPP stays 11", i.mstatus, 0x1808)
    i = new()
    i._csr_write(0x341, 0x1113)
    C.ck("mepc write clears bit0", i.mepc, 0x1112)
    i._csr_write(0x305, 0x8000_0103)
    C.ck("mtvec keeps the raw mode bits (no WARL masking)", i.mtvec, 0x8000_0103)
    i._csr_write(0x344, 0xFFFF)
    C.ck("mip is read-only", i.mip, 0)
    i._csr_write(0x301, 0xFFFF_FFFF)
    C.ck("misa write ignored", i._csr_read(0x301), 0x4000_1200)
    i._csr_write(0xB00, 0x1234)
    C.ck("M9: mcycle accepts a write (it used to be swallowed)",
         i._csr_read(0xB00), 0x1234)
    i._csr_write(0xB80, 0x5)
    C.ck("M9: mcycleh composes into the same 64-bit counter",
         i._csr_read(0xB00) | (i._csr_read(0xB80) << 32), 0x5_0000_1234)
    i = new()
    i._csr_write(0xB02, 0xFFFF_FFFF)
    i._csr_write(0xB82, 0xFFFF_FFFF)
    C.ck("M9: two half-writes make ONE 64-bit minstret",
         i.n_instr, 0xFFFF_FFFF_FFFF_FFFF)


    i = new()
    prog(i, [enc_i(0xFFF, 0, 0, 5, OP_OPIMM),
             enc_i(0xB02, 5, 1, 0, OP_SYSTEM),
             enc_i(0xB82, 5, 1, 0, OP_SYSTEM),
             enc_i(0, 0, 0, 0, OP_OPIMM),
             enc_i(0xB02, 0, 2, 4, OP_SYSTEM),
             enc_i(0xB82, 0, 2, 6, OP_SYSTEM)])
    _ = [i.step() for _ in range(4)]
    C.ck("M9: the writer instruction suppresses its own increment (low)",
         i.step().wdata, 0)
    C.ck("M9: ... and the high half reads back 0 too", i.step().wdata, 0)
    i = new()
    i.n_instr = 3
    prog(i, [enc_i(0xB02, 0, 1, 0, OP_SYSTEM),
             enc_i(0xB02, 0, 2, 4, OP_SYSTEM)])
    i.step()
    C.ck("M9: csrw minstret,x0 leaves exactly 0, not 1", i.n_instr, 0)
    C.ck("M9: the very next read sees the written value", i.step().wdata, 0)
    i = new()
    i.n_instr = 4
    prog(i, [enc_i(0, 0, 0, 0, OP_OPIMM), enc_i(0, 0, 0, 0, OP_OPIMM),
             enc_i(0, 0, 0, 0, OP_OPIMM)])
    i._csr_write(0x320, 0x4)
    i.step()
    i.step()
    C.ck("M9: mcountinhibit.IR freezes minstret", i.n_instr, 4)
    i._csr_write(0x320, 0x0)
    i.step()
    C.ck("M9: ... and clearing IR restarts it", i.n_instr, 5)
    i = new()
    i._csr_write(0x320, 0xFFFF_FFF8)
    C.ck("M9: mcountinhibit is WARL to CY|IR only", i._csr_read(0x320), 0)
    i._csr_write(0x320, 0x7)
    C.ck("M9: mcountinhibit keeps CY and IR, drops TM/HPM",
         i._csr_read(0x320), 0x5)
    i = new()
    i._csr_write(0x3B0, 0xFFFF_FFFF)
    C.ck("M9: pmpaddr0 WARL drops the 2 bits with no physical address",
         i._csr_read(0x3B0), 0x3FFF_FFFF)
    i = new()
    i._csr_write(0x3A0, 0xFFFF_FFFF)
    C.ck("M9: pmpcfg0 keeps 6 writable bits per entry",
         i._csr_read(0x3A0), 0x3F3F_3F3F)
    C.ck("M9: ... and that same write locked all four entries",
         [i.pmpcfg[k] & 1 for k in range(PMP_N)], [1] * PMP_N)
    i._csr_write(0x3A0, 0)
    C.ck("M9: a locked pmpcfg cannot be cleared before reset",
         i._csr_read(0x3A0), 0x3F3F_3F3F)
    i._csr_write(0x3B0, 0x12)
    C.ck("M9: the lock protects the paired pmpaddr too",
         i._csr_read(0x3B0), 0)
    i = new()
    i._csr_write(0x3B1, 0x1234_5678)
    C.ck("M9: an unlocked pmpaddr retains all 30 implemented bits",
         i._csr_read(0x3B1), 0x1234_5678)
    C.ck("M9: pmpaddr4 (not implemented) still reads 0 and ignores writes",
         (i._csr_write(0x3B4, 0xFFFF), i._csr_read(0x3B4))[1], 0)
    i = new()
    prog(i, [enc_i(0xB00, 0, 2, 3, OP_SYSTEM),
              enc_i(0xB02, 0, 2, 4, OP_SYSTEM)])
    i.n_instr = 7
    C.ck("csrr x3, mcycle samples the EX-stage clock (IF@0 ID@1 EX@2)",
         i.step().wdata, 2)
    C.ck("csrr x4, minstret reads the retired count", i.step().wdata, 8,
         "the mcycle read itself retired, so minstret is 8 not 7")
    i = new()
    i.cycle = 0x1_0000_0002
    i.n_instr = 0x1_0000_0003
    C.ck("mcycle/mcycleh and cycle/cycleh aliases",
         [i._csr_read(a) for a in (0xB00, 0xB80, 0xC00, 0xC80)], [2, 1, 2, 1])
    C.ck("minstret/minstreth and instret/instreth aliases",
         [i._csr_read(a) for a in (0xB02, 0xB82, 0xC02, 0xC82)], [3, 1, 3, 1])
    i.vcfg = 0x1234
    C.ck("0x7C0 mirrors vcfg", i._csr_read(CSR_VCFG), 0x1234)
    i._csr_write(CSR_VCFG, 0)
    C.ck("0x7C0 mirror is read-only", i.vcfg, 0x1234)
    C.ck("EPV_ENABLE=0 makes the 0x7C0 mirror read 0",
         (lambda z: (setattr(z, "enable_epv", False), z._csr_read(CSR_VCFG))[1])
         (i), 0)


    print("\n=== 7. RV32M with the two RISC-V corner cases ===")
    for op, a, b, want, nm in ((0, 0x0001_0001, 0x0001_0001, 0x0002_0001, "MUL"),
                               (0, 0xFFFF_FFFF, 0x0000_0002, 0xFFFF_FFFE, "MUL -1*2"),
                               (1, 0xFFFF_FFFF, 0xFFFF_FFFF, 0x0000_0000, "MULH -1*-1"),
                               (1, 0xFFFF_FFFF, 0x0000_0002, 0xFFFFFFFF, "MULH -1*2"),
                               (3, 0xFFFF_FFFF, 0xFFFF_FFFF, 0xFFFF_FFFE, "MULHU"),
                               (2, 0xFFFF_FFFF, 0x0000_0002, 0xFFFFFFFF, "MULHSU -1*2u"),
                               (2, 0x8000_0000, 0xFFFF_FFFF, 0x8000_0000,
                                "MULHSU INT_MIN*(2^32-1): -2^63+2^31"),
                               (4, u32(-20), 3, u32(-6), "DIV -20/3 trunc"),
                               (5, 0xFFFF_FFFF, 2, 0x7FFF_FFFF, "DIVU"),
                               (6, u32(-7), 2, u32(-1), "REM -7%2 = -1"),
                               (7, 0xFFFF_FFFF, 2, 1, "REMU"),
                               (6, 17, 5, 2, "REM 17%5"),
                               (4, 0x8000_0000, 0xFFFF_FFFF, 0x8000_0000,
                                "DIV INT_MIN/-1 -> INT_MIN"),
                               (6, 0x8000_0000, 0xFFFF_FFFF, 0,
                                "REM INT_MIN%-1 -> 0"),
                               (4, 12, 0, MASK32, "DIV by zero -> -1"),
                               (5, 12, 0, MASK32, "DIVU by zero -> -1"),
                               (6, 12, 0, 12, "REM by zero -> dividend"),
                               (7, 12, 0, 12, "REMU by zero -> dividend")):
        i = new()
        prog(i, [enc_r(1, 2, 1, op, 5, OP_OP)])
        i.regs[1], i.regs[2] = a, b
        C.ck(nm, i.step().wdata, want)
    C.ck("REM with a negative dividend keeps the dividend's sign (RTL sign fix)",
         ISS.muldiv(6, u32(-9), u32(-3)), u32(0))
    C.ck("MULHSU INT_MIN * INT_MAX: -2^62+2^31 -> high 0xC0000000",
         ISS.muldiv(2, 0x8000_0000, 0x7FFF_FFFF), 0xC000_0000)

    global MIRROR_RTL_DECODE_BUGS


    keep = MIRROR_RTL_DECODE_BUGS
    divw = enc_r(1, 2, 1, 4, 4, OP_OP)
    sllw = enc_i(4, 1, 1, 3, OP_OPIMM)
    outs = []
    for flag in (False, True):
        MIRROR_RTL_DECODE_BUGS = flag
        i = new()
        prog(i, [divw])
        i.regs[1], i.regs[2] = 20, 4
        sr = i.step()
        outs.append((sr.trap.cause if sr.trap else None, sr.wdata))
        i = new()
        prog(i, [sllw])
        i.regs[1] = 1
        sr = i.step()
        outs.append((sr.trap.cause if sr.trap else None, sr.wdata))
    MIRROR_RTL_DECODE_BUGS = keep
    C.ck("MIRROR_RTL_DECODE_BUGS 两侧一致 (DIV/SLLI 都不再被判非法)",
         outs, [(None, 5), (None, 16), (None, 5), (None, 16)])
    C.ck("旧 RTL 形状确实会把 DIV 与 SLLI 判非法 (合流断言不是空跑)",
         [md_bad_legacy(OP_OP, 4, 1), imm_bad_legacy(OP_OPIMM, 1, 0),
          md_bad_spec(OP_OP, 4, 1), imm_bad_spec(OP_OPIMM, 1, 0)],
         [True, True, False, False])
    C.ck("... and the flag is restored", MIRROR_RTL_DECODE_BUGS, keep)


    print("\n=== 8. machine timer interrupt ===")
    i = new()
    prog(i, [enc_i(1, 0, 0, 1, OP_OPIMM),
              enc_b(-4, 0, 0, 0)])
    poke(i, RAM + 0x40, 0x00000073)
    i.mtvec = RAM + 0x40
    i.mie = 1 << 7
    i.mstatus = 1 << 3
    i.mtimecmp = 3
    hit = None
    for _ in range(20):
        sr = i.step()
        if sr.trap is not None and sr.trap.is_irq:
            hit = sr
            break
    C.ck("TIMER IRQ: mcause = (1<<31)|7", i.mcause, (1 << 31) | 7)
    C.ck("... taken at the trap vector with mtval = 0", (i.pc, i.mtval),
         (RAM + 0x40, 0))
    C.ck("... the interrupted instruction does not commit",
         (hit.retired, hit.rd), (False, None))
    C.ck("... MIE cleared, MPIE set from the old MIE",
         (i.mstatus & 0x8, i.mstatus & 0x80), (0, 0x80))
    C.ck("... mepc = the preempted pc", i.mepc, RAM + 4)
    C.ck("... minstret counted the one instruction that retired first: "
         "mtime hits mtimecmp=3 during the branch's own EX (cycle 3)",
         i.n_instr, 1)
    C.ck("... the IRQ never re-fires because MIE is now 0",
         i._irq_pending(), None)
    for mode, want, nm in ((0, RAM + 0x100, "mode 0 (Direct)"),
                           (1, RAM + 0x11C, "mode 1 (Vectored, per spec)"),
                           (2, RAM + 0x100, "mode 2 (reserved -> direct)"),
                           (3, RAM + 0x100, "mode 3 (reserved -> direct)")):
        i = new()
        prog(i, [enc_b(0, 0, 0, 0)])
        i.mtvec = (RAM + 0x100) | mode
        i.mie, i.mstatus = 1 << 7, 1 << 3
        i.mtimecmp = 0
        i.step()
        C.ck("IRQ %s -> target 0x%08x" % (nm, want), i.pc, want,
             "cause 7 in vectored mode: base + 4*7 = +28")
    global MIRROR_RTL_MTVEC_MODE_BIT
    keep_m = MIRROR_RTL_MTVEC_MODE_BIT
    MIRROR_RTL_MTVEC_MODE_BIT = True
    i = new()
    prog(i, [enc_b(0, 0, 0, 0)])
    i.mtvec = (RAM + 0x100) | 1
    i.mie, i.mstatus = 1 << 7, 1 << 3
    i.mtimecmp = 0
    i.step()
    C.ck("MIRROR_RTL_MTVEC_MODE_BIT: the RTL reads mtvec[1], so mode 1 is DIRECT",
         i.pc, RAM + 0x100, "epv32_csr.v:81 `wire vmode_vec = mtvec[1];`")
    j = new()
    prog(j, [enc_b(0, 0, 0, 0)])
    j.mtvec = (RAM + 0x100) | 2
    j.mie, j.mstatus = 1 << 7, 1 << 3
    j.mtimecmp = 0
    j.step()
    C.ck("... and mode 2 is the one the RTL treats as vectored", j.pc, RAM + 0x11C)
    MIRROR_RTL_MTVEC_MODE_BIT = keep_m
    i = new()
    prog(i, [enc_b(0, 0, 0, 0)])
    i.mtvec = RAM + 0x40
    i.mie = 1 << 7
    i.mstatus = 0
    i.mtimecmp = 0
    C.ck("mstatus.MIE = 0 masks the interrupt", i.step().trap, None)
    i.mstatus = 1 << 3
    i.mie = 0
    C.ck("mie = 0 masks the interrupt", i.step().trap, None)
    i.mie = 1 << 7
    C.ck("mip bit7 tracks mtime >= mtimecmp", (i.mip >> 7) & 1, 1)
    i.mie = (1 << 11) | (1 << 7) | (1 << 3)
    i.irq_ext = i.irq_soft = True
    C.ck("priority: external (11) beats timer (7) beats soft (3)",
         i._irq_pending(), 11)
    i.irq_ext = False
    C.ck("... then timer (7)", i._irq_pending(), 7)
    i.mie = 1 << 3
    C.ck("... then software (3)", i._irq_pending(), 3)
    i.mie = 1 << 11
    i.irq_soft = False
    C.ck("mie without a matching mip source stays silent", i._irq_pending(), None)
    i = new()
    prog(i, [enc_b(0, 0, 0, 0)] * 4)
    i.cycles_per_step = 8
    i.step()
    C.ck("cycles_per_step hook charges 8 cycles per step", i.cycle, 8)
    i = new()
    prog(i, [enc_b(0, 0, 0, 0)] * 4)
    i.set_cycle_model(lambda iss, k, pc, ins: 100 + 10 * k)
    got = []
    for _ in range(3):
        i.step()
        got.append(i.cycle)
    C.ck("set_cycle_model hook drives the cycle counter", got, [100, 210, 330])


    i = new()
    prog(i, [enc_i(0, 1, 2, 3, OP_LOAD), enc_i(0, 1, 2, 3, OP_LOAD)])
    i.regs[1] = ADDR_TIMER_BASE
    first, second = i.step().wdata, i.step().wdata
    C.ck("mtime counts real cycles; loads sample it at their MEM beat",
         (first, second), (3, 4))
    i = new()
    prog(i, [enc_s(0, 1, 2, 2, OP_STORE),
              enc_i(0, 1, 2, 3, OP_LOAD)])
    i.regs[1], i.regs[2] = ADDR_TIMER_BASE, 100
    must_not_trap(i, 1, "mtime-write")
    C.ck("writing TIMER mtime lands on the edge that ends the store's MEM "
         "beat, so the very next load's MEM beat reads it back unchanged",
         i.mtime, 100)
    C.ck("TIMER mtime is readable as a word", i.step().wdata, 100)
    i = new()
    prog(i, [enc_s(4, 1, 2, 2, OP_STORE),
              enc_i(4, 1, 2, 3, OP_LOAD)])
    i.regs[1], i.regs[2] = ADDR_TIMER_BASE, 0xDEAD_BEEF
    must_not_trap(i, 1, "mtimehi-write")
    C.ck("TIMER mtimehi write lands in bits 63:32", i.mtime >> 32, 0xDEAD_BEEF)
    C.ck("TIMER mtimehi read-back", i.step().wdata, 0xDEAD_BEEF)


    print("\n=== 9. UART / TIMER / SYSC observable behaviour ===")
    i = new()
    prog(i, [enc_s(0, 1, 3, 2, OP_STORE),
              enc_i(4, 1, 4, 3, OP_LOAD)])
    i.regs[1], i.regs[3] = ADDR_UART_BASE, ord('H')
    sr, ok = must_not_trap(i, 2, "uart")
    C.ck("UART DATA write appends the low byte to uart_tx",
         (bytes(sr[0].uart_bytes), bytes(i.uart_tx)), (b"H", b"H"))
    C.ck("UART STATUS reads tx-idle / rx-empty = 1", sr[1].wdata, 1)
    C.ck("a UART store shows up in the commit trace",
         (sr[0].mem_addr, sr[0].mem_be), (ADDR_UART_BASE, 0xF))
    i = new()
    prog(i, [enc_s(0, 1, 3, 0, OP_STORE)])
    i.regs[1], i.regs[3] = ADDR_UART_BASE, 0x1234_5A66
    i.step()
    C.ck("UART DATA keeps only data[7:0]", bytes(i.uart_tx), b"\x66")
    i = new()
    prog(i, [enc_s(8, 1, 3, 2, OP_STORE),
              enc_s(0xC, 1, 3, 2, OP_STORE),
              enc_s(0xC, 1, 3, 2, OP_STORE),
              enc_s(8, 1, 3, 2, OP_STORE)])
    i.regs[1], i.regs[3] = ADDR_TIMER_BASE, 12345
    must_not_trap(i, 1, "tmcmp")
    C.ck("TIMER mtimecmp low write leaves the reset all-ones high half",
         i.mtimecmp, 0xFFFF_FFFF_0000_0000 | 12345)
    i.regs[3] = 0x12
    must_not_trap(i, 1, "tmcmphi")
    C.ck("TIMER mtimecmp high word writable", i.mtimecmp, 0x12_0000_3039)
    i.regs[3] = 0
    must_not_trap(i, 2, "tmcmp-zero")
    C.ck("mtimecmp = 0 makes mtime >= mtimecmp, so mip bit7 rises",
         (i.mip >> 7) & 1, 1)
    C.ck("... and mtimecmph = 0 clears the top half", i.mtimecmp, 0)
    i = new()
    prog(i, [enc_s(0, 1, 3, 2, OP_STORE)])
    i.regs[1], i.regs[3] = ADDR_SYSC_BASE, 0x5A
    try:
        i.step()
        C.ck("SYSC COMMIT raises SimHalt", "no exception raised", "SimHalt")
    except SimHalt as h:
        C.ck("SYSC COMMIT raises SimHalt(written value)", h.value, 0x5A)
        C.ck("... StepResult.halt carries the same value", h.step.halt, 0x5A)
    i = new()
    C.ck("SYSC SYSID reads the platform signature",
         i._read_word(ADDR_SYSC_BASE + SYSC_OF_SYSID), SYSC_SYSID)
    C.ck("SYSC CTRL is not implemented: reads 0",
         i._read_word(ADDR_SYSC_BASE + SYSC_OF_CTRL), 0)
    C.ck("UART DIV reads back the reset divisor",
         i._read_word(ADDR_UART_BASE + UART_OF_DIV), 434)
    C.ck("addr_ok (M6): RAM / UART aligned / UART+2 / hole / last word / past",
         [i.addr_ok(a) for a in (RAM, ADDR_UART_BASE, ADDR_UART_BASE + 2, 0x10,
                                 ADDR_RAM_BASE + 0x3FFFC, ADDR_RAM_BASE + 0x40000)],
         [True, True, True, False, True, False],
         "UART+2 落在外设窗口里就算「在地址图上」; 这次访问合不合法由宽度档决定, "
         "不再由 addr_ok 顺手管对齐")
    keep_leg = ADDR_OK_OLDED_ALIGNMENT
    ADDR_OK_OLDED_ALIGNMENT = True
    C.ck("legacy addr_ok rejected UART+2 too (that is what quirk 3 was)",
         i.addr_ok(ADDR_UART_BASE + 2), False)
    ADDR_OK_OLDED_ALIGNMENT = keep_leg
    C.ck("the whole 64-byte peripheral window decodes",
         [i.addr_ok(ADDR_UART_BASE + 0x3C), i.addr_ok(ADDR_UART_BASE + 0x40),
          i.addr_ok(ADDR_TIMER_BASE), i.addr_ok(ADDR_SYSC_BASE + 0x3C)],
         [True, False, True, True])


    i = new()
    i.uart_div = 1
    prog(i, [enc_s(0, 1, 3, 2, OP_STORE),
              enc_i(4, 1, 4, 4, OP_LOAD)]
              + [enc_i(0, 0, 0, 0, OP_OPIMM)] * 3
              + [enc_i(4, 1, 4, 4, OP_LOAD)] * 8)
    i.regs[1], i.regs[3] = ADDR_UART_BASE, ord('H')
    srs = [i.step() for _ in range(13)]
    polls = [s.wdata for s in srs if s.rd == 4]
    C.ck("UART shifter: 'H' written at bus cycle 3 loads the shifter on the "
         "next edge; tx_run holds cycles 5..14 (divisor 1, 10 bits)",
         polls, [1] + [0] * 7 + [1],
         "the polls sample STATUS at their MEM beats 4, 8..14 and 15")
    C.ck("... and the byte itself still reached uart_tx",
         bytes(i.uart_tx), b"H")


    i = new()
    prog(i, [enc_b(4, 0, 0, 0),
              enc_i(0xB00, 0, 2, 3, OP_SYSTEM)])
    _br = i.step()
    C.ck("a taken branch flushes two slots: the target's EX lands at cycle 5",
         i.step().wdata, 5)
    i = new()
    prog(i, [enc_i(0, 1, 2, 5, OP_LOAD),
              enc_i(0xB00, 5, 2, 2, OP_SYSTEM),
              enc_i(0xB00, 0, 2, 3, OP_SYSTEM)])
    i.regs[1] = RAM + 0x100
    poke(i, RAM + 0x100, 0)
    _a, b, c = i.step(), i.step(), i.step()
    C.ck("load-use hazard costs one ID stall: the dependent CSR reads at 4",
         b.wdata, 4)
    C.ck("... and the pipeline recovers to one EX per cycle (next at 5)",
         c.wdata, 5)
    i = new()
    prog(i, [enc_r(0x01, 2, 1, 6, 5, OP_OP),
              enc_i(0xB00, 0, 2, 3, OP_SYSTEM)])
    _dv = i.step()
    C.ck("DIV freezes EX for 33 beats: the next EX samples mcycle at 35",
         i.step().wdata, 35)
    i = new()
    prog(i, [enc_s(0, 1, 3, 2, OP_STORE),
              enc_r(0, 0, 1, EPV_F3_LVB, 0, OP_CUSTOM0),
              enc_i(0xB00, 0, 2, 3, OP_SYSTEM)])
    i.regs[1] = RAM
    _s0, _s1, s2 = i.step(), i.step(), i.step()
    C.ck("an LVB behind a store waits one grant beat: its last EX is 7 and "
         "the following CSR samples mcycle at 8", s2.wdata, 8)
    i = new()
    prog(i, [enc_r(0, 0, 1, EPV_F3_LVB, 0, OP_CUSTOM0),
              enc_i(0xB00, 0, 2, 3, OP_SYSTEM)])
    i.regs[1] = RAM
    _l0, l1 = i.step(), i.step()
    C.ck("an LVB with a free bus takes 4 beats: the following CSR reads at 6",
         l1.wdata, 6)


    print("\n=== 10. EPV: all 20 opcodes decode legal, field_bad traps ===")
    for w, nm, want in (
            (epv_c0(EPV_F3_LVB, 1, 15, 0), "EPV.LVB v1, 0(x15) legal", None),
            (epv_c0(EPV_F3_SVB, 0, 15, 0, rs2=2), "EPV.SVB v2, 0(x15) legal", None),
            (epv_c0(EPV_F3_MVX, 7, 1, 0), "EPV.MVX v7, x1 legal", None),
            (epv_c0(EPV_F3_XMV, 5, 3, 0), "EPV.XMV x5, v3 legal (rd < 8)", None),
            (epv_c0(EPV_F3_CFG, 0, 1, 0), "EPV.CFG x1 legal", None),
            (epv_c0(EPV_F3_CFGR, 2, 0, 0), "EPV.CFGR x2 legal", None),
            (epv_c1(EPV_F7_VDOT8, 5, 1, 2), "EPV.VDOT8 x5,v1,v2 legal", None),
            (epv_c1(EPV_F7_VMAC4, 3, 1, 2), "EPV.VMAC4 legal", None),
            (epv_c1(EPV_F7_VADD8, 3, 1, 2), "EPV.VADD8 legal", None),
            (epv_c1(EPV_F7_VREQ4, 3, 1, 2), "EPV.VREQ4 legal", None),
            (epv_c1(EPV_F7_VMAX8, 3, 1, 2), "EPV.VMAX8 legal", None),
            (epv_c1(EPV_F7_VRELU8, 3, 1, 0), "EPV.VRELU8 legal", None),
            (epv_c1(EPV_F7_VSRA4, 3, 1, 0), "EPV.VSRA4 legal", None),
            (epv_c1(EPV_F7_VZERO, 3, 3, 0), "EPV.VZERO legal", None),
            (epv_c1(EPV_F7_VPOOL2, 3, 1, 0), "EPV.VPOOL2 legal", None),
            (epv_c1(EPV_F7_VSUB8, 3, 1, 2), "EPV.VSUB8 legal", None),
            (epv_c1(EPV_F7_VMIN8, 3, 1, 2), "EPV.VMIN8 legal", None),
            (epv_c1(EPV_F7_VDOT2T, 3, 7, 6), "EPV.VDOT2T vector fields legal", None),


            (epv_c0(EPV_F3_LVB, 8, 15, 0), "LVB rd=8 legal (rd not a vec field)", None),
            (epv_c0(EPV_F3_SVB, 8, 15, 0), "SVB [11:7]=8 legal (vs3, unchecked)", None),
            (epv_c0(EPV_F3_CFGR, 11, 0, 0), "CFGR x11 legal (the nn_bench encoding)", None),
            (epv_c0(EPV_F3_XMV, 8, 3, 0), "XMV rd=8 legal (rd is a GPR)", None),
            (epv_c0(EPV_F3_CFG, 0, 8, 0), "CFG rs1=8 legal (C0 never checks rs1)", None),
            (epv_c0(EPV_F3_MVX, 1, 1, 0, rs2=8), "MVX rs2=8 legal (rs2 unchecked)", None),
            (epv_c0(EPV_F3_MVX, 15, 1, 0), "MVX vd=15 legal (legacy encoding)", None),
            (epv_c0(EPV_F3_MVX, 16, 1, 0), "MVX vd=16 legal", None),
            (epv_c0(EPV_F3_MVX, 17, 1, 0), "MVX vd=17 legal", None),
            (epv_c0(EPV_F3_MVX, 18, 1, 0), "MVX vd=18 legal", None),
            (epv_c0(EPV_F3_MVX, 19, 1, 0), "MVX vd=19 legal", None),
            (epv_c0(EPV_F3_MVX, 20, 1, 0), "MVX vd=20 -> illegal (rd_is_vec)", 2),
            (epv_c1(EPV_F7_VDOT8, 11, 9, 9), "VDOT8 rd/vs1/vs2 all >=8 legal", None),
            (epv_c1(EPV_F7_VZERO, 3, 8, 8), "VZERO vs1/vs2 >=8 legal", None),
            (epv_c1(EPV_F7_VRELU8, 3, 1, 8), "VRELU8 vs2=8 legal (single-source)", None),
            (epv_c1(EPV_F7_VPOOL2, 3, 1, 8), "VPOOL2 vs2=8 legal (single-source)", None),
            (epv_c1(EPV_F7_VADD8, 15, 15, 15), "C1 vd/vs1/vs2 = 15 legal", None),
            (epv_c1(EPV_F7_VADD8, 16, 17, 16), "C1 v16/v17 legal in all three fields", None),
            (epv_c1(EPV_F7_VADD8, 18, 19, 18), "C1 v18/v19 legal in all three fields", None),
            (epv_c1(EPV_F7_VSRA4, 3, 20, 0), "VSRA4 vs1=20 -> illegal (rs1_is_vec)", 2),
            (epv_c1(EPV_F7_VREQ4, 1, 1, 20), "VREQ4 vs2=20 -> illegal", 2),
            (epv_c1(EPV_F7_VADD8, 1, 1, 20), "C1 vs2=20 -> illegal", 2),
            (epv_c1(EPV_F7_VADD8, 1, 20, 1), "C1 vs1=20 -> illegal (rs1 checked)", 2),
            (epv_c1(EPV_F7_VADD8, 20, 1, 1), "C1 vd=20 -> illegal", 2),
            (epv_c1(EPV_F7_VADD8, 1, 1, 1, f3=1), "C1 funct3!=0 -> illegal", 2),
            (epv_c1(0, 1, 1, 1), "C1 funct7=0 undefined -> illegal", 2),
            (epv_c1(14, 1, 1, 1), "VREQ4.RELU is illegal when the extension is disabled", 2),
            (epv_c1(EPV_F7_VDOT2T, 20, 1, 1), "VDOT2T vd>=20 -> illegal", 2),
            (epv_c1(EPV_F7_VDOT2T, 1, 20, 1), "VDOT2T vs1>=20 -> illegal", 2),
            (epv_c1(EPV_F7_VDOT2T, 1, 1, 20), "VDOT2T vs2>=20 -> illegal", 2),
            (epv_c1(EPV_F7_VDOT2T, 1, 1, 1, f3=1), "VDOT2T funct3!=0 -> illegal", 2),
            (epv_c0(6, 1, 1, 0), "C0 funct3=6 undefined -> illegal", 2),
            (epv_c0(7, 1, 1, 0), "C0 funct3=7 undefined -> illegal", 2)):
        i = new()
        prog(i, [w])
        i.regs[15] = RAM + 0x2000
        sr = i.step()
        C.ck(nm, sr.trap.cause if sr.trap else None, want,
             "mtval must be the instruction word: 0x%08x" % sr.instr)


    for n in range(32):
        want = None if n < EPV_VRF_WORDS else EXC_ILLEGAL
        for w, nm in (
                (epv_c0(EPV_F3_MVX, n, 1, 0), "MVX rd"),
                (epv_c0(EPV_F3_LVB, 0, 9, 0, rs2=n), "LVB rs2"),
                (epv_c0(EPV_F3_SVB, 0, 9, 0, rs2=n), "SVB rs2"),
                (epv_c0(EPV_F3_XMV, 1, 0, n), "XMV rs2"),
                (epv_c1(EPV_F7_VADD8, n, 1, 2), "VADD8 rd"),
                (epv_c1(EPV_F7_VADD8, 1, n, 2), "VADD8 rs1"),
                (epv_c1(EPV_F7_VADD8, 1, 2, n), "VADD8 rs2"),
                (epv_c1(EPV_F7_VDOT2T, n, 1, 2), "VDOT2T rd"),
                (epv_c1(EPV_F7_VDOT2T, 1, n, 2), "VDOT2T rs1"),
                (epv_c1(EPV_F7_VDOT2T, 1, 2, n), "VDOT2T rs2")):
            i = new()
            prog(i, [w])
            i.regs[9] = RAM + 0x2000
            sr = i.step()
            C.ck("%s=%d: %s" % (nm, n, "legal" if want is None else "illegal"),
                 sr.trap.cause if sr.trap else None, want)
    i = new()
    prog(i, [epv_c1(EPV_F7_VADD8, 1, 1, 2)])
    i.enable_epv = False
    C.ck("EPV_ENABLE=0: CUSTOM1 becomes an illegal instruction",
         i.step().trap.cause, EXC_ILLEGAL)
    i = new()
    prog(i, [epv_c1(EPV_F7_VDOT2T, 9, 1, 2)])
    i.tmac_enable = False
    C.ck("EPV_TMAC_ENABLE=0: VDOT2T becomes an illegal instruction",
         i.step().trap.cause, EXC_ILLEGAL)

    i = new()
    acts = bytes16(-128, 127, -1, 0, 1, -7, 9, 42, -42, 7, -9, 3, 2, -3, 11, -11)
    tern = sum((0, 1, 2, 3)[i & 3] << (2 * i) for i in range(64))
    i.vregs[1], i.vregs[2], i.vregs[3] = acts, tern, words4(100, 100, 100, 100)
    prog(i, [epv_c1(EPV_F7_VDOT2T, 3, 1, 2)])
    want = []
    for k in range(4):
        dot = sum(v_lane_i8(acts, i) * ((-1, 0, 1, 0)[(16*k+i) & 3])
                  for i in range(16))
        want.append(u32(100 + dot))
    sr = i.step()
    C.ck("VDOT2T decodes four ternary groups and accumulates int32 lanes",
         (sr.rd, lanes_w(i.vregs[3])), (None, want))
    i = new()
    i.vregs[1] = words4(*([0x7f7f7f7f] * 4))
    i.vregs[2] = sum(2 << (2*i) for i in range(64))
    prog(i, [epv_c1(EPV_F7_VDOT2T, 3, 1, 2)])
    i.step()
    C.ck("VDOT2T all +1 at INT8_MAX gives 4*2032 without saturation",
         lanes_w(i.vregs[3]), [2032] * 4)
    i = new()
    i.vregs[1] = words4(*([0x7f7f7f7f] * 4))
    i.vregs[2] = 0
    prog(i, [epv_c1(EPV_F7_VDOT2T, 3, 1, 2)])
    i.step()
    C.ck("VDOT2T all -1 at INT8_MAX gives 4*-2032 without saturation",
         lanes_w(i.vregs[3]), [u32(-2032)] * 4)
    i = new()
    i.vregs[2] = MASK128
    i.vregs[3] = words4(1, u32(-1), 0x7fffffff, 0x80000000)
    prog(i, [epv_c1(EPV_F7_VDOT2T, 3, 1, 2)])
    i.step()
    C.ck("VDOT2T all-zero weights preserve accumulators exactly",
         lanes_w(i.vregs[3]), [1, u32(-1), 0x7fffffff, 0x80000000])
    i = new()
    i.vregs[1] = words4(*([0x7f7f7f7f] * 4))
    i.vregs[3] = words4(0x7ffffff0, 0x80000010, -1, 0)
    i.vregs[2] = sum(2 << (2*i) for i in range(64))
    prog(i, [epv_c1(EPV_F7_VDOT2T, 3, 1, 2)])
    i.step()
    C.ck("VDOT2T accumulation wraps modulo 2^32, never saturates",
         lanes_w(i.vregs[3]), [u32(0x7ffffff0+2032), u32(0x80000010+2032),
                               2031, 2032])
    i = new()
    prog(i, [epv_c1(EPV_F7_VADD8, 1, 1, 2)])
    i.regs[1] = 0x0BAD_F00D
    C.ck("an EPV instruction never writes a GPR unless it is VDOT8/XMV/CFGR",
         i.step().rd, None)


    print("\n=== 11. EPV.LVB + EPV.VMAC4 + EPV.VDOT8 on a hand-built int8 vector ===")
    b = RAM + 0x2000
    i = new()

    poke(i, b + 0x00, words4(bytes16(1, 2, 3, 4)))
    poke(i, b + 0x04, words4(bytes16(-1, -2, -3, -4)))
    poke(i, b + 0x08, words4(bytes16(10, 10, 10, 10)))
    poke(i, b + 0x0C, words4(bytes16(-128, 127, -128, 127)))


    poke(i, b + 0x20, words4(bytes16(1, 1, 1, 1)))
    poke(i, b + 0x24, words4(bytes16(1, 1, 1, 1)))
    poke(i, b + 0x28, words4(bytes16(2, 3, 4, 5)))
    poke(i, b + 0x2C, words4(bytes16(2, 2, -2, -2)))
    prog(i, [epv_c0(EPV_F3_LVB, 0, 9, 0x000, rs2=1),
              epv_c0(EPV_F3_LVB, 0, 10, 0x000, rs2=2),
              epv_c1(EPV_F7_VZERO, 3, 3, 0),
              epv_c1(EPV_F7_VMAC4, 3, 1, 2),
              epv_c1(EPV_F7_VMAC4, 3, 1, 2),
              epv_c1(EPV_F7_VDOT8, 5, 1, 2)])
    i.regs[9] = b
    i.regs[10] = b + 0x20
    srs, ok = must_not_trap(i, 3, "epv load+zero")
    C.ck("EPV.VZERO cleared v3 before the MACs", i.vregs[3], 0)
    srs2, ok2 = must_not_trap(i, 3, "epv mac+dot")
    srs = srs + srs2
    C.ck("the 6-instruction EPV program retires all 6", i.n_instr, 6)
    C.ck("EPV.LVB lanes are words at base+4k (little-endian)",
         lanes_w(i.vregs[1]), [0x0403_0201, 0xFCFD_FEFF, 0x0A0A_0A0A, 0x7F80_7F80],
         "byte i = bits [8i+7:8i]: 1,2,3,4 -> 0x04030201 by hand")
    C.ck("EPV.LVB v2 comes from the second base register (the imm field is "
         "dead on the R-type encoding)",
         lanes_w(i.vregs[2]), [0x0101_0101, 0x0101_0101, 0x0504_0302, 0xFEFE_0202])

    for vs2, want, nm in ((0, None, "v0"), (7, None, "v7"), (15, None, "v15"),
                          (16, None, "v16"), (17, None, "v17"),
                          (18, None, "v18"), (19, None, "v19"),
                          (20, EXC_ILLEGAL, "v20"), (24, EXC_ILLEGAL, "v24")):
        z = new()
        poke(z, b, words4(0x1111_1111, 0x2222_2222, 0x3333_3333, 0x4444_4444))
        prog(z, [epv_c0(EPV_F3_LVB, 0, 9, 0x000, rs2=vs2)])
        z.regs[9] = b
        srz = z.step()
        C.ck("EPV.LVB destination vector %s is %s"
             % (nm, "legal" if want is None else "illegal"),
             srz.trap.cause if srz.trap else None, want,
             "field_bad checks inst[24:20] = the destination vector number")
    z = new()
    poke(z, b, 0x1111_1111)
    poke(z, b + 4, 0x2222_2222)
    poke(z, b + 8, 0x3333_3333)
    poke(z, b + 12, 0x4444_4444)
    prog(z, [epv_c0(EPV_F3_LVB, 5, 9, 0x000, rs2=3)])
    z.regs[9] = b
    srz = z.step()
    C.ck("EPV.LVB writes the rs2-field vector and ignores rd entirely",
         (z.vregs[3], srz.rd),
         (words4(0x1111_1111, 0x2222_2222, 0x3333_3333, 0x4444_4444), None),
         "rd=5 is x5's number but LVB writes no GPR and no v5")
    C.ck("EPV.LVB byte lanes decode as the hand int8 vector",
         lanes_b(i.vregs[1]),
         [1, 2, 3, 4, 0xFF, 0xFE, 0xFD, 0xFC, 10, 10, 10, 10, 0x80, 0x7F, 0x80, 0x7F])
    C.ck("StepResult lists the vector register written", srs[1].vregs_written, [2])

    C.ck("EPV.VMAC4 per-int32-lane accumulate, run twice",
         lanes_w(i.vregs[3]), [20, u32(-20), 280, 0],
         "lane j = vd.w[j] + sum of bytes 4j..4j+3 products; "
         "expected [20,-20,280,0] got %s" % _fmt(lanes_w(i.vregs[3])))
    C.ck("EPV.VDOT8 16-lane int8 dot product -> GPR", i.regs[5], 140,
         "10 + (-10) + 140 + 0 = 140; VDOT8 writes rd=x5")
    C.ck("EPV.VDOT8 commits a register write and reports it",
         (srs[5].rd, srs[5].wdata), (5, 140))

    i = new()
    i.vregs[1] = bytes16(*([1] * 16))
    i.vregs[2] = bytes16(*([2] * 16))
    i.vregs[4] = words4(1000, u32(-1), 0, 7)
    prog(i, [epv_c1(EPV_F7_VMAC4, 4, 1, 2)])
    i.step()
    C.ck("EPV.VMAC4 accumulates on top of vd and uses lanes 4j..4j+3",
         lanes_w(i.vregs[4]), [1008, 7, 8, 15],
         "every lane gains 4 * (1*2) = 8")
    i = new()
    i.regs[18] = 0x80FF0201
    i.vregs[2] = bytes16(1, 1, 1, 1, 1, 2, 3, 4, 0, 0, 0, -1, -1, 0, 1, 0)
    i.vregs[4] = words4(10, 20, 30, 40)
    prog(i, [epv_c1(EPV_F7_VMAC4S, 4, 18, 2)])
    i.step()
    C.ck("EPV.VMAC4S uses the scalar register and repeats its four signed bytes",
         lanes_w(i.vregs[4]), [u32(-116), u32(-490), 158, 38])

    i = new()
    i.vregs[1] = bytes16(*([-128] * 16))
    i.vregs[2] = bytes16(*([-128] * 16))
    prog(i, [epv_c1(EPV_F7_VDOT8, 6, 1, 2), epv_c1(EPV_F7_VMAC4, 3, 1, 2)])
    i.step()
    C.ck("VDOT8 with 16 lanes of -128 * -128 = 16*16384", i.regs[6], 16 * 16384)
    i.step()
    C.ck("VMAC4 lanes of -128*-128 = 4*16384 each", lanes_w(i.vregs[3]),
         [65536] * 4)


    print("\n=== 12. EPV.SVB / LVB round trip through the memory map ===")
    i = new()
    b = RAM + 0x2100
    v = words4(0x1122_3344, 0x5566_7788, 0x99AA_BBCC, 0xDDEE_FF00)
    i.vregs[0] = v

    prog(i, [epv_c0(EPV_F3_SVB, 0, 9, 0x000, rs2=0),
              epv_c0(EPV_F3_LVB, 0, 9, 0x000, rs2=7),
              epv_c0(EPV_F3_XMV, 5, 0, 0, rs2=7)])
    i.regs[9] = b
    srs, ok = must_not_trap(i, 3, "svb")
    C.ck("EPV.SVB stores 4 words at base+4k, lane k -> word k",
         [i.ram[widx(b) + k] for k in range(4)],
         [0x1122_3344, 0x5566_7788, 0x99AA_BBCC, 0xDDEE_FF00],
         "the hardware strides base + wc*4 (epv32_epv.v o_mem_addr); "
         "EPV_MEM_ADDR_STRIDE_X4=False reproduces the pre-fix one-word walk")
    C.ck("EPV.SVB retires with NO store record (o_tr_memwr=0, quirk 17): "
         "the S projection sees none of the four bus beats",
         (srs[0].stores, srs[0].mem_addr), ([], None),
         "the four beats are real on the bus and land in ram[] above; the "
         "retirement trace -- which the golden comparison reads -- does not "
         "observe them")
    C.ck("EPV.LVB <- EPV.SVB round-trips the vector", i.vregs[7], v)
    C.ck("EPV.XMV takes lane 0 of the rs2-field vector into a GPR (quirk 11)",
         i.regs[5], 0x1122_3344)


    z = new()
    z.vregs[6] = v
    prog(z, [epv_c0(EPV_F3_SVB, 0, 9, 0x000, rs2=6)])
    z.regs[9] = b
    srz = z.step()
    C.ck("EPV.SVB vs2=6 transfers v6's content at exactly base (no imm shift)",
         (srz.stores, [z.ram[widx(b) + k] for k in range(4)]),
         ([], [0x1122_3344, 0x5566_7788, 0x99AA_BBCC, 0xDDEE_FF00]),
         "inst[24:20] is the SOURCE vector number only; the I-type era that "
         "folded it into the address is gone")

    i = new()
    pa, pb, pd = RAM + 0x3000, RAM + 0x3010, RAM + 0x3020
    for k, w in enumerate((0x11223344, 0x55667788, 0x99AABBCC, 0xDDEEFF00)):
        poke(i, pa + 4*k, w)
    for k, w in enumerate((0x01020304, 0x05060708, 0x090A0B0C, 0x0D0E0F10)):
        poke(i, pb + 4*k, w)
    prog(i, [epv_c0(EPV_F3_LVB, 0, 9, 0, rs2=16),
             epv_c0(EPV_F3_LVB, 0, 10, 0, rs2=17),
             epv_c1(EPV_F7_VADD8, 16, 16, 17),
             epv_c0(EPV_F3_SVB, 0, 11, 0, rs2=16),
             epv_c0(EPV_F3_XMV, 12, 0, 17)])
    i.regs[9], i.regs[10], i.regs[11] = pa, pb, pd
    for _ in range(5):
        sr = i.step()
        C.ck("v16/v17 functional instruction retires", sr.trap, None)
    aw = [i.ram[widx(pa) + k] for k in range(4)]
    bw = [i.ram[widx(pb) + k] for k in range(4)]
    want = sum(((((aw[k//4] >> (8*(k%4))) & 0xFF) +
                 ((bw[k//4] >> (8*(k%4))) & 0xFF)) & 0xFF) << (8*k)
               for k in range(16))
    C.ck("LVB v16/v17 -> VADD8 -> SVB v16 round-trip (no aliasing)",
         [i.ram[widx(pd) + k] for k in range(4)],
         [want & 0xFFFFFFFF, (want >> 32) & 0xFFFFFFFF,
          (want >> 64) & 0xFFFFFFFF, (want >> 96) & 0xFFFFFFFF])
    C.ck("XMV v17 reads the second independent register", i.regs[12], 0x01020304)

    i = new()
    pa, pb, pd, pe = RAM + 0x3100, RAM + 0x3110, RAM + 0x3120, RAM + 0x3130
    aw = (0x11223344, 0x55667788, 0x99AABBCC, 0xDDEEFF00)
    bw = (0x01020304, 0x05060708, 0x090A0B0C, 0x0D0E0F10)
    for k, w in enumerate(aw):
        poke(i, pa + 4*k, w)
    for k, w in enumerate(bw):
        poke(i, pb + 4*k, w)
    i.vregs[2], i.vregs[3] = 0xCCCCCCCC, 0xDDDDDDDD
    prog(i, [epv_c0(EPV_F3_LVB, 0, 9, 0, rs2=18),
             epv_c0(EPV_F3_LVB, 0, 10, 0, rs2=19),
             epv_c1(EPV_F7_VADD8, 18, 18, 19),
             epv_c0(EPV_F3_SVB, 0, 11, 0, rs2=18),
             epv_c0(EPV_F3_SVB, 0, 13, 0, rs2=19),
             epv_c0(EPV_F3_XMV, 12, 0, 19)])
    i.regs[9], i.regs[10], i.regs[11], i.regs[13] = pa, pb, pd, pe
    for _ in range(6):
        sr = i.step()
        C.ck("v18/v19 functional instruction retires", sr.trap, None)
    want = sum(((((aw[k//4] >> (8*(k%4))) & 0xFF) +
                 ((bw[k//4] >> (8*(k%4))) & 0xFF)) & 0xFF) << (8*k)
               for k in range(16))
    C.ck("LVB v18/v19 -> VADD8 -> SVB v18 round-trip (no aliasing)",
         [i.ram[widx(pd) + k] for k in range(4)],
         [want & 0xFFFFFFFF, (want >> 32) & 0xFFFFFFFF,
          (want >> 64) & 0xFFFFFFFF, (want >> 96) & 0xFFFFFFFF])
    C.ck("SVB v19 preserves its independent source",
         [i.ram[widx(pe) + k] for k in range(4)], list(bw))
    C.ck("XMV v19 reads lane0 of the new register", i.regs[12], bw[0])
    C.ck("v18/v19 never alias the low-four-bit v2/v3 sentinels",
         (i.vregs[2], i.vregs[3]), (0xCCCCCCCC, 0xDDDDDDDD))

    i = new()
    prog(i, [epv_c0(EPV_F3_SVB, 0, 9, 0, rs2=0)])
    i.vregs[0] = words4(ord('H'), ord('I'), ord('!'), ord('.'))
    i.regs[9] = ADDR_UART_BASE
    sr, ok = must_not_trap(i, 1, "svb-uart")
    C.ck("EPV.SVB into the UART window: 4 bus beats, only off==0 is DATA",
         (bytes(i.uart_tx), sr[0].stores), (b"H", []),
         "beat 1 lands on STATUS (write ignored), beat 2 on DIV, beat 3 on a "
         "void offset: only lane 0 reaches the transmitter; none of the beats "
         "appear as store records")


    print("\n=== 13. EPV.MVX / CFG / CFGR / vcfg field rules ===")
    i = new()
    prog(i, [epv_c0(EPV_F3_MVX, 5, 1, 0),
              epv_c0(EPV_F3_CFG, 0, 1, 0),
              epv_c0(EPV_F3_CFGR, 2, 0, 0)])
    i.regs[1] = 0xF00D_F00D
    must_not_trap(i, 1, "mvx")
    C.ck("EPV.MVX broadcasts the GPR into all 4 int32 lanes", i.vregs[5],
         words4(0xF00D_F00D, 0xF00D_F00D, 0xF00D_F00D, 0xF00D_F00D))
    must_not_trap(i, 1, "cfg")
    C.ck("EPV.CFG writes vcfg = x1 & 0x0003FFFF", i.vcfg, 0x0001_F00D,
         "0xF00DF00D & 0x3FFFF = 0x1F00D; epv32_epv.v:274 masks to 32'h0003_FFFF")
    must_not_trap(i, 1, "cfgr")
    C.ck("EPV.CFGR reads vcfg back into a GPR, and 0x7C0 mirrors it",
         (i.regs[2], i._csr_read(CSR_VCFG)), (0x0001_F00D, 0x0001_F00D))
    i = new()
    prog(i, [epv_c0(EPV_F3_CFG, 0, 1, 0)])
    i.regs[1] = 0xFFFF_FFFF
    i.step()
    C.ck("EPV.CFG keeps vcfg[17:0], bits 31:18 read 0", i.vcfg, 0x0003_FFFF)
    i = new()
    prog(i, [epv_c0(EPV_F3_CFG, 0, 1, 0)])
    i.regs[1] = 1 << 20
    i.step()
    C.ck("a reserved vcfg bit write is ignored (no SAT/RND/S side effect)",
         (i.vcfg, (i.vcfg >> 17) & 1), (0, 0))


    print("\n=== 14. EPV.VREQ4 with a known M / S / RND / RB combination ===")
    b = RAM + 0x2200
    VCFG_REQ = 2 | (3 << 8) | (1 << 16) | (1 << 17)
    C.ck("the hand-built vcfg word", VCFG_REQ, 0x0003_0302)
    i = new()
    i.requant_relu_enable = True
    poke(i, b + 0x00, 1)
    poke(i, b + 0x04, 0xFFFF_FFFF)
    poke(i, b + 0x08, 0x7FFF_FFFF)
    poke(i, b + 0x0C, 0x8000_0000)
    prog(i, [epv_c0(EPV_F3_LVB, 0, 9, 0, rs2=1),
              epv_c0(EPV_F3_CFG, 0, 8, 0),
              epv_c0(EPV_F3_MVX, 2, 10, 0),
              epv_c1(EPV_F7_VREQ4, 3, 1, 2),
              epv_c1(EPV_F7_VRELU8, 4, 3, 0),
              epv_c1(EPV_F7_VREQ4_RELU, 5, 1, 2)])
    i.regs[8], i.regs[9], i.regs[10] = VCFG_REQ, b, 1 << 30
    must_not_trap(i, 6, "vreq4 and vreq4.relu")
    C.ck("EPV.VREQ4 M=2^30 S=2 RND=1 RB=+3 lanes", i.vregs[3] & 0xFF_FFFF_FFFF,
         bytes16(3, 3, 127, -128),
         "t=(acc*2^30+2^30)>>>31 ; r=(t+2)>>>2 ; o=sat8(r+3) "
         "-> [3, 3, 127, -128]")
    C.ck("EPV.VREQ4 zeroes bits [127:32] (epv32_epv.v:213)", i.vregs[3] >> 32, 0)
    C.ck("EPV.VREQ4 result is 4 int8 lanes: word = 0x807F0303", i.vregs[3],
         0x807F_0303)
    C.ck("EPV.VREQ4.RELU matches VREQ4 followed by VRELU8", i.vregs[5], i.vregs[4])
    C.ck("EPV.VREQ4.RELU retains positive saturation and clears negatives", i.vregs[5], 0x007F_0303)

    def req4_lane0(vcfg_val, acc, m):
        z = new()
        bb = RAM + 0x2200
        poke(z, bb, words4(acc, 0, 0, 0))
        prog(z, [epv_c0(EPV_F3_LVB, 0, 9, 0, rs2=1),
                 epv_c0(EPV_F3_CFG, 0, 8, 0),
                 epv_c0(EPV_F3_MVX, 2, 10, 0),
                 epv_c1(EPV_F7_VREQ4, 3, 1, 2)])
        z.regs[8], z.regs[9], z.regs[10] = vcfg_val, bb, m
        must_not_trap(z, 4, "req4")
        return z.vregs[3]


    C.ck("VREQ4 RND=0 truncates: hi=6, S=2 -> 6>>>2 = 1",
         req4_lane0(2, 25, 1 << 29) & 0xFF, 1)
    C.ck("VREQ4 RND=1 rounds: (6+2)>>>2 = 2",
         req4_lane0(2 | (1 << 16), 25, 1 << 29) & 0xFF, 2)
    C.ck("VREQ4 RB=+5 is added after the shift (1 + 5 = 6)",
         req4_lane0(2 | (5 << 8), 25, 1 << 29) & 0xFF, 6)
    C.ck("VREQ4 RB=+127 (int8 max) can push a lane past +127 -> clamps: "
         "acc=25, M=2^29 gives sh=6, 6+127 = 133 -> 127",
         req4_lane0(127 << 8, 25, 1 << 29) & 0xFF, 127,
         "RB is an int8 field: 200 reads as -56 signed, not +200")
    C.ck("VREQ4 RB is SIGN-EXTENDED: RB=0xFF (-1 intended) gives -1 (0xFF); "
         "the zero-extension concat was ledger defect 13 and is fixed",
         req4_lane0((0xFF << 8), 0, 0) & 0xFF, 0xFF,
         "a zero-extended RB would add +255 and saturate the lane to 127")
    C.ck("VREQ4 negative accumulator saturates to -128",
         req4_lane0(0, u32(-2 ** 30), 1 << 30) & 0xFF, 0x80)
    C.ck("VREQ4 S=31 comes from a saturated vcfg.S field (raw 40)",
         req4_lane0(40, 1 << 30, 1 << 30) & 0xFF, 0)


    print("\n=== 15. EPV.VSRA4 arithmetic shift + rounding ===")
    b = RAM + 0x2300
    i = new()
    poke(i, b + 0, 8)
    poke(i, b + 4, 0xFFFF_FFF8)
    poke(i, b + 8, 0x7FFF_FFFF)
    poke(i, b + 12, 1)
    prog(i, [epv_c0(EPV_F3_LVB, 0, 9, 0, rs2=1),
              epv_c0(EPV_F3_CFG, 0, 8, 0),
              epv_c1(EPV_F7_VSRA4, 3, 1, 0)])
    i.regs[8], i.regs[9] = 4 | (1 << 16), b
    must_not_trap(i, 3, "vsra4")
    C.ck("EPV.VSRA4 S=4 RND=1 (bias=8): 8,-8,INT_MAX,1", lanes_w(i.vregs[3]),
         [1, 0, 134217728, 0],
         "lane 2 needs the 33-bit intermediate: (2147483647+8)>>4 = 134217728")
    i = new()
    poke(i, b + 0, 8)
    poke(i, b + 4, 0xFFFF_FFF8)
    poke(i, b + 8, 0x7FFF_FFFF)
    poke(i, b + 12, 1)
    prog(i, [epv_c0(EPV_F3_LVB, 0, 9, 0, rs2=1),
             epv_c0(EPV_F3_CFG, 0, 8, 0),
             epv_c1(EPV_F7_VSRA4, 3, 1, 0)])
    i.regs[8], i.regs[9] = 4, b
    must_not_trap(i, 3, "vsra4-rnd0")
    C.ck("EPV.VSRA4 S=4 RND=0 truncates toward -inf", lanes_w(i.vregs[3]),
         [0, u32(-1), 134217727, 0],
         "-8>>>4 = -1 (floor), which a C-style >> on a positive would not give")
    i = new()
    poke(i, b + 0, 0xFFFF_FFFF)
    poke(i, b + 4, 1 << 30)
    poke(i, b + 8, 0x8000_0000)
    poke(i, b + 12, 0x7FFF_FFFF)
    prog(i, [epv_c0(EPV_F3_LVB, 0, 9, 0, rs2=1),
             epv_c0(EPV_F3_CFG, 0, 8, 0),
             epv_c1(EPV_F7_VSRA4, 3, 1, 0)])
    i.regs[8], i.regs[9] = 40, b
    must_not_trap(i, 3, "vsra4-s31")
    C.ck("EPV.VSRA4 with vcfg.S = 40 uses S=31 (epv32_epv.v:102-103)",
         lanes_w(i.vregs[3]), [u32(-1), 0, u32(-1), 0])
    C.ck("EPV.VSRA4 leaves vcfg untouched", i.vcfg, 40)


    print("\n=== 16. EPV.VADD8 / VSUB8 with SAT on and off ===")
    b = RAM + 0x2400
    i = new()
    poke(i, b + 0x00, words4(bytes16(-128, 100, -5, 0)))
    poke(i, b + 0x04, words4(bytes16(127, -1, 0, 0)))
    poke(i, b + 0x20, words4(bytes16(-1, 50, -5, 0)))
    poke(i, b + 0x24, words4(bytes16(1, -1, 0, 0)))
    prog(i, [epv_c0(EPV_F3_LVB, 0, 9, 0, rs2=1),
              epv_c0(EPV_F3_LVB, 0, 10, 0, rs2=2),
              epv_c0(EPV_F3_CFG, 0, 8, 0),
              epv_c1(EPV_F7_VADD8, 3, 1, 2)])
    i.regs[8], i.regs[9] = 1 << 17, b
    i.regs[10] = b + 0x20
    must_not_trap(i, 4, "vadd8-sat")
    C.ck("VADD8 SAT=1: -128+-1 saturates to -128, 100+50 and 127+1 to +127",
         lanes_b(i.vregs[3])[:6], [0x80, 0x7F, 0xF6, 0x00, 0x7F, 0xFE],
         "word0 = 0x00F67F80, word1 = 0x0000FE7F")
    C.ck("VADD8 SAT=1 full vector", lanes_w(i.vregs[3]), [0x00F6_7F80, 0x0000_FE7F, 0, 0])
    i = new()
    poke(i, b + 0x00, words4(bytes16(-128, 100, -5, 0)))
    poke(i, b + 0x04, words4(bytes16(127, -1, 0, 0)))
    poke(i, b + 0x20, words4(bytes16(-1, 50, -5, 0)))
    poke(i, b + 0x24, words4(bytes16(1, -1, 0, 0)))
    prog(i, [epv_c0(EPV_F3_LVB, 0, 9, 0, rs2=1),
              epv_c0(EPV_F3_LVB, 0, 10, 0, rs2=2),
              epv_c0(EPV_F3_CFG, 0, 8, 0),
              epv_c1(EPV_F7_VADD8, 3, 1, 2)])
    i.regs[8], i.regs[9] = 0, b
    i.regs[10] = b + 0x20
    must_not_trap(i, 4, "vadd8-wrap")
    C.ck("VADD8 SAT=0 wraps mod 256 (-129 -> 0x7F, 150 -> 0x96, 128 -> 0x80)",
         lanes_w(i.vregs[3]), [0x00F6_967F, 0x0000_FE80, 0, 0])
    i = new()
    poke(i, b + 0x00, words4(bytes16(-128, 100, -5, 0)))
    poke(i, b + 0x04, words4(bytes16(127, -1, 0, 0)))
    poke(i, b + 0x20, words4(bytes16(-1, 50, -5, 0)))
    poke(i, b + 0x24, words4(bytes16(1, -1, 0, 0)))
    prog(i, [epv_c0(EPV_F3_LVB, 0, 9, 0, rs2=1),
              epv_c0(EPV_F3_LVB, 0, 10, 0, rs2=2),
              epv_c0(EPV_F3_CFG, 0, 8, 0),
              epv_c1(EPV_F7_VSUB8, 3, 1, 2)])
    i.regs[8], i.regs[9] = 1 << 17, b
    i.regs[10] = b + 0x20
    must_not_trap(i, 4, "vsub8")
    C.ck("VSUB8 SAT=1: -128-(-1), 100-50, -5-(-5), 0-0",
         lanes_b(i.vregs[3])[:4], [0x81, 0x32, 0x00, 0x00],
         "lane0 = -127 = 0x81, lane1 = 50 = 0x32; and lane4 127-1 = 126 = 0x7E")
    C.ck("VSUB8 SAT=1 lane4/5: 127-1 = 126, -1-(-1) = 0",
         lanes_b(i.vregs[3])[4:6], [0x7E, 0x00])
    i = new()
    poke(i, RAM + 0x2400, words4(bytes16(-128, 0, 0, 0)))
    poke(i, RAM + 0x2420, words4(bytes16(-1, 0, 0, 0)))
    prog(i, [epv_c0(EPV_F3_LVB, 0, 9, 0, rs2=1),
             epv_c0(EPV_F3_LVB, 0, 10, 0, rs2=2),
             epv_c0(EPV_F3_CFG, 0, 8, 0),
             epv_c1(EPV_F7_VSUB8, 3, 1, 2)])
    i.regs[8], i.regs[9] = 0, b
    i.regs[10] = b + 0x20
    must_not_trap(i, 4, "vsub8-edge")
    C.ck("VSUB8 SAT=0 edge: -128 - (-1) = -127 -> 0x81", i.vregs[3] & 0xFF, 0x81)

    i = new()
    poke(i, RAM + 0x2400, words4(bytes16(127, -128, 0, 0)))
    poke(i, RAM + 0x2420, words4(bytes16(-1, 127, 0, 0)))
    prog(i, [epv_c0(EPV_F3_LVB, 0, 9, 0, rs2=1),
             epv_c0(EPV_F3_LVB, 0, 10, 0, rs2=2),
             epv_c0(EPV_F3_CFG, 0, 8, 0),
             epv_c1(EPV_F7_VSUB8, 3, 1, 2)])
    i.regs[8], i.regs[9] = 1 << 17, b
    i.regs[10] = b + 0x20
    must_not_trap(i, 4, "vsub8-sat")
    C.ck("VSUB8 SAT=1 rails: 127-(-1) -> 127 and -128-127 -> -128",
         lanes_b(i.vregs[3])[:2], [0x7F, 0x80])
    i = new()
    prog(i, [epv_c0(EPV_F3_CFG, 0, 8, 0),
             epv_c1(EPV_F7_VSUB8, 1, 1, 1)])
    i.regs[8] = 1 << 17
    i.regs[1] = 0
    i.vregs[1] = bytes16(*([0] * 16))
    must_not_trap(i, 1, "cfg-only")
    must_not_trap(i, 1, "vsub8-zero")
    C.ck("VSUB8 of all-zero lanes is all-zero", i.vregs[1], 0)


    print("\n=== 17. EPV.VMAX8 / VMIN8 / VRELU8 ===")
    b = RAM + 0x2500
    i = new()
    poke(i, b + 0x00, words4(bytes16(-5, 5, 127, -128)))
    poke(i, b + 0x04, words4(bytes16(-1, 1, 0, 0)))
    poke(i, b + 0x20, words4(bytes16(3, -3, -128, 127)))
    poke(i, b + 0x24, words4(bytes16(2, -2, 0, 0)))
    prog(i, [epv_c0(EPV_F3_LVB, 0, 9, 0, rs2=1),
              epv_c0(EPV_F3_LVB, 0, 10, 0, rs2=2),
              epv_c1(EPV_F7_VMAX8, 3, 1, 2),
              epv_c1(EPV_F7_VMIN8, 4, 1, 2),
              epv_c1(EPV_F7_VRELU8, 5, 1, 0)])
    i.regs[9] = b
    i.regs[10] = b + 0x20
    must_not_trap(i, 5, "minmax")
    C.ck("EPV.VMAX8 signed per-lane max", lanes_b(i.vregs[3])[:8],
         [3, 5, 127, 127, 2, 1, 0, 0])
    C.ck("EPV.VMIN8 signed per-lane min", lanes_b(i.vregs[4])[:8],
         [u32(-5) & 0xFF, u32(-3) & 0xFF, 0x80, 0x80, u32(-1) & 0xFF,
          u32(-2) & 0xFF, 0, 0])
    C.ck("EPV.VRELU8 clamps negatives to 0, keeps positives",
         lanes_b(i.vregs[5])[:8], [0, 5, 127, 0, 0, 1, 0, 0])


    print("\n=== 18. EPV.VPOOL2 2x1 max-pool ===")
    b = RAM + 0x2600
    i = new()
    poke(i, b + 0x00, words4(bytes16(1, 2, 3, 4)))
    poke(i, b + 0x04, words4(bytes16(5, -5, -7, -7)))
    poke(i, b + 0x08, words4(bytes16(127, -128, 0, 0)))
    poke(i, b + 0x0C, words4(bytes16(0, 0, -1, -2)))
    prog(i, [epv_c0(EPV_F3_LVB, 0, 9, 0, rs2=1),
              epv_c1(EPV_F7_VPOOL2, 3, 1, 0)])
    i.regs[9] = b
    must_not_trap(i, 2, "vpool2")
    C.ck("EPV.VPOOL2 pairwise signed max into the LOW 8 lanes", lanes_b(i.vregs[3]),
         [2, 4, 5, 0xF9, 0x7F, 0, 0, 0xFF, 0, 0, 0, 0, 0, 0, 0, 0],
         "byte g = max(lane 2g, lane 2g+1): (1,2)->2 (3,4)->4 (5,-5)->5 "
         "(-7,-7)->-7 (127,-128)->127 (0,0)->0 (0,0)->0 (-1,-2)->-1; "
         "lanes 8..15 forced to 0 (epv32_epv.v:149)")
    C.ck("EPV.VPOOL2 words: 0xF9050402 / 0xFF00007F / 0 / 0",
         lanes_w(i.vregs[3]), [0xF905_0402, 0xFF00_007F, 0, 0])
    i = new()
    poke(i, b + 0x00, words4(bytes16(-1, -2, 0, 0)))
    prog(i, [epv_c0(EPV_F3_LVB, 0, 9, 0, rs2=1), epv_c1(EPV_F7_VPOOL2, 2, 1, 0)])
    i.regs[9] = b
    must_not_trap(i, 2, "vpool2-neg")
    C.ck("EPV.VPOOL2 of (-1,-2) picks -1 (0xFF), of (0,0) picks 0",
         lanes_b(i.vregs[2])[:3], [0xFF, 0, 0])
    i = new()
    prog(i, [epv_c1(EPV_F7_VZERO, 4, 4, 0), epv_c1(EPV_F7_VPOOL2, 5, 4, 0)])
    must_not_trap(i, 2, "vpool2-zero")
    C.ck("EPV.VZERO then VPOOL2 gives zero", (i.vregs[4], i.vregs[5]), (0, 0))


    print("\n=== 19. commit-trace shape and machine-state accessors ===")
    i = new()
    prog(i, [enc_i(5, 0, 0, 6, OP_OPIMM),
              enc_r(0, 6, 6, 6, 7, OP_OP),
              enc_u(0x80000, 1, OP_LUI),
              enc_s(0x100, 1, 7, 2, OP_STORE),
              enc_i(0x100, 1, 2, 8, OP_LOAD)])
    trace = []
    for _ in range(5):
        sr = i.step()
        if sr.rd is not None:
            trace.append((sr.pc, sr.rd, sr.wdata))
        for a, w, be in sr.stores:
            trace.append((a, w, be))
    C.ck("the trace built from step() has one entry per write, in order", trace,
         [(RAM, 6, 5), (RAM + 4, 7, 5), (RAM + 8, 1, 0x8000_0000),
          (RAM + 0x100, 5, 0xF), (RAM + 0x10, 8, 5)],
         "reg writes are (pc, rd, wdata), stores are (addr, wdata, be)")
    C.ck("machine-state accessors look as documented",
         (len(i.regs), len(i.vregs), len(i.ram)), (32, 20, len(i.ram)))
    C.ck("x0 stays 0 no matter what", (i._set_x(0, 0xFFFF), i.regs[0])[1], 0)
    C.ck("regs are plain 32-bit ints", all(0 <= v <= MASK32 for v in i.regs), True)
    C.ck("vregs are plain 128-bit ints", all(0 <= v < (1 << 128) for v in i.vregs),
         True)
    C.ck("vcfg is exposed on the ISS", i.vcfg, 0)
    C.ck("ram keys are word indices and every value fits 32 bits",
         all(isinstance(k, int) and 0 <= v <= MASK32 for k, v in i.ram.items()),
         True)
    C.ck("ram[] is addressable by word index (addr >> 2 masked to RAM)",
         i.ram[widx(RAM + 0x100)], 5)


    print("\n=== 20. run(): tohost, SYSC commit, max_instr ===")
    HOST = RAM + 0x3000
    i = new()
    prog(i, [enc_u(0x80003, 10, OP_LUI),
              enc_i(1, 0, 0, 11, OP_OPIMM),
              enc_s(0, 10, 11, 2, OP_STORE),
              enc_b(0, 0, 0, 0)])
    r = i.run(1000, HOST)
    C.ck("riscv-tests tohost = 1 -> PASS", (r.passed, r.testnum, r.halt_reason),
         (True, 0, "tohost"))
    C.ck("... three instructions retired before the poll", r.n_instr, 3)
    i = new()
    prog(i, [enc_u(0x80003, 10, OP_LUI),
              enc_i((3 << 1) | 1, 0, 0, 11, OP_OPIMM),
              enc_s(0, 10, 11, 2, OP_STORE),
              enc_b(0, 0, 0, 0)])
    r = i.run(1000, HOST)
    C.ck("tohost = (testnum<<1)|1 -> FAIL with testnum 3",
         (r.passed, r.testnum, r.halt_reason), (False, 3, "tohost"))
    i = new()
    prog(i, [enc_u(0x80003, 10, OP_LUI),
              enc_i(0, 0, 0, 11, OP_OPIMM),
              enc_s(0, 10, 11, 2, OP_STORE),
              enc_b(0, 0, 0, 0)])
    r = i.run(50, HOST)
    C.ck("tohost = 0 keeps running until max_instr",
         (r.passed, r.testnum, r.halt_reason, r.n_instr),
         (False, None, "max_instr", 50))
    i = new()
    prog(i, [enc_u(0x90020, 10, OP_LUI),
              enc_i(1, 0, 0, 11, OP_OPIMM),
              enc_s(0, 10, 11, 2, OP_STORE)])
    r = i.run(100, 0)
    C.ck("a write to SYSC COMMIT ends the run with reason=commit",
         (r.passed, r.commit_value, r.halt_reason), (True, 1, "commit"))
    C.ck("... and the committing store itself retired (lui+addi+sw)",
         r.n_instr, 3)
    i = new()
    prog(i, [enc_u(0x90000, 1, OP_LUI),
              enc_i(ord('H'), 0, 0, 2, OP_OPIMM),
              enc_s(0, 1, 2, 2, OP_STORE),
              enc_u(0x90020, 3, OP_LUI),
              enc_i(1, 0, 0, 4, OP_OPIMM),
              enc_s(0, 3, 4, 2, OP_STORE)], start=RAM)
    r = i.run(20, 0)
    C.ck("run() reports the UART text", (r.uart_text, bytes(i.uart_tx),
                                         r.halt_reason),
         ("H", b"H", "commit"))
    i = new()
    prog(i, [0xFFFF_FFFF])
    i.mtvec = RAM
    r = i.run(64, 0)
    C.ck("an endless trap loop is bounded and reports the trap",
         (r.passed, r.halt_reason, r.n_instr, r.trap.cause),
         (False, "max_steps", 0, EXC_ILLEGAL),
         "nothing retires while every instruction traps, so the step bound "
         "is what stops run()")
    C.ck("... step() was still called (and cycles still charged) 320 times",
         i.steps, 320)
    C.ck("... and mcycle kept advancing", i.cycle > 300, True)


    print("\n=== 21. mixed program: EPV + scalar, and the imm/stride switches ===")
    global EPV_MEM_ADDR_STRIDE_X4, EPV_IMM_ZERO_EXTENDS, EPV_MEM_IMM_UNUSED
    keep_s, keep_i = EPV_MEM_ADDR_STRIDE_X4, EPV_IMM_ZERO_EXTENDS
    keep_u = EPV_MEM_IMM_UNUSED
    b = RAM + 0x2700
    i = new()
    poke(i, b + 0, 0xAAAA_AAAA)
    poke(i, b + 4, 0xBBBB_BBBB)
    poke(i, b + 8, 0xCCCC_CCCC)
    poke(i, b + 12, 0xDDDD_DDDD)
    prog(i, [epv_c0(EPV_F3_LVB, 0, 9, 0x000, rs2=1),
              epv_c1(EPV_F7_VRELU8, 2, 1, 0),
              epv_c1(EPV_F7_VDOT8, 3, 2, 2),
              enc_r(0, 3, 3, 0, 4, OP_OP)])
    i.regs[9] = b
    must_not_trap(i, 4, "mixed")
    C.ck("all bytes of 0xAAAAAAAA.. have bit7 set -> VRELU8 gives all zeros",
         lanes_b(i.vregs[2]), [0] * 16)
    C.ck("EPV.LVB -> VRELU8 -> VDOT8 -> ADD chains vregs and GPRs",
         (i.regs[3], i.regs[4]), (0, 0))
    i = new()
    poke(i, b + 0, 0x41C3_22FF)
    poke(i, b + 4, 0)
    poke(i, b + 8, 0)
    poke(i, b + 12, 0)
    prog(i, [epv_c0(EPV_F3_LVB, 0, 9, 0x000, rs2=1),
              epv_c1(EPV_F7_VRELU8, 2, 1, 0),
              epv_c1(EPV_F7_VDOT8, 3, 2, 2),
              enc_r(0, 3, 3, 0, 4, OP_OP)])
    i.regs[9] = b
    must_not_trap(i, 4, "mixed2")

    C.ck("hand check: VRELU8 of FF 22 C3 41 = 00 22 00 41",
         lanes_w(i.vregs[2])[0], 0x4100_2200)
    C.ck("hand check: VDOT8 = 34*34 + 65*65 = 5381, ADD doubles it",
         (i.regs[3], i.regs[4]), (5381, 10762))
    EPV_MEM_ADDR_STRIDE_X4 = False
    i = new()
    poke(i, b + 0, 0xAAAA_AAAA)
    poke(i, b + 4, 0xBBBB_BBBB)
    poke(i, b + 8, 0xCCCC_CCCC)
    poke(i, b + 12, 0xDDDD_DDDD)
    prog(i, [epv_c0(EPV_F3_LVB, 0, 9, 0x000, rs2=1)])
    i.regs[9] = b
    i.step()
    C.ck("EPV_MEM_ADDR_STRIDE_X4=False reproduces the pre-fix walk (one word 4x)",
         lanes_w(i.vregs[1]), [0xAAAA_AAAA] * 4,
         "this is the ledger-defect-11 era addressing bug (base + wc); the "
         "golden default base+4k is today's hardware")
    EPV_MEM_ADDR_STRIDE_X4 = keep_s


    i = new()
    poke(i, b + 0, 0xAAAA_AAAA)
    poke(i, b + 4, 0xBBBB_BBBB)
    poke(i, b + 8, 0xCCCC_CCCC)
    poke(i, b + 12, 0xDDDD_DDDD)
    prog(i, [epv_c0(EPV_F3_LVB, 0, 9, 0xFE0, rs2=1)])
    i.regs[9] = b
    srz = i.step()
    C.ck("EPV.LVB ignores the imm field: base is exactly rs1 even with imm=0xFE0",
         (srz.trap, lanes_w(i.vregs[1])),
         (None, [0xAAAA_AAAA, 0xBBBB_BBBB, 0xCCCC_CCCC, 0xDDDD_DDDD]),
         "the I-type era would have read b+4064 (or b-32); the R-type reads b "
         "and walks four consecutive words")

    EPV_MEM_IMM_UNUSED = False
    for zext, want_tval, nm in ((True, b + 0xFE1, "zero-extended"),
                                (False, b - 31, "sign-extended")):
        EPV_IMM_ZERO_EXTENDS = zext
        i = new()
        poke(i, b - 32, 1)
        poke(i, b - 28, 2)
        poke(i, b - 24, 3)
        poke(i, b - 20, 4)
        prog(i, [epv_c0(EPV_F3_LVB, 0, 9, 0xFE0, rs2=1)])
        i.regs[9] = b
        srz = i.step()
        C.ck("legacy imm mode, %s offset (unaligned => precise access fault)" % nm,
             (srz.trap.cause if srz.trap else None,
              srz.trap.tval if srz.trap else None, lanes_w(i.vregs[1])),
             (EXC_LAF, u32(want_tval), [0, 0, 0, 0]),
             "the legacy immediate still selects the address (mtval proves "
             "zero vs sign extension), but the current 4B alignment contract "
             "rejects it before any vector write")
    EPV_IMM_ZERO_EXTENDS = keep_i
    EPV_MEM_IMM_UNUSED = keep_u
    i = new()
    poke(i, b, 0x1111_1111)
    prog(i, [epv_c0(EPV_F3_LVB, 0, 9, 0x000, rs2=24)])
    i.regs[9] = b
    C.ck("EPV.LVB with vector number 24 is field_bad (complete 5-bit field >= 20)",
         i.step().trap.cause, EXC_ILLEGAL)
    MIRROR_RTL_DECODE_BUGS = keep

    print("\n" + "=" * 72)
    print("self test: %d assertions passed, %d failed" % (C.passed, C.failed))
    if C.failures:
        print("FAILURES:")
        for f in C.failures:
            print("   - %s" % f)
    print("=" * 72)
    return C.failed == 0, C.passed, C.failed


if __name__ == "__main__":
    ok, npass, nfail = selftest()
    sys.exit(0 if ok else 1)
