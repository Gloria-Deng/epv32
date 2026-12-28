// epv32_csr.v -- 机器模式 CSR、PMP 与周期/退休计数器及中断判定；未定义 CSR 读回 0，MPP 恒为 M 模式。
module epv32_csr #(
  parameter IMPID = 32'h0000_0003,
  parameter PMP_N = 4
)(
  input  wire        clk,
  input  wire        rst_n,

  input  wire        i_csr_en,
  input  wire [1:0]  i_csr_op,
  input  wire        i_csr_imm,
  input  wire [11:0] i_addr,
  input  wire [31:0] i_wdata,
  output wire [31:0] o_rdata,
  output wire        o_wr,
  output wire [31:0] o_mtvec,
  output wire [31:0] o_mtvec_base,
  output wire [31:0] o_mepc,
  output wire        o_mie,

  input  wire        i_trap,
  input  wire [4:0]  i_cause,
  input  wire        i_is_irq,
  input  wire [31:0] i_trap_pc,
  input  wire [31:0] i_tval,
  input  wire        i_mret,

  input  wire        i_irq_timer,
  input  wire        i_irq_soft,
  input  wire        i_irq_ext,
  output wire        o_irq_any,
  output wire [31:0] o_irq_target,
  output wire [31:0] o_mret_target,

  input  wire        i_inst_retired,
  input  wire        i_clk_tick,
  input  wire [31:0] i_vcfg,

  input  wire        i_vrf_wr,
  input  wire        i_vcfg_wr,
  input  wire [31:0] i_epv_prof_mem_words,
  input  wire [31:0] i_epv_prof_dot_ops,
  input  wire [31:0] i_epv_prof_mac_ops,
  input  wire [31:0] i_epv_prof_active_lanes,
  input  wire [31:0] i_epv_prof_total_lanes,
  input  wire [31:0] i_epv_prof_stall_cycles,
  input  wire [31:0] i_epv_prof_traps,
  output wire [31:0] o_mcycle,
  output wire [31:0] o_minstret,
  output wire [31:0] o_dbg_mtval,
  output reg  [31:0] o_dbg_mcause,

  input  wire [31:0] i_pmp_a0,
  input  wire [31:0] i_pmp_a1,
  input  wire [31:0] i_pmp_a2,
  input  wire [31:0] i_pmp_a3,
  input  wire        i_pmp_a1_en,
  input  wire        i_pmp_a2_en,
  input  wire        i_pmp_a3_en,
  input  wire        i_pmp_rd_en,
  input  wire        i_pmp_wr_en,
  output wire        o_pmp_rd_deny,
  output wire        o_pmp_wr_deny
);
  reg [31:0] mstatus, mie, mtvec, mscratch, mepc, mcause, mtval;
  reg [63:0] mcycle;
  reg [63:0] minstret;

  reg [31:0] mcountinhibit;
  localparam [31:0] MCI_WARL = 32'h0000_0005;

  localparam [7:0]  PMPCFG_WARL   = 8'h3F;
  localparam [31:0] PMPADDR_WARL  = 32'h3FFF_FFFF;

  localparam [1:0]  A_OFF = 2'b00, A_TOR = 2'b01, A_NA4 = 2'b10, A_NAP = 2'b11;

  reg [7:0]  pmpcfg  [0:PMP_N-1];
  reg [31:0] pmpaddr [0:PMP_N-1];

  function pmp_match;
    input integer k;
    input [31:0]  a;
    reg   [31:0]  m;
    reg   [29:0]  a2, lo2;
    begin
      a2  = a[31:2];

      lo2 = (k == 0) ? 30'd0 : pmpaddr[(k == 0) ? 0 : (k - 1)][29:0];
      case (pmpcfg[k][5:4])
        A_OFF:   pmp_match = 1'b0;
        A_TOR:   pmp_match = (a2 >= lo2) && (a2 < pmpaddr[k][29:0]);
        A_NA4:   pmp_match = (a2 == pmpaddr[k][29:0]);

        default: begin
          m = pmpaddr[k] ^ (pmpaddr[k] + 32'd1);
          pmp_match = (((a2 ^ pmpaddr[k][29:0]) & ~m[29:0]) == 30'd0);
        end
      endcase
    end
  endfunction

  function pmp_deny;
    input [31:0] a;
    input integer want;
    integer i;
    reg     found, any_lock;
    begin
      found = 1'b0; any_lock = 1'b0; pmp_deny = 1'b0;
      for (i = 0; i < PMP_N; i = i + 1) begin
        if (pmpcfg[i][0]) any_lock = 1'b1;
        if (!found && pmp_match(i, a)) begin
          found = 1'b1;
          if (pmpcfg[i][0]) begin
            if (want == 1)  pmp_deny = ~pmpcfg[i][1];
            else            pmp_deny = ~pmpcfg[i][2];
          end
        end
      end
      if (!found && any_lock) pmp_deny = 1'b1;
    end
  endfunction

  assign o_pmp_rd_deny = i_pmp_rd_en &
                         (pmp_deny(i_pmp_a0, 1) |
                          (i_pmp_a1_en & pmp_deny(i_pmp_a1, 1)) |
                          (i_pmp_a2_en & pmp_deny(i_pmp_a2, 1)) |
                          (i_pmp_a3_en & pmp_deny(i_pmp_a3, 1)));
  assign o_pmp_wr_deny = i_pmp_wr_en &
                         (pmp_deny(i_pmp_a0, 2) |
                          (i_pmp_a1_en & pmp_deny(i_pmp_a1, 2)) |
                          (i_pmp_a2_en & pmp_deny(i_pmp_a2, 2)) |
                          (i_pmp_a3_en & pmp_deny(i_pmp_a3, 2)));

  localparam [1:0] XS_OFF = 2'b00, XS_INITIAL = 2'b01,
                   XS_CLEAN = 2'b10, XS_DIRTY = 2'b11;
  localparam [31:0] MSTATUS_WARL = 32'h0000_F888;

  wire MIE_BIT  = mstatus[3];
  wire MPIE_BIT = mstatus[7];

  wire [31:0] mip = (i_irq_soft  ? 32'h0000_0008 : 32'h0)
                  | (i_irq_timer ? 32'h0000_0080 : 32'h0)
                  | (i_irq_ext   ? 32'h0000_0800 : 32'h0);

  wire [31:0] pending  = mie & mip;
  wire [31:0] en_pend  = MIE_BIT ? pending : 32'h0;
  assign o_irq_any     = (en_pend != 32'h0);

  function [3:0] pick;
    input [31:0] v;
    begin
      if      (v[11]) pick = 4'd11;
      else if (v[7])  pick = 4'd7;
      else if (v[3])  pick = 4'd3;
      else            pick = 4'd0;
    end
  endfunction
  wire [3:0] irq_id = pick(en_pend);

  wire [31:0] mtvec_base = {mtvec[31:2], 2'b00};

  wire        vmode_vec = (mtvec[1:0] == 2'b01);
  assign o_irq_target  = vmode_vec ? (mtvec_base + {25'b0, irq_id, 2'b00})
                                  : mtvec_base;
  assign o_mret_target = {mepc[31:1], 1'b0};
  assign o_mtvec       = mtvec;
  assign o_mtvec_base  = mtvec_base;
  assign o_dbg_mtval   = mtval;
  assign o_mepc        = mepc;
  assign o_mie         = MIE_BIT;
  assign o_mcycle      = mcycle[31:0];
  assign o_minstret    = minstret[31:0];

  reg [31:0] cur;
  always @* begin
    case (i_addr)
      12'h300: cur = mstatus & MSTATUS_WARL;
      12'h301: cur = 32'h4000_1200;
      12'h304: cur = mie;
      12'h305: cur = mtvec;
      12'h340: cur = mscratch;
      12'h341: cur = mepc;
      12'h342: cur = mcause;
      12'h343: cur = mtval;
      12'h344: cur = mip;
      12'h320: cur = mcountinhibit & MCI_WARL;

      12'h3A0: cur = {pmpcfg[3], pmpcfg[2], pmpcfg[1], pmpcfg[0]} & 32'h3F3F_3F3F;
      12'h3B0: cur = pmpaddr[0];
      12'h3B1: cur = pmpaddr[1];
      12'h3B2: cur = pmpaddr[2];
      12'h3B3: cur = pmpaddr[3];
      12'h7C0: cur = i_vcfg;

      12'h7C1: cur = i_epv_prof_mem_words;
      12'h7C2: cur = i_epv_prof_dot_ops;
      12'h7C3: cur = i_epv_prof_mac_ops;
      12'h7C4: cur = i_epv_prof_active_lanes;
      12'h7C5: cur = i_epv_prof_total_lanes;
      12'h7C6: cur = i_epv_prof_stall_cycles;
      12'h7C7: cur = i_epv_prof_traps;
      12'hB00: cur = mcycle[31:0];
      12'hB80: cur = mcycle[63:32];
      12'hB02: cur = minstret[31:0];
      12'hB82: cur = minstret[63:32];
      12'hC00: cur = mcycle[31:0];
      12'hC80: cur = mcycle[63:32];
      12'hC02: cur = minstret[31:0];
      12'hC82: cur = minstret[63:32];
      12'hF11: cur = 32'h0;
      12'hF12: cur = 32'h0;
      12'hF13: cur = IMPID;
      12'hF14: cur = 32'h0;
      default: cur = 32'h0;
    endcase
  end
  assign o_rdata = cur;

  wire rw = (i_csr_op == 2'b01);
  wire rs = (i_csr_op == 2'b10);
  wire rc = (i_csr_op == 2'b11);

  assign o_wr = i_csr_en && (rw | ((rs | rc) && !(i_wdata == 32'h0 && !i_csr_imm)));

  wire [31:0] nxt = rc ? (cur & ~i_wdata)
                : rs ? (cur |  i_wdata)
                :        i_wdata;

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      mstatus <= 32'h0; mie <= 32'h0; mtvec <= 32'h0; mscratch <= 32'h0;
      mepc    <= 32'h0; mcause <= 32'h0; mtval <= 32'h0;
      mcycle  <= 64'h0; minstret <= 64'h0;
      mcountinhibit <= 32'h0;
      pmpcfg[0] <= 8'h0; pmpcfg[1] <= 8'h0;
      pmpcfg[2] <= 8'h0; pmpcfg[3] <= 8'h0;
      pmpaddr[0] <= 32'h0; pmpaddr[1] <= 32'h0;
      pmpaddr[2] <= 32'h0; pmpaddr[3] <= 32'h0;
    end else begin

      if (i_clk_tick     && !mcountinhibit[0]) mcycle   <= mcycle   + 64'd1;
      if (i_inst_retired && !mcountinhibit[2]) minstret <= minstret + 64'd1;

      if (i_trap) begin
        o_dbg_mcause <= {i_is_irq, 26'b0, i_cause};
        mstatus[3]     <= 1'b0;
        mstatus[7]     <= MIE_BIT;
        mstatus[12:11] <= 2'b11;
        mepc   <= i_trap_pc & 32'hFFFF_FFFE;
        mcause <= {i_is_irq, 26'b0, i_cause};
        mtval  <= i_tval;
      end else if (i_mret) begin
        mstatus[3]     <= MPIE_BIT;
        mstatus[7]     <= 1'b1;
        mstatus[12:11] <= 2'b11;
      end else if (o_wr) begin
        case (i_addr)
          12'h300: begin

            mstatus <= ((mstatus & ~MSTATUS_WARL) |
                        (nxt & MSTATUS_WARL) | 32'h0000_1800) |
                       ((i_vrf_wr || i_vcfg_wr) ? 32'h0000_2000 : 32'h0);
          end
          12'h304: mie      <= nxt;
          12'h305: mtvec    <= {nxt[31:2], nxt[1:0]};
          12'h320: mcountinhibit <= nxt & MCI_WARL;
          12'h340: mscratch <= nxt;
          12'h341: mepc     <= {nxt[31:1], 1'b0};
          12'h342: mcause   <= nxt;
          12'h343: mtval    <= nxt;

          12'hB00: mcycle[31:0]   <= nxt;
          12'hB80: mcycle[63:32]  <= nxt;
          12'hB02: minstret[31:0] <= nxt;
          12'hB82: minstret[63:32] <= nxt;

          12'h3A0: begin
            if (!pmpcfg[0][0]) pmpcfg[0] <= nxt[7:0]   & PMPCFG_WARL;
            if (!pmpcfg[1][0]) pmpcfg[1] <= nxt[15:8]  & PMPCFG_WARL;
            if (!pmpcfg[2][0]) pmpcfg[2] <= nxt[23:16] & PMPCFG_WARL;
            if (!pmpcfg[3][0]) pmpcfg[3] <= nxt[31:24] & PMPCFG_WARL;
          end
          12'h3B0: if (!pmpcfg[0][0]) pmpaddr[0] <= nxt & PMPADDR_WARL;
          12'h3B1: if (!pmpcfg[1][0]) pmpaddr[1] <= nxt & PMPADDR_WARL;
          12'h3B2: if (!pmpcfg[2][0]) pmpaddr[2] <= nxt & PMPADDR_WARL;
          12'h3B3: if (!pmpcfg[3][0]) pmpaddr[3] <= nxt & PMPADDR_WARL;
          default: ;
        endcase
      end

      if (i_vrf_wr || i_vcfg_wr) mstatus[15:13] <= XS_DIRTY;
    end
  end

  wire _unused = &{1'b0, rw, 1'b0};

endmodule
