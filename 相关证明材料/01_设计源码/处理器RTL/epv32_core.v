// epv32_core.v -- EPV32-C5: 5 级流水 RV32IM + Zicsr + EPV 自定义扩展核。
// M1 精确陷入全在 EX 判定；M2 乘除与 EPV 多周期共用 ex_stall；M3 分支在 EX 裁决、误判冲刷两级；
// M4 重定向排除在 ex_stall 期外；M5 FENCE/FENCE.I/WFI 按 NOP；M6 非对齐访存拆成两次对齐访问。
`include "epv32_defs.vh"

module epv32_core #(
  parameter EPV_ENABLE = 1,
`ifdef EPV_TMAC_FORCE_DISABLE
  parameter EPV_TMAC_ENABLE = 0,
`else
  parameter EPV_TMAC_ENABLE = 1,
`endif
  parameter SUPPORT_UNALIGNED = 1,
  parameter IMPID      = 32'h0000_0003,
  parameter RAM_WORDS  = 65536,

  parameter MEM_SYNC   = 0,

  parameter DOT_LANES  = 16,
  parameter REQ_LANES  = 4,
  parameter MUL_IMPL   = "dsp",
  parameter [31:0] WBUF0_BASE = 32'd0,
  parameter [31:0] WBUF0_END = 32'd0,
  parameter [31:0] WBUF1_BASE = 32'd0,
  parameter [31:0] WBUF1_END = 32'd0,
  parameter [31:0] WBUF2_BASE = 32'd0,
  parameter [31:0] WBUF2_END = 32'd0,
  parameter [31:0] WBUF3_BASE = 32'd0,
  parameter [31:0] WBUF3_END = 32'd0
)(
  input  wire        clk,
  input  wire        rst_n,
  output wire [31:0] o_imem_addr,
  input  wire [31:0] i_imem_rdata,
  output wire [31:0] o_dmem_addr,
  output wire [31:0] o_dmem_wdata,
  output wire [3:0]  o_dmem_be,
  output wire        o_dmem_we,
  output wire        o_dmem_en,
  input  wire [31:0] i_dmem_rdata,
  input  wire        i_irq_timer,
  input  wire        i_irq_soft,
  input  wire        i_irq_ext,
  output wire        o_tr_valid,
  output wire [31:0] o_tr_pc,
  output wire [4:0]  o_tr_rd,
  output wire [31:0] o_tr_wdata,
  output wire        o_tr_regwr,
  output wire        o_tr_memwr,
  output wire [31:0] o_tr_addr,
  output wire [31:0] o_tr_mdata,
  output wire [3:0]  o_tr_mbe,
  output wire [31:0] o_mcycle,
  output wire [31:0] o_minstret,
  output wire        o_mie,

  output reg  [31:0] o_dbg_mepc,
  output reg  [31:0] o_dbg_mtval,
  output reg  [31:0] o_dbg_mcause,
  output reg  [31:0] o_dbg_last_inst,
  output reg  [31:0] o_dbg_trap_cnt,

  output wire [4:0]   o_epv_vd,
  output wire [127:0] o_epv_vres,
  output wire [31:0]  o_epv_vcfg,
  output wire         o_epv_vcfg_wr,
  output wire [31:0]  o_epv_baddr,
  output wire [31:0]  o_epv_bwdata,
  output wire         o_epv_bwe,
  output wire         o_epv_vwr,
  output wire         o_epv_done,
  output wire [31:0]  o_epv_pc,
  output wire [31:0]  o_trap_target
);

  function addr_ok;
    input [31:0] a;
    reg [31:0] ram_bytes;
    begin

      ram_bytes = RAM_WORDS * 4;
      if (RAM_WORDS <= 16384)
        addr_ok = (((a & 32'hFFFF_0000) == `ADDR_RAM_BASE) &&
                   ({16'b0, a[15:0]} < ram_bytes)) ||
                  ((a & 32'hFFFF_FFC0) == `ADDR_UART_BASE)  ||
                  ((a & 32'hFFFF_FFC0) == `ADDR_TIMER_BASE) ||
                  ((a & 32'hFFFF_FFC0) == `ADDR_SYSC_BASE);
      else
        addr_ok = ( (a >= `ADDR_RAM_BASE   && a < (`ADDR_RAM_BASE + ram_bytes)) ||
            (a >= `ADDR_UART_BASE  && a <= `ADDR_UART_LAST)  ||
            (a >= `ADDR_TIMER_BASE && a <= `ADDR_TIMER_LAST) ||
            (a >= `ADDR_SYSC_BASE  && a <= `ADDR_SYSC_LAST) );
    end
  endfunction

  function [31:0] ld_ext;
    input [2:0]  f3;
    input [1:0]  off;
    input [31:0] d;
    reg  [7:0]   b;
    reg  [15:0]  h;
    begin
      b = d[8*off +: 8];
      h = off[1] ? d[31:16] : d[15:0];
      case (f3)
        3'd0:    ld_ext = {{24{b[7]}},  b};
        3'd1:    ld_ext = {{16{h[15]}}, h};
        3'd4:    ld_ext = {24'b0, b};
        3'd5:    ld_ext = {16'b0, h};
        default: ld_ext = d;
      endcase
    end
  endfunction

  reg  [31:0] pc_q;
  wire [31:0] pc    = pc_q;
  wire [31:0] inst  = i_imem_rdata;

  reg         ifid_valid;
  reg  [31:0] ifid_pc, ifid_pc4, ifid_inst;

  wire [6:0]  opcode = ifid_inst[6:0];
  wire [2:0]  f3     = ifid_inst[14:12];
  wire [6:0]  f7     = ifid_inst[31:25];
  wire [4:0]  rd_f   = ifid_inst[11:7];
  wire [4:0]  rs1_f  = ifid_inst[19:15];
  wire [4:0]  rs2_f  = ifid_inst[24:20];
  wire [31:0] imm_i   = {{20{ifid_inst[31]}}, ifid_inst[31:20]};
  wire [31:0] imm_s   = {{20{ifid_inst[31]}}, ifid_inst[31:25], ifid_inst[11:7]};
  wire [31:0] imm_b   = {{19{ifid_inst[31]}}, ifid_inst[31], ifid_inst[7],
                         ifid_inst[30:25], ifid_inst[11:8], 1'b0};
  wire [31:0] imm_u   = {ifid_inst[31:12], 12'b0};
  wire [31:0] imm_j   = {{11{ifid_inst[31]}}, ifid_inst[31], ifid_inst[19:12],
                         ifid_inst[20], ifid_inst[30:21], 1'b0};
  wire [31:0] imm_csr = {27'b0, ifid_inst[19:15]};
  wire [11:0] sys_code  = ifid_inst[31:20];

  wire [31:0] id_br_target = ifid_pc + imm_b;
  wire [31:0] id_jal_target = ifid_pc + imm_j;
  wire [31:0] id_fixed_target = (opcode == `OP_JAL) ? id_jal_target : id_br_target;
  wire        id_fixed_target_bad =
      ((opcode == `OP_BRANCH) || (opcode == `OP_JAL)) &&
      (!addr_ok(id_fixed_target) || id_fixed_target[1]);

  wire        uses_rs1, uses_rs2, illegal_id, op_custom;
  wire        rf_we;
  wire [4:0]  rf_waddr;
  wire [31:0] rf_wdata, rf_r1, rf_r2;

  reg        d_reg_write, d_mem_read, d_mem_write, d_is_ldst, d_is_md, d_is_epv;
  reg        d_is_csr, d_is_jmp, d_is_br, d_wr_pc4, d_illegal, d_jal_is;
  reg        d_do_ebreak, d_do_ecall, d_do_mret, d_do_wfi;
  reg [3:0]  d_alu_op;
  reg        d_a_pc, d_a_immu, d_b_imm;
  reg [2:0]  d_md_op;
  reg [31:0] d_imm;

  reg        idex_valid, idex_reg_write, idex_mem_read, idex_mem_write;
  reg        idex_is_ldst, idex_is_md, idex_is_epv, idex_is_csr, idex_is_jmp;
  reg        idex_is_br, idex_wr_pc4, idex_illegal, idex_do_ebreak;
  reg        idex_do_ecall, idex_do_mret, idex_jal_is;
  reg [3:0]  idex_alu_op;
  reg        idex_a_pc, idex_a_immu, idex_b_imm;
  reg [2:0]  idex_md_op, idex_f3;
  reg [6:0]  idex_f7, idex_opcode;
  reg [4:0]  idex_rd, idex_rs1, idex_rs2;
  reg [31:0] idex_pc, idex_pc4, idex_imm, idex_inst, idex_r1d, idex_r2d;
  reg        idex_fixed_target_bad;
  reg [31:0] idex_fixed_target;

  reg        exmem_valid, exmem_reg_write, exmem_mem_read, exmem_mem_write;
  reg [4:0]  exmem_rd;
  reg [2:0]  exmem_f3;
  reg [31:0] exmem_result, exmem_rs2, exmem_addr, exmem_pc;

  reg        memwb_valid, memwb_reg_write, memwb_mem_write;
  reg [4:0]  memwb_rd;
  reg [3:0]  memwb_be;
  reg [31:0] memwb_wdata, memwb_addr, memwb_raw, memwb_pc;

  wire [31:0] fwd1, fwd2, alu_a, alu_b, alu_y, mem_addr, br_target, jr_target;
  wire [31:0] md_result, ex_result;
  wire        md_done, md_busy;
  wire [31:0] epv_xres, epv_maddr, epv_mwdata, epv_vcfg, csr_rdata, csr_mcycle;
  wire [31:0] csr_minstret, csr_irq_target, csr_mret_target, csr_mtvec_base;
  wire [127:0] epv_vres;
  wire [31:0] epv_vcfg_nxt;
  wire [4:0]  epv_vd;
  wire        epv_xwr, epv_done, epv_busy, epv_illegal, epv_vrf_wr, epv_vcfg_wr;
  wire        epv_mreq, epv_mwe, epv_grant, csr_wr_now, csr_irq_any, csr_mie;
  wire        epv_mem_start, epv_mem_fault, epv_mem_allow, epv_pre_hold;
  reg         epv_pre_valid_q, epv_pre_ma_q, epv_pre_bus_q;
  wire [127:0] epv_v0;
  wire [31:0] epv_prof_mem_words, epv_prof_dot_ops, epv_prof_mac_ops;
  wire [31:0] epv_prof_active_lanes, epv_prof_total_lanes;
  wire [31:0] epv_prof_stall_cycles, epv_prof_traps;
  wire        epv_prof_reset;

  wire        ex_stall;
  (* keep = "true" *) wire ex_stall_front;
  (* keep = "true" *) wire ex_stall_pipe;
  (* keep = "true" *) wire ex_stall_commit;
  wire        hazard, pc_stall, hold_ifid, flush_ifid, flush_idex;

  reg         mem_x_phase;
  reg  [31:0] mem_x_lo;
  wire        mem_hold, m_cross;
  wire        ex_exc, irq_now, trap_fire, mret_go, branch_take, jump_take;
  wire        redirect, ex_commit, memop_in_mem;
  wire [4:0]  exc_cause;
  wire [31:0] exc_tval;
  wire [31:0] trap_target;

  assign o_mcycle    = csr_mcycle;
  assign o_minstret  = csr_minstret;
  assign o_mie       = csr_mie;
  wire [31:0] csr_dbg_mtval;
  wire [31:0] csr_dbg_mcause;
  wire [31:0] csr_mepc_w;
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      o_dbg_mepc <= 32'h0; o_dbg_mtval <= 32'h0; o_dbg_mcause <= 32'h0;
      o_dbg_last_inst <= 32'h0; o_dbg_trap_cnt <= 32'h0;
    end else if (trap_fire) begin
      o_dbg_mepc    <= idex_pc;
      o_dbg_mtval   <= exc_tval;
      o_dbg_mcause  <= csr_dbg_mcause;
      o_dbg_last_inst <= idex_inst;
      o_dbg_trap_cnt  <= o_dbg_trap_cnt + 32'd1;
    end
  end

  assign pc_stall   = hazard || ex_stall_front;
  assign hold_ifid  = ex_stall_front || hazard;
  assign flush_ifid = redirect;
  assign flush_idex = redirect || hazard;

  wire        fetch_hold;
  reg         f1_valid_q;
  reg  [31:0] pc_d;

  generate if (MEM_SYNC != 0) begin : G_IF_SYNC

    always @(posedge clk or negedge rst_n) begin
      if (!rst_n) begin
        f1_valid_q <= 1'b0; pc_d <= `ADDR_RAM_BASE;
      end else begin
        f1_valid_q <= hold_ifid ? f1_valid_q : !redirect;
        pc_d       <= hold_ifid ? pc_d       : pc_q;
      end
    end
    always @(posedge clk or negedge rst_n) begin
      if (!rst_n) begin
        ifid_valid <= 1'b0; ifid_pc <= `ADDR_RAM_BASE;
        ifid_pc4   <= `ADDR_RAM_BASE + 32'd4; ifid_inst <= 32'h00000013;
      end else if (flush_ifid) begin
        ifid_valid <= 1'b0; ifid_inst <= 32'h00000013;
        ifid_pc <= pc_q; ifid_pc4 <= pc_q + 32'd4;
      end else if (!hold_ifid) begin
        ifid_valid <= f1_valid_q;
        ifid_pc    <= pc_d;  ifid_pc4 <= pc_d + 32'd4;
        ifid_inst  <= inst;
      end
    end
    assign fetch_hold = pc_stall;
    assign o_imem_addr = hold_ifid ? pc_d : pc;
  end else begin : G_IF_ASYNC
    assign o_imem_addr = pc;
    always @(posedge clk or negedge rst_n) begin
      if (!rst_n) begin
        ifid_valid <= 1'b0; ifid_pc <= `ADDR_RAM_BASE;
        ifid_pc4   <= `ADDR_RAM_BASE + 32'd4; ifid_inst <= 32'h00000013;
      end else if (flush_ifid) begin
        ifid_valid <= 1'b0; ifid_inst <= 32'h00000013;
        ifid_pc <= pc_q; ifid_pc4 <= pc_q + 32'd4;
      end else if (!hold_ifid) begin
        ifid_valid <= 1'b1;
        ifid_pc    <= pc;  ifid_pc4 <= pc + 32'd4;
        ifid_inst  <= inst;
      end
    end
    assign fetch_hold = pc_stall;
  end endgenerate

  assign op_custom = (opcode == `OP_CUSTOM0) || (opcode == `OP_CUSTOM1);
  wire op_known = (opcode==`OP_LUI)|(opcode==`OP_AUIPC)|(opcode==`OP_JAL)
                |(opcode==`OP_JALR)|(opcode==`OP_BRANCH)|(opcode==`OP_LOAD)
                |(opcode==`OP_STORE)|(opcode==`OP_OPIMM)|(opcode==`OP_OP)
                |(opcode==`OP_FENCE)|(opcode==`OP_SYSTEM);

  wire imm_op_bad = (opcode==`OP_OPIMM) &&
                    ((f3==3'd1 && f7 != 7'h00) ||
                     (f3==3'd5 && f7 != 7'h00 && f7 != 7'h20));
  wire reg_op_bad = (opcode==`OP_OP) && (f7!=7'h00) && (f7!=7'h20) && (f7!=7'h01);

  wire m_f3_ok    = 1'b1;
  wire muldiv_bad = (opcode==`OP_OP) && (f7==7'h01) && !m_f3_ok;
  wire sys_bad    = (opcode==`OP_SYSTEM) && (f3==3'd0) &&
                    (sys_code!=12'h000) && (sys_code!=12'h001) &&
                    (sys_code!=12'h302) && (sys_code!=12'h105);
  wire csr_f3_bad = (opcode==`OP_SYSTEM) && (f3!=3'd0) &&
                    (f3!=3'd1) && (f3!=3'd2) && (f3!=3'd3) &&
                    (f3!=3'd5) && (f3!=3'd6) && (f3!=3'd7);
  wire br_f3_bad  = (opcode==`OP_BRANCH) && (f3==3'd2 || f3==3'd3);
  wire ld_f3_bad  = (opcode==`OP_LOAD) && (f3==3'd3 || f3==3'd6);
  wire st_f3_bad  = (opcode==`OP_STORE) && (f3>3'd2);

  wire other_f3_bad = (opcode==`OP_JALR) && (f3 != 3'd0);
  assign illegal_id = (!op_known && !op_custom) || imm_op_bad || reg_op_bad ||
                      muldiv_bad || sys_bad || csr_f3_bad || br_f3_bad ||
                      ld_f3_bad || st_f3_bad || other_f3_bad;

  assign uses_rs1 = (opcode==`OP_OP)|(opcode==`OP_OPIMM)|(opcode==`OP_BRANCH)
                  |(opcode==`OP_LOAD)|(opcode==`OP_STORE)|(opcode==`OP_JALR)
                  |((opcode==`OP_SYSTEM) && f3!=3'd0 && !f3[2])
                  |op_custom;
  assign uses_rs2 = (opcode==`OP_OP)|(opcode==`OP_BRANCH)|(opcode==`OP_STORE)
                  |((opcode==`OP_SYSTEM) && f3!=3'd0 && !f3[2])
                  |op_custom;

  epv32_rf u_rf (.clk(clk), .we(rf_we), .waddr(rf_waddr),
    .wdata(rf_wdata), .raddr1(rs1_f), .rdata1(rf_r1),
    .raddr2(rs2_f), .rdata2(rf_r2));

  always @* begin
    d_reg_write=0; d_mem_read=0; d_mem_write=0; d_is_ldst=0; d_is_md=0; d_is_epv=0;
    d_is_csr=0; d_is_jmp=0; d_is_br=0; d_wr_pc4=0; d_illegal=0; d_jal_is=0;
    d_do_ebreak=0; d_do_ecall=0; d_do_mret=0; d_do_wfi=0;
    d_alu_op=`ALU_ADD; d_a_pc=0; d_a_immu=0; d_b_imm=0; d_md_op=3'd0; d_imm=imm_i;

    if (illegal_id || (!EPV_ENABLE && op_custom)) begin
      d_illegal = 1'b1; d_alu_op = `ALU_PASS;
    end else begin
      case (opcode)
        `OP_LUI:    begin d_reg_write=1; d_a_immu=1; d_imm=imm_u; d_alu_op=`ALU_PASS; end
        `OP_AUIPC:  begin d_reg_write=1; d_a_pc=1; d_b_imm=1; d_imm=imm_u; end
        `OP_JAL:    begin d_reg_write=1; d_is_jmp=1; d_jal_is=1; d_wr_pc4=1;
                            d_a_pc=1; d_b_imm=1; d_imm=imm_j; end
        `OP_JALR:   begin d_reg_write=1; d_is_jmp=1; d_wr_pc4=1; d_b_imm=1; d_imm=imm_i; end
        `OP_BRANCH: begin

          d_is_br=1; d_b_imm=0; d_imm=imm_b;
          d_alu_op = f3[2] ? (f3[1] ? `ALU_SLTU : `ALU_SLT) : `ALU_SUB;
        end
        `OP_LOAD:   begin d_reg_write=1; d_mem_read=1; d_is_ldst=1; d_b_imm=1; d_imm=imm_i; end
        `OP_STORE:  begin d_mem_write=1; d_is_ldst=1; d_b_imm=1; d_imm=imm_s; end
        `OP_OPIMM:  begin
          d_reg_write=1; d_b_imm=1; d_imm=imm_i;
          case (f3)
            3'd0: d_alu_op=`ALU_ADD;  3'd1: d_alu_op=`ALU_SLL;
            3'd2: d_alu_op=`ALU_SLT;  3'd3: d_alu_op=`ALU_SLTU;
            3'd4: d_alu_op=`ALU_XOR;  3'd5: d_alu_op=f7[5]?`ALU_SRA:`ALU_SRL;
            3'd6: d_alu_op=`ALU_OR;   3'd7: d_alu_op=`ALU_AND;
            default: d_alu_op=`ALU_ADD;
          endcase
        end
        `OP_OP:     begin
          d_reg_write=1;
          if (f7 == 7'h01) begin d_is_md=1; d_md_op={f3[2],f3[1:0]}; end
          else case (f3)
            3'd0: d_alu_op=f7[5]?`ALU_SUB:`ALU_ADD;
            3'd1: d_alu_op=`ALU_SLL;   3'd2: d_alu_op=`ALU_SLT;
            3'd3: d_alu_op=`ALU_SLTU;  3'd4: d_alu_op=`ALU_XOR;
            3'd5: d_alu_op=f7[5]?`ALU_SRA:`ALU_SRL;
            3'd6: d_alu_op=`ALU_OR;    3'd7: d_alu_op=`ALU_AND;
            default: d_alu_op=`ALU_ADD;
          endcase
        end
        `OP_FENCE:  d_alu_op = `ALU_PASS;
        `OP_SYSTEM: begin
          if (f3 == 3'd0) begin
            d_imm = imm_i;
            if      (sys_code == 12'h000) d_do_ecall  = 1'b1;
            else if (sys_code == 12'h001) d_do_ebreak = 1'b1;
            else if (sys_code == 12'h302) d_do_mret   = 1'b1;
            else                                  d_do_wfi    = 1'b1;
          end else begin
            d_is_csr=1; d_reg_write=1; d_alu_op=`ALU_PASS;
            d_imm = f3[2] ? imm_csr : imm_i;
          end
        end
        `OP_CUSTOM0, `OP_CUSTOM1: begin
          d_is_epv=1; d_b_imm=1; d_imm=imm_i;
          if (opcode == `OP_CUSTOM1)
          d_reg_write = (f7 == `EPV_F7_VDOT8);
          else
            d_reg_write = (f3 == `EPV_F3_XMV) || (f3 == `EPV_F3_CFGR);
        end
        default: d_alu_op = `ALU_PASS;
      endcase
    end
  end

  assign hazard = idex_valid && idex_mem_read && (idex_rd != 5'd0) &&
                  ((idex_rd == rs1_f && uses_rs1) || (idex_rd == rs2_f && uses_rs2));

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      idex_valid<=0; idex_reg_write<=0; idex_mem_read<=0; idex_mem_write<=0;
      idex_is_ldst<=0; idex_is_md<=0; idex_is_epv<=0; idex_is_csr<=0;
      idex_is_jmp<=0; idex_is_br<=0; idex_wr_pc4<=0; idex_illegal<=0;
      idex_do_ebreak<=0; idex_do_ecall<=0; idex_do_mret<=0; idex_jal_is<=0;
      idex_alu_op<=`ALU_ADD; idex_a_pc<=0; idex_a_immu<=0; idex_b_imm<=0;
      idex_md_op<=0; idex_f3<=0; idex_f7<=0; idex_opcode<=0;
      idex_rd<=0; idex_rs1<=0; idex_rs2<=0;
      idex_pc<=0; idex_pc4<=0; idex_imm<=0; idex_inst<=0;
      idex_r1d<=0; idex_r2d<=0;
      idex_fixed_target_bad<=0; idex_fixed_target<=0;
    end else if (ex_stall_pipe) begin
      idex_valid   <= idex_valid;
    end else if (flush_idex) begin
      idex_valid    <= 1'b0;
      idex_reg_write<= 1'b0; idex_mem_read <= 1'b0; idex_mem_write<= 1'b0;
      idex_is_ldst  <= 1'b0; idex_is_md    <= 1'b0; idex_is_epv   <= 1'b0;
      idex_is_csr   <= 1'b0; idex_is_jmp   <= 1'b0; idex_is_br    <= 1'b0;
      idex_wr_pc4   <= 1'b0; idex_illegal  <= 1'b0;
      idex_do_ebreak<= 1'b0; idex_do_ecall <= 1'b0; idex_do_mret  <= 1'b0;
      idex_jal_is   <= 1'b0;
      idex_pc <= ifid_pc; idex_pc4 <= ifid_pc4; idex_inst <= 32'h00000013;
      idex_fixed_target_bad <= 1'b0; idex_fixed_target <= 32'h0;
    end else begin
      idex_valid    <= ifid_valid;
      idex_reg_write<= d_reg_write; idex_mem_read <= d_mem_read;
      idex_mem_write<= d_mem_write; idex_is_ldst  <= d_is_ldst;
      idex_is_md    <= d_is_md;     idex_is_epv   <= d_is_epv;
      idex_is_csr   <= d_is_csr;    idex_is_jmp   <= d_is_jmp;
      idex_is_br    <= d_is_br;     idex_wr_pc4   <= d_wr_pc4;
      idex_illegal  <= d_illegal;   idex_do_ebreak<= d_do_ebreak;
      idex_do_ecall <= d_do_ecall;  idex_do_mret  <= d_do_mret;
      idex_jal_is   <= d_jal_is;
      idex_alu_op   <= d_alu_op;    idex_a_pc     <= d_a_pc;
      idex_a_immu   <= d_a_immu;    idex_b_imm    <= d_b_imm;
      idex_md_op    <= d_md_op;     idex_f3       <= f3;
      idex_f7       <= f7;          idex_opcode   <= opcode;
      idex_rd       <= rd_f;        idex_rs1      <= rs1_f;
      idex_rs2      <= rs2_f;
      idex_pc       <= ifid_pc;     idex_pc4      <= ifid_pc4;
      idex_imm      <= d_imm;       idex_inst     <= ifid_inst;
      idex_r1d      <= rf_r1;       idex_r2d      <= rf_r2;
      idex_fixed_target_bad <= id_fixed_target_bad;
      idex_fixed_target     <= id_fixed_target;
    end
  end

  assign fwd1 = (exmem_valid && exmem_reg_write && exmem_rd != 5'd0 &&
                 exmem_rd == idex_rs1) ? exmem_result
            : (memwb_valid && memwb_reg_write && memwb_rd != 5'd0 &&
                 memwb_rd == idex_rs1) ? memwb_wdata
            : idex_r1d;
  assign fwd2 = (exmem_valid && exmem_reg_write && exmem_rd != 5'd0 &&
                 exmem_rd == idex_rs2) ? exmem_result
            : (memwb_valid && memwb_reg_write && memwb_rd != 5'd0 &&
                 memwb_rd == idex_rs2) ? memwb_wdata
            : idex_r2d;

  assign alu_a = idex_a_pc ? idex_pc : (idex_a_immu ? idex_imm : fwd1);
  assign alu_b = idex_b_imm ? idex_imm : fwd2;

  epv32_alu u_alu (.op(idex_alu_op), .a(alu_a), .b(alu_b), .y(alu_y));

  epv32_muldiv #(.MUL_IMPL(MUL_IMPL)) u_md (.clk(clk), .rst_n(rst_n),
    .i_valid(idex_valid && idex_is_md), .i_op(idex_md_op),
    .i_a(fwd1), .i_b(fwd2), .o_result(md_result), .o_done(md_done),
    .o_busy(md_busy));

  generate if (EPV_ENABLE != 0) begin : G_EPV
  epv32_epv #(.MEM_SYNC(MEM_SYNC), .DOT_LANES(DOT_LANES),
             .REQ_LANES(REQ_LANES), .MUL_IMPL(MUL_IMPL),
             .EPV_TMAC_ENABLE(EPV_TMAC_ENABLE),
             .WBUF0_BASE(WBUF0_BASE), .WBUF0_END(WBUF0_END),
             .WBUF1_BASE(WBUF1_BASE), .WBUF1_END(WBUF1_END),
             .WBUF2_BASE(WBUF2_BASE), .WBUF2_END(WBUF2_END),
              .WBUF3_BASE(WBUF3_BASE), .WBUF3_END(WBUF3_END)) u_epv (.clk(clk), .rst_n(rst_n),
    .i_valid(idex_valid && idex_is_epv),
    .i_is_c0(idex_opcode == `OP_CUSTOM0),
    .i_f3(idex_f3), .i_f7(idex_f7), .i_rd(idex_rd), .i_rs1f(idex_rs1),
    .i_rs2f(idex_rs2), .i_gpr1(fwd1), .i_gpr2(fwd2), .i_imm(idex_imm[11:0]),
      .i_trap_block(epv_mem_fault), .i_mem_allow(epv_mem_allow),
      .i_prof_reset(epv_prof_reset),
      .o_mem_req(epv_mreq), .o_mem_start(epv_mem_start),
      .o_mem_addr(epv_maddr), .o_mem_we(epv_mwe),
      .o_mem_wdata(epv_mwdata), .i_mem_rdata(i_dmem_rdata),
      .i_mem_grant(epv_grant), .o_xres(epv_xres), .o_xwr(epv_xwr),
      .o_done(epv_done), .o_busy(epv_busy), .o_illegal(epv_illegal),
      .o_vcfg(epv_vcfg), .o_v0(epv_v0), .o_vrf_wr(epv_vrf_wr),
      .o_vcfg_wr(epv_vcfg_wr),
      .o_vd(epv_vd), .o_vres(epv_vres), .o_vcfg_nxt(epv_vcfg_nxt),
      .o_prof_mem_words(epv_prof_mem_words), .o_prof_dot_ops(epv_prof_dot_ops),
      .o_prof_mac_ops(epv_prof_mac_ops),
      .o_prof_active_lanes(epv_prof_active_lanes),
      .o_prof_total_lanes(epv_prof_total_lanes),
      .o_prof_stall_cycles(epv_prof_stall_cycles), .o_prof_traps(epv_prof_traps));
  end else begin : G_NOEPV
    assign epv_xres = 32'h0;   assign epv_xwr = 1'b0;   assign epv_done = 1'b0;
    assign epv_busy = 1'b0;    assign epv_illegal = 1'b0;
    assign epv_mreq = 1'b0;    assign epv_mem_start = 1'b0;
    assign epv_maddr = 32'h0;  assign epv_mwe = 1'b0;   assign epv_mwdata = 32'h0;
    assign epv_vcfg = 32'h0;   assign epv_v0 = 128'h0;  assign epv_vrf_wr = 1'b0;
    assign epv_vcfg_wr = 1'b0;
    assign epv_vd = 5'h0;      assign epv_vres = 128'h0;
    assign epv_vcfg_nxt = 32'h0;
    assign epv_prof_mem_words = 32'h0;   assign epv_prof_dot_ops = 32'h0;
    assign epv_prof_mac_ops = 32'h0;     assign epv_prof_active_lanes = 32'h0;
    assign epv_prof_total_lanes = 32'h0; assign epv_prof_stall_cycles = 32'h0;
    assign epv_prof_traps = 32'h0;
  end endgenerate

  wire sync_wires_store = (MEM_SYNC != 0) && memop_in_mem && exmem_mem_write;
  wire sync_wires_read  = (MEM_SYNC != 0) && memop_in_mem && exmem_mem_read;
  wire sync_wires_xload = (MEM_SYNC != 0) && memop_in_mem && m_cross && !mem_x_phase;
  wire sync_ls_wait     = (MEM_SYNC != 0) && idex_valid && idex_mem_read
                          && (sync_wires_store || sync_wires_read || sync_wires_xload);

  reg  [31:0] ls_addr_q;
  reg         ls_held_q;
  wire        ls_in_ex = idex_valid && idex_mem_read;
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      ls_addr_q <= 32'h0; ls_held_q <= 1'b0;
    end else begin
      if (ls_in_ex) begin
        if (sync_ls_wait && !ls_held_q) begin
          ls_addr_q <= alu_y;
          ls_held_q <= 1'b1;
        end else if (!sync_ls_wait) begin
          ls_held_q <= 1'b0;
        end
      end else begin
        ls_held_q <= 1'b0;
      end
    end
  end
  assign mem_addr  = (MEM_SYNC != 0) ? ((ls_in_ex && ls_held_q) ? ls_addr_q : alu_y)
                                     : alu_y;
  assign br_target = idex_fixed_target;
  assign jr_target = (idex_jal_is ? idex_fixed_target : (fwd1 + idex_imm))
                     & 32'hFFFF_FFFE;

  wire br_eq_fast = (fwd1 == fwd2);
  wire br_lt_s_fast = ($signed(fwd1) < $signed(fwd2));
  wire br_lt_u_fast = (fwd1 < fwd2);
  wire br_lt_fast = ((idex_f3 == 3'd4) || (idex_f3 == 3'd5))
                    ? br_lt_s_fast : br_lt_u_fast;
  wire cond_take = (idex_f3==3'd0) ?  br_eq_fast :
                   (idex_f3==3'd1) ? ~br_eq_fast :
                   (idex_f3==3'd2) ?  br_eq_fast :
                   (idex_f3==3'd3) ? ~br_eq_fast :
                   (idex_f3==3'd4) ?  br_lt_fast :
                   (idex_f3==3'd5) ? ~br_lt_fast :
                   (idex_f3==3'd6) ?  br_lt_fast :
                                     ~br_lt_fast;
  wire c_ld = idex_valid && idex_mem_read;
  wire c_st = idex_valid && idex_mem_write;

  assign ex_stall_front  = (idex_is_md && md_busy) ||
                          (idex_is_epv && epv_busy && !epv_mem_fault) ||
                          epv_pre_hold || mem_hold || sync_ls_wait;
  assign ex_stall_pipe   = (idex_is_md && md_busy) ||
                          (idex_is_epv && epv_busy && !epv_mem_fault) ||
                          epv_pre_hold || mem_hold || sync_ls_wait;
  assign ex_stall_commit = (idex_is_md && md_busy) ||
                          (idex_is_epv && epv_busy && !epv_mem_fault) ||
                          epv_pre_hold || mem_hold || sync_ls_wait;
  assign ex_stall        = ex_stall_commit;

  wire ma_half = (idex_f3==3'd1) && mem_addr[0];
  wire ma_word = (idex_f3==3'd2) && (mem_addr[1:0] != 2'b00);
  wire misaligned = (c_ld || c_st) && (ma_half || ma_word);

  wire        epv_ma_fault;
  wire ma_trap = (SUPPORT_UNALIGNED == 0) && misaligned;

  wire [2:0] x_wb = (idex_f3==3'd2)                   ? 3'd4
                  : (idex_f3==3'd1 || idex_f3==3'd5) ? 3'd2 : 3'd1;
  wire       x_cross = (c_ld || c_st) && (SUPPORT_UNALIGNED != 0) &&
                       (({2'b00, mem_addr[1:0]} + {1'b0, x_wb}) > 4'd4);
  wire [31:0] x_hi_addr = {mem_addr[31:2] + 30'd1, 2'b00};

  wire x_bound  = x_cross && !addr_ok(x_hi_addr);

  wire pmp_rd_deny, pmp_wr_deny;

  wire [31:0] epv_base = fwd1;
  wire        epv_mem_rd = epv_mem_start && (idex_f3 == `EPV_F3_LVB);
  wire        epv_mem_wr = epv_mem_start && (idex_f3 == `EPV_F3_SVB);
  wire        epv_ma_pre = epv_mem_start && (epv_base[1:0] != 2'b00);
  wire        epv_bus_pre = epv_mem_start &&
                    ((!addr_ok(epv_base) || !addr_ok(epv_base + 32'd4) ||
                      !addr_ok(epv_base + 32'd8) || !addr_ok(epv_base + 32'd12)) ||
                     pmp_rd_deny || pmp_wr_deny);
  wire        epv_ma_trap = epv_pre_valid_q && epv_pre_ma_q;
  wire        epv_bus_err = epv_pre_valid_q && epv_pre_bus_q;
  assign epv_ma_fault = (MEM_SYNC == 0) ? epv_ma_pre : epv_ma_trap;
  assign epv_mem_fault = (MEM_SYNC == 0) ? (epv_ma_pre || epv_bus_pre)
                                         : (epv_ma_trap || epv_bus_err);
  assign epv_pre_hold = (MEM_SYNC != 0) && epv_mem_start && !epv_pre_valid_q;
  assign epv_mem_allow = (MEM_SYNC == 0) || epv_pre_valid_q;
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      epv_pre_valid_q <= 1'b0; epv_pre_ma_q <= 1'b0; epv_pre_bus_q <= 1'b0;
    end else if (epv_pre_hold) begin
      epv_pre_valid_q <= 1'b1;
      epv_pre_ma_q <= epv_ma_pre;
      epv_pre_bus_q <= epv_bus_pre;
    end else if (!epv_mem_start) begin
      epv_pre_valid_q <= 1'b0;
    end
  end
  wire bus_err    = ((c_ld || c_st) &&
                    (!addr_ok(mem_addr) || x_bound || pmp_rd_deny || pmp_wr_deny))
                    || epv_bus_err || epv_ma_fault || ((MEM_SYNC == 0) && epv_bus_pre);
  wire fetch_err  = idex_valid && !addr_ok(idex_pc);

  wire br_err     = idex_valid && idex_is_br && cond_take &&
                    idex_fixed_target_bad;
  wire jr_err     = idex_valid && idex_is_jmp &&
                    (idex_jal_is ? idex_fixed_target_bad
                                 : (!addr_ok(jr_target) || jr_target[1]));
  wire epv_bad    = idex_valid && idex_is_epv && epv_illegal;
  wire sys_exc    = idex_valid && (idex_do_ebreak || idex_do_ecall);
  wire ill_exc    = idex_valid && (idex_illegal || epv_bad);

  reg [4:0]  c_cause;
  reg [31:0] c_tval;
  always @* begin
    if (ill_exc)            begin c_cause=`EXC_ILLEGAL; c_tval=idex_inst; end
    else if (fetch_err)     begin c_cause=`EXC_IAF;     c_tval=idex_pc;   end
    else if (br_err)        begin c_cause=5'd0;         c_tval=br_target; end
    else if (jr_err)        begin c_cause=5'd0;         c_tval=jr_target; end
    else if (idex_do_ebreak)begin c_cause=`EXC_IBREAK;  c_tval=idex_pc;   end
    else if (idex_do_ecall) begin c_cause=`EXC_ECM;     c_tval=32'h0;     end
    else if (ma_trap)       begin c_cause=(c_ld || epv_mem_rd)?`EXC_LAMF:`EXC_SAMF;
                                  c_tval=epv_ma_fault ? epv_base : mem_addr; end
    else                    begin c_cause=(c_ld || epv_mem_rd)?`EXC_LAF:`EXC_SAF;
                                  c_tval=epv_mem_start ? epv_base : mem_addr; end
  end
  assign exc_cause = c_cause;
  assign exc_tval  = c_tval;

  assign ex_exc   = idex_valid && (ill_exc || fetch_err || br_err || jr_err ||
                                   sys_exc || ma_trap || bus_err) && !ex_stall_commit;
  assign irq_now  = csr_irq_any && idex_valid && !ex_stall_commit && !ex_exc;
  assign trap_fire= ex_exc || irq_now;
  assign mret_go  = idex_valid && idex_do_mret && !ex_exc && !irq_now && !ex_stall_commit;

  assign trap_target = irq_now ? csr_irq_target : csr_mtvec_base;

  assign branch_take = idex_valid && idex_is_br  && cond_take && !trap_fire && !ex_stall_commit;
  assign jump_take   = idex_valid && idex_is_jmp && !trap_fire && !ex_stall_commit;
  assign redirect    = trap_fire || mret_go || branch_take || jump_take;

  assign ex_result = idex_is_md  ? md_result
                   : idex_is_epv ? epv_xres
                   : idex_is_csr ? csr_rdata
                   : idex_wr_pc4 ? idex_pc4
                   : idex_a_immu ? idex_imm
                   : alu_y;

  assign ex_commit = idex_valid && !ex_stall_commit && !trap_fire && !mret_go;

  wire [31:0] csr_mtvec_mux;
  wire [4:0]  irq_cause = i_irq_ext ? `IRQ_M_EXT_NUM
                          : (i_irq_timer ? 5'd7 : 5'd3);

  wire [11:0] csr_addr_ex = idex_inst[31:20];
  wire        csr_cnt_wr  = csr_wr_now &&
      (csr_addr_ex == 12'hB00 || csr_addr_ex == 12'hB80 ||
       csr_addr_ex == 12'hB02 || csr_addr_ex == 12'hB82);
  wire        csr_prof_rst = csr_wr_now && (csr_addr_ex == 12'h7C8);
  assign epv_prof_reset = csr_prof_rst &&
                          (idex_f3[2] ? idex_rs1[0] : fwd1[0]);

  epv32_csr #(.IMPID(IMPID), .PMP_N(4)) u_csr (
    .clk(clk), .rst_n(rst_n),
    .i_csr_en(idex_valid && idex_is_csr && !ex_stall_commit),
    .i_csr_op(idex_f3[1:0]), .i_csr_imm(idex_f3[2]),
    .i_addr(idex_inst[31:20]),
    .i_wdata(idex_f3[2] ? {27'b0, idex_rs1} : fwd1),
    .o_rdata(csr_rdata), .o_wr(csr_wr_now),
    .o_mtvec(csr_mtvec_mux), .o_mtvec_base(csr_mtvec_base),
    .o_mepc(csr_mepc_w), .o_mie(csr_mie),
    .o_dbg_mtval(csr_dbg_mtval), .o_dbg_mcause(csr_dbg_mcause),
    .i_trap(trap_fire), .i_cause(irq_now ? irq_cause : exc_cause),
    .i_is_irq(irq_now),
    .i_trap_pc(idex_pc), .i_tval(irq_now ? 32'h0 : exc_tval), .i_mret(mret_go),
    .i_irq_timer(i_irq_timer), .i_irq_soft(i_irq_soft), .i_irq_ext(i_irq_ext),
    .o_irq_any(csr_irq_any), .o_irq_target(csr_irq_target),
    .o_mret_target(csr_mret_target),
    .i_inst_retired(ex_commit && !csr_cnt_wr), .i_clk_tick(1'b1),
    .i_vcfg(epv_vcfg), .o_mcycle(csr_mcycle), .o_minstret(csr_minstret),
    .i_vrf_wr(epv_vrf_wr), .i_vcfg_wr(epv_vcfg_wr),
    .i_epv_prof_mem_words(epv_prof_mem_words),
    .i_epv_prof_dot_ops(epv_prof_dot_ops), .i_epv_prof_mac_ops(epv_prof_mac_ops),
    .i_epv_prof_active_lanes(epv_prof_active_lanes),
    .i_epv_prof_total_lanes(epv_prof_total_lanes),
    .i_epv_prof_stall_cycles(epv_prof_stall_cycles), .i_epv_prof_traps(epv_prof_traps),
    .i_pmp_a0(epv_mem_start ? epv_base : mem_addr),
    .i_pmp_a1(epv_mem_start ? epv_base + 32'd4 : x_hi_addr),
    .i_pmp_a2(epv_base + 32'd8), .i_pmp_a3(epv_base + 32'd12),
    .i_pmp_a1_en(x_cross || epv_mem_start),
    .i_pmp_a2_en(epv_mem_start), .i_pmp_a3_en(epv_mem_start),
    .i_pmp_rd_en(c_ld || epv_mem_rd), .i_pmp_wr_en(c_st || epv_mem_wr),
    .o_pmp_rd_deny(pmp_rd_deny), .o_pmp_wr_deny(pmp_wr_deny));

  wire [31:0] pc_next = redirect   ? (trap_fire ? trap_target
                                    : mret_go  ? csr_mret_target
                                    : jump_take ? jr_target : br_target)
                : fetch_hold ? pc : pc + 32'd4;

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) pc_q <= `ADDR_RAM_BASE;
    else        pc_q <= pc_next;
  end

  assign memop_in_mem = exmem_valid && (exmem_mem_read || exmem_mem_write);
  assign epv_grant    = epv_mreq && !memop_in_mem;

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      exmem_valid<=0; exmem_reg_write<=0; exmem_mem_read<=0;
      exmem_mem_write<=0; exmem_rd<=0; exmem_f3<=0; exmem_result<=0;
      exmem_rs2<=0; exmem_addr<=0; exmem_pc<=0;
    end else if (mem_hold) begin

      exmem_valid     <= exmem_valid;
      exmem_reg_write <= exmem_reg_write;
      exmem_mem_read  <= exmem_mem_read;
      exmem_mem_write <= exmem_mem_write;
      exmem_rd        <= exmem_rd;
      exmem_f3        <= exmem_f3;
      exmem_result    <= exmem_result;
      exmem_rs2       <= exmem_rs2;
      exmem_addr      <= exmem_addr;
      exmem_pc        <= exmem_pc;
    end else begin
      exmem_valid     <= ex_commit;
      exmem_reg_write <= ex_commit && idex_reg_write;
      exmem_mem_read  <= ex_commit && idex_mem_read;
      exmem_mem_write <= ex_commit && idex_mem_write;
      exmem_rd        <= idex_rd;
      exmem_f3        <= idex_f3;
      exmem_result    <= ex_result;
      exmem_rs2       <= fwd2;
      exmem_addr      <= mem_addr;
      exmem_pc        <= idex_pc;
    end
  end

  wire [1:0]  m_off   = exmem_addr[1:0];

  wire [2:0]  m_wb    = (exmem_f3==3'd2)            ? 3'd4
                      : (exmem_f3==3'd1 || exmem_f3==3'd5) ? 3'd2 : 3'd1;
  wire        m_active = exmem_valid && (exmem_mem_read || exmem_mem_write);
  assign m_cross  = m_active && (SUPPORT_UNALIGNED != 0) &&
                    (({2'b00, m_off} + {1'b0, m_wb}) > 4'd4);
  assign mem_hold = m_cross && !mem_x_phase;

  wire [31:0] m_word0 = {exmem_addr[31:2], 2'b00};
  wire [31:0] m_word1 = m_word0 + 32'd4;
  wire [6:0]  m_sh    = {2'b00, m_off, 3'b000};
  wire [6:0]  m_wb8   = {1'b0, m_wb, 3'b000};

  wire [63:0] m_widen = (exmem_mem_read) ? 64'd0
                      : (exmem_f3==3'd2) ? {32'b0, exmem_rs2}
                      : (exmem_f3==3'd1) ? {48'b0, exmem_rs2[15:0]}
                      :                    {56'b0, exmem_rs2[7:0]};
  wire [63:0] m_val64 = m_widen << m_sh;
  wire [63:0] m_lmask = {64{1'b1}} >> (7'd64 - m_wb8);
  wire [63:0] m_be64  = m_lmask << m_sh;

  wire [3:0]  m_be0   = { |m_be64[31:24], |m_be64[23:16],
                          |m_be64[15:8],  |m_be64[7:0]  };
  wire [3:0]  m_be1   = { |m_be64[63:56], |m_be64[55:48],
                          |m_be64[47:40], |m_be64[39:32] };

  wire [63:0] m_win     = m_cross ? {i_dmem_rdata, mem_x_lo}
                                  : {i_dmem_rdata, i_dmem_rdata};
  wire [63:0] m_shift64 = m_win >> m_sh;
  wire [31:0] m_rdata   = m_shift64[31:0];

  wire        sync_ex_rd = (MEM_SYNC != 0) && idex_valid && idex_mem_read;
  wire [31:0] sync_daddr = sync_wires_store ? (mem_x_phase ? m_word1 : m_word0)
                         : sync_wires_xload ? m_word1
                         : (epv_mreq && epv_grant) ? epv_maddr
                         : (memop_in_mem && exmem_mem_read) ? (mem_x_phase ? m_word1 : exmem_addr)
                         : mem_addr;
  assign o_dmem_en    = (MEM_SYNC != 0)
                          ? (memop_in_mem || (epv_mreq && epv_grant) || sync_ex_rd)
                          : (memop_in_mem || (epv_mreq && epv_grant));
  assign o_dmem_addr  = (MEM_SYNC != 0) ? sync_daddr
                          : (memop_in_mem ? (mem_x_phase ? m_word1 : m_word0) : epv_maddr);
  assign o_dmem_we    = (memop_in_mem && exmem_mem_write) || (epv_mwe && epv_grant);
  assign o_dmem_wdata = memop_in_mem ? (mem_x_phase ? m_val64[63:32] : m_val64[31:0])
                                     : epv_mwdata;
  assign o_dmem_be    = memop_in_mem ? (mem_x_phase ? m_be1 : m_be0)
                                     : 4'b1111;

  wire [31:0] mem_load = exmem_mem_read
                       ? ld_ext(exmem_f3[2:0], 2'b00, m_rdata)
                       : exmem_result;

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      mem_x_phase <= 1'b0; mem_x_lo <= 32'd0;
    end else if (m_cross && !mem_x_phase) begin
      mem_x_phase <= 1'b1;
      mem_x_lo    <= i_dmem_rdata;
    end else if (mem_x_phase) begin
      mem_x_phase <= 1'b0;
    end
  end

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      memwb_valid<=0; memwb_reg_write<=0; memwb_rd<=0; memwb_wdata<=0;
      memwb_mem_write<=0; memwb_be<=0; memwb_addr<=0; memwb_raw<=0; memwb_pc<=0;
    end else if (mem_hold) begin

      memwb_valid<=0; memwb_reg_write<=0; memwb_rd<=0; memwb_wdata<=0;
      memwb_mem_write<=0; memwb_be<=0; memwb_addr<=0; memwb_raw<=0; memwb_pc<=0;
    end else begin
      memwb_valid     <= exmem_valid;
      memwb_reg_write <= exmem_reg_write;
      memwb_rd        <= exmem_rd;
      memwb_wdata     <= mem_load;
      memwb_mem_write <= exmem_mem_write;

      memwb_be        <= (m_be0 | m_be1) & {4{exmem_mem_write}};
      memwb_addr      <= exmem_addr;
      memwb_raw       <= exmem_rs2;
      memwb_pc        <= exmem_pc;
    end
  end

  assign rf_we    = memwb_valid && memwb_reg_write && (memwb_rd != 5'd0);
  assign rf_waddr = memwb_rd;
  assign rf_wdata = memwb_wdata;

  assign o_tr_valid = memwb_valid;
  assign o_tr_pc    = memwb_pc;
  assign o_tr_rd    = memwb_rd;
  assign o_tr_wdata = memwb_wdata;
  assign o_tr_regwr = rf_we;
  assign o_tr_memwr = memwb_mem_write;
  assign o_tr_addr  = memwb_addr;
  assign o_tr_mdata = memwb_raw;
  assign o_tr_mbe   = memwb_be;

  assign o_epv_vd      = epv_vd;
  assign o_epv_vres    = epv_vres;
  assign o_epv_vcfg    = epv_vcfg_nxt;
  assign o_epv_vcfg_wr = epv_vcfg_wr;
  assign o_epv_baddr   = epv_maddr;
  assign o_epv_bwdata  = epv_mwdata;
  assign o_epv_bwe     = epv_mwe && epv_mreq && epv_grant;
  assign o_epv_vwr     = epv_vrf_wr;
  assign o_epv_done    = epv_done && idex_valid && idex_is_epv;
  assign o_epv_pc      = idex_pc;
  assign o_trap_target = trap_target;

`ifdef EPV_ASSERTIONS
  `include "epv32_assert_core.vh"
`endif

  wire _unused = &{1'b0, md_done, epv_xwr, epv_done, epv_vrf_wr, epv_v0,
                   csr_wr_now, d_do_wfi, uses_rs2, 1'b0};

endmodule
