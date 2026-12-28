/* Yosys SAT 直接实例化真实 epv32_epv；s1/s2/sdst 来自未初始化 VRF，
 * SAT 将它们视为任意输入，因此断言覆盖全部 128-bit 向量组合，不是随机抽样。 */
`include "epv32_defs.vh"

module epv_arith_formal (
  input  wire        clk,
  input  wire        rst_n,
  input  wire [2:0]  op,
  output reg         proof_ok
);
  wire [31:0] xres;
  wire xwr, done, busy, illegal, vrf_wr;
  wire [127:0] v0, fs1, fs2, fsdst, fres;
  wire [31:0] fdot;
  wire mem_req, mem_first, mem_we;
  wire [31:0] mem_addr, mem_base, mem_wdata;
  wire [31:0] vcfg_q;

  reg [6:0] f7;
  always @* begin
    case (op)
      0: f7 = `EPV_F7_VADD8;
      1: f7 = `EPV_F7_VSUB8;
      2: f7 = `EPV_F7_VPOOL2;
      3: f7 = `EPV_F7_VREQ4;
      4: f7 = `EPV_F7_VMAC4;
      5: f7 = `EPV_F7_VDOT8;
      default: f7 = `EPV_F7_VZERO;
    endcase
  end

  epv32_epv dut (
    .clk(clk), .rst_n(rst_n), .i_valid(1'b1), .i_is_c0(1'b0),
    .i_f3(3'd0), .i_f7(f7), .i_rd(5'd0), .i_rs1f(5'd1), .i_rs2f(5'd2),
    .i_gpr1(32'd0), .i_gpr2(32'd0), .i_imm(12'd0),
    .i_trap_block(1'b0), .i_mem_allow(1'b1), .i_prof_reset(1'b0),
    .o_mem_req(mem_req), .o_mem_start(), .o_mem_addr(mem_addr),
    .o_mem_we(mem_we), .o_mem_wdata(mem_wdata),
    .i_mem_rdata(32'd0), .i_mem_grant(1'b0),
    .o_xres(xres), .o_xwr(xwr), .o_done(done), .o_busy(busy),
    .o_illegal(illegal), .o_vcfg(vcfg_q), .o_v0(v0), .o_vrf_wr(vrf_wr),
    .o_vcfg_wr(), .o_prof_mem_words(), .o_prof_dot_ops(), .o_prof_mac_ops(),
    .o_prof_active_lanes(), .o_prof_total_lanes(), .o_prof_stall_cycles(),
    .o_prof_traps(),
    .formal_s1(fs1), .formal_s2(fs2), .formal_sdst(fsdst),
    .formal_res(fres), .formal_dot(fdot)
  );

  function automatic [7:0] sat8;
    input signed [63:0] v;
    begin
      if (v > 64'sd127) sat8 = 8'sd127;
      else if (v < -64'sd128) sat8 = -8'sd128;
      else sat8 = v[7:0];
    end
  endfunction

  reg signed [7:0] a, b;
  reg signed [9:0] sum;
  reg signed [63:0] av, mv, prd, hi, rnd, sh, of;
  reg signed [31:0] acc, dotref;
  reg [127:0] ref;
  integer i, g;

  always @* begin
    proof_ok = 1'b1;
    ref = 128'h0;
    dotref = 32'sd0;
    for (i = 0; i < 16; i = i + 1) begin
      a = fs1[i*8 +: 8];
      b = fs2[i*8 +: 8];
      case (op)
        0: begin
          sum = {a[7], a} + {b[7], b};
          ref[i*8 +: 8] = vcfg_q[17] ? sat8(sum) : sum[7:0];
        end
        1: begin
          sum = {a[7], a} - {b[7], b};
          ref[i*8 +: 8] = vcfg_q[17] ? sat8(sum) : sum[7:0];
        end
        4: dotref = dotref + a * b;
        5: dotref = dotref + a * b;
        default: ref[i*8 +: 8] = 8'h0;
      endcase
    end
    if (op == 2) begin
      for (g = 0; g < 8; g = g + 1) begin
        a = fs1[g*16 +: 8];
        b = fs1[g*16 + 8 +: 8];
        ref[g*8 +: 8] = (a > b) ? a : b;
      end
    end
    if (op == 3) begin
      for (g = 0; g < 4; g = g + 1) begin
        av = $signed(fs1[g*32 +: 32]);
        mv = $signed(fs2[g*32 +: 32]);
        prd = av * mv;
        hi = (prd + 64'sh4000_0000) >>> 31;
        rnd = (vcfg_q[16] && vcfg_q[4:0] != 0) ? (64'sd1 << (vcfg_q[4:0] - 1)) : 64'sd0;
        sh = (hi + rnd) >>> vcfg_q[4:0];
        of = sh + $signed({{56{vcfg_q[15]}}, vcfg_q[15:8]});
        ref[g*8 +: 8] = sat8(of);
      end
    end
    if (op == 4) begin
      for (g = 0; g < 4; g = g + 1) begin
        acc = $signed(fsdst[g*32 +: 32]);
        for (i = 0; i < 4; i = i + 1) begin
          a = fs1[(g*4+i)*8 +: 8];
          b = fs2[(g*4+i)*8 +: 8];
          acc = acc + a * b;
        end
        ref[g*32 +: 32] = acc;
      end
    end

    case (op)
      0: proof_ok = (fres == ref);
      1: proof_ok = (fres == ref);
      2: proof_ok = (fres == ref);
      3: proof_ok = (fres == ref);
      4: proof_ok = (fres == ref);
      5: proof_ok = (fdot == dotref);
      default: proof_ok = 1'b1;
    endcase
  end
endmodule
