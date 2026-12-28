// epv32_epv.v -- EPV（Embedded Packed-Vector）自定义指令向量运算单元：128 位向量寄存器、点积/乘加/重量化与 16 字节 LVB/SVB 搬运。
// 整个单元待在 EX 级，只在 EX 组合读、完成拍写，因此不需要向量前递网络。
// i_gpr2 是已证明惰性的预留接口，保留是为兼容核侧连线。
`include "epv32_defs.vh"

module epv32_tmac (
  input  wire [127:0] i_act,
  input  wire [127:0] i_tern,
  input  wire [127:0] i_acc,
  output wire [127:0] o_acc
);
  wire signed [14:0] mac   [0:3][0:15];
  wire signed [14:0] sum1  [0:3][0:7];
  wire signed [14:0] sum2  [0:3][0:3];
  wire signed [14:0] sum3  [0:3][0:1];
  wire signed [18:0] dot   [0:3];
  genvar c, i;
  generate
    for (c = 0; c < 4; c = c + 1) begin : G_CHANNEL
      for (i = 0; i < 16; i = i + 1) begin : G_TERNARY_MAC
        wire signed [7:0] a = $signed(i_act[i*8 +: 8]);
        wire [1:0] w = i_tern[c*32+i*2 +: 2];
        wire signed [8:0] neg_a = -{a[7], a};
        wire signed [8:0] pos_a =  {a[7], a};
        assign mac[c][i] = (w == 2'b00) ? {{6{neg_a[8]}}, neg_a}
                       : (w == 2'b10) ? {{6{pos_a[8]}}, pos_a}
                       :                           15'sd0;
      end
      for (i = 0; i < 8; i = i + 1) begin : G_TREE1
        assign sum1[c][i] = mac[c][2*i] + mac[c][2*i+1];
      end
      for (i = 0; i < 4; i = i + 1) begin : G_TREE2
        assign sum2[c][i] = sum1[c][2*i] + sum1[c][2*i+1];
      end
      for (i = 0; i < 2; i = i + 1) begin : G_TREE3
        assign sum3[c][i] = sum2[c][2*i] + sum2[c][2*i+1];
      end
      assign dot[c] = {{4{sum3[c][0][14]}}, sum3[c][0]} +
                      {{4{sum3[c][1][14]}}, sum3[c][1]};
      assign o_acc[c*32 +: 32] = i_acc[c*32 +: 32] + {{13{dot[c][18]}}, dot[c]};
    end
  endgenerate
endmodule

module epv32_epv #(

  parameter MEM_SYNC  = 0,
  parameter DOT_LANES = 16,
  parameter REQ_LANES = 4,
  parameter MUL_IMPL  = "dsp",
  parameter EPV_TMAC_ENABLE = 1,
  parameter [31:0] WBUF0_BASE = 32'd0,
  parameter [31:0] WBUF0_END = 32'd0,
  parameter [31:0] WBUF1_BASE = 32'd0,
  parameter [31:0] WBUF1_END = 32'd0,
  parameter [31:0] WBUF2_BASE = 32'd0,
  parameter [31:0] WBUF2_END = 32'd0,
  parameter [31:0] WBUF3_BASE = 32'd0,
  parameter [31:0] WBUF3_END = 32'd0
)(
  input  wire         clk,
  input  wire         rst_n,

  input  wire         i_valid,
  input  wire         i_is_c0,
  input  wire [2:0]   i_f3,
  input  wire [6:0]   i_f7,
  input  wire [4:0]   i_rd,
  input  wire [4:0]   i_rs1f,
  input  wire [4:0]   i_rs2f,
  input  wire [31:0]  i_gpr1,
  input  wire [31:0]  i_gpr2,
  input  wire [11:0]  i_imm,
  input  wire         i_trap_block,
  input  wire         i_mem_allow,
  input  wire         i_prof_reset,

  output wire         o_mem_req,
  output wire         o_mem_start,
  output wire [31:0]  o_mem_addr,
  output wire         o_mem_we,
  output wire [31:0]  o_mem_wdata,
  input  wire [31:0]  i_mem_rdata,
  input  wire         i_mem_grant,

  output wire [31:0]  o_xres,
  output wire         o_xwr,
  output wire         o_done,
  output wire         o_busy,
  output wire         o_illegal,
  output reg  [31:0]  o_vcfg,

  output wire [127:0] o_v0,
  output wire         o_vrf_wr,
  output wire         o_vcfg_wr,

  output wire [4:0]   o_vd,
  output wire [127:0] o_vres,
  output wire [31:0]  o_vcfg_nxt,

  output wire [31:0]  o_prof_mem_words,
  output wire [31:0]  o_prof_dot_ops,
  output wire [31:0]  o_prof_mac_ops,
  output wire [31:0]  o_prof_active_lanes,
  output wire [31:0]  o_prof_total_lanes,
  output wire [31:0]  o_prof_stall_cycles,
  output wire [31:0]  o_prof_traps
`ifdef FORMAL
  , output wire [127:0] formal_s1, formal_s2, formal_sdst, formal_res
  , output wire [31:0]  formal_dot
`endif
);
  localparam NV = `EPV_VRF_WORDS;

  reg [127:0] vrf [0:NV-1];
  wire [4:0]   vd_n  = i_rd;
  wire [4:0]   vs1_n = i_rs1f;
  wire [4:0]   vs2_n = i_rs2f;
  wire [127:0] s1    = vrf[vs1_n];
  wire [127:0] s2    = vrf[vs2_n];
  wire [127:0] sdst  = vrf[vd_n];
  assign o_v0 = vrf[0];

  wire c0_lvb  = i_is_c0 && (i_f3 == `EPV_F3_LVB);
  wire c0_svb  = i_is_c0 && (i_f3 == `EPV_F3_SVB);
  wire c0_mvx  = i_is_c0 && (i_f3 == `EPV_F3_MVX);
  wire c0_xmv  = i_is_c0 && (i_f3 == `EPV_F3_XMV);
  wire c0_cfg  = i_is_c0 && (i_f3 == `EPV_F3_CFG);
  wire c0_cfgr = i_is_c0 && (i_f3 == `EPV_F3_CFGR);
  wire c0_ok   = c0_lvb | c0_svb | c0_mvx | c0_xmv | c0_cfg | c0_cfgr;

  wire c1_dot   = !i_is_c0 && (i_f7 == `EPV_F7_VDOT8);
  wire c1_mac4v = !i_is_c0 && (i_f7 == `EPV_F7_VMAC4);
  wire c1_mac4s = !i_is_c0 && (i_f7 == `EPV_F7_VMAC4S);
  wire c1_mac4  = c1_mac4v | c1_mac4s;
  wire c1_add8  = !i_is_c0 && (i_f7 == `EPV_F7_VADD8);
`ifdef EPV_ENABLE_VREQ4_RELU
  wire req_relu = !i_is_c0 && (i_f7 == `EPV_F7_VREQ4_RELU);
  wire c1_req4  = (!i_is_c0 && (i_f7 == `EPV_F7_VREQ4)) || req_relu;
`else
  wire c1_req4  = !i_is_c0 && (i_f7 == `EPV_F7_VREQ4);
`endif
  wire c1_max8  = !i_is_c0 && (i_f7 == `EPV_F7_VMAX8);
  wire c1_relu8 = !i_is_c0 && (i_f7 == `EPV_F7_VRELU8);
  wire c1_sra4  = !i_is_c0 && (i_f7 == `EPV_F7_VSRA4);
  wire c1_zero  = !i_is_c0 && (i_f7 == `EPV_F7_VZERO);
  wire c1_pool2 = !i_is_c0 && (i_f7 == `EPV_F7_VPOOL2);
  wire c1_sub8  = !i_is_c0 && (i_f7 == `EPV_F7_VSUB8);
  wire c1_min8  = !i_is_c0 && (i_f7 == `EPV_F7_VMIN8);
  wire c1_dot2t = !i_is_c0 && (i_f7 == `EPV_F7_VDOT2T);
  wire c1_ok    = c1_dot | c1_mac4 | c1_add8 | c1_sub8 | c1_max8 | c1_min8 |
                  c1_relu8 | c1_sra4 | c1_req4 | c1_zero | c1_pool2 | c1_dot2t;

  wire c1_f3_bad = !i_is_c0 && (i_f3 != 3'd0);

  wire rd_is_vec  = c0_mvx |
                    c1_mac4 | c1_add8 | c1_sub8 | c1_max8 | c1_min8 |
                    c1_req4 | c1_relu8 | c1_sra4 | c1_zero | c1_pool2 | c1_dot2t;
  wire rs2_is_vec = c0_lvb | c0_svb | c0_xmv |
                    c1_mac4 | c1_add8 | c1_sub8 | c1_max8 | c1_min8 | c1_req4 |
                    c1_dot2t;
  wire rs1_is_vec = c1_mac4v | c1_add8 | c1_sub8 | c1_max8 | c1_min8 | c1_req4 |
                    c1_relu8 | c1_sra4 | c1_pool2 | c1_dot2t;
  wire field_bad = ((i_rd   >= 5'd20) & rd_is_vec)  |
                   ((i_rs2f >= 5'd20) & rs2_is_vec) |
                   ((i_rs1f >= 5'd20) & rs1_is_vec);

  assign o_illegal = i_valid && (field_bad || c1_f3_bad ||
                                 (!EPV_TMAC_ENABLE && c1_dot2t) ||
                                 (i_is_c0 && !c0_ok) || (!i_is_c0 && !c1_ok));
  wire active = i_valid && !o_illegal;
  wire is_mem = c0_lvb | c0_svb;

  reg          mrun;
  wire [4:0]   mv_n    = i_rs2f;
  wire [127:0] svb_src = vrf[mv_n];
  wire         mem_start_raw = i_valid && is_mem && !o_illegal && !mrun;
  wire         mem_ph = i_valid && !o_illegal && !i_trap_block && is_mem &&
                         (mrun || i_mem_allow);
  assign o_mem_start = mem_start_raw;

  wire        v_s_sat = (o_vcfg[7:0] > 8'd31);
  wire [4:0]  v_s     = v_s_sat ? 5'd31 : o_vcfg[4:0];
  wire        v_rnd   = o_vcfg[16];
  wire        v_sat   = o_vcfg[17];
  wire signed [7:0] v_rb = o_vcfg[15:8];

  function [7:0] sat8_9;
    input signed [8:0] v;
    input              sat;
    begin
      if      (sat &&  v > 9'sd127)   sat8_9 =  8'sd127;
      else if (sat &&  v < -9'sd128)  sat8_9 = -8'sd128;
      else                            sat8_9 =  v[7:0];
    end
  endfunction

  function [7:0] sat8_64;
    input signed [63:0] v;
    begin
      if      (v > 64'sd127)   sat8_64 =  8'sd127;
      else if (v < -64'sd128)  sat8_64 = -8'sd128;
      else                     sat8_64 =  v[7:0];
    end
  endfunction

  wire [127:0] r_add8, r_sub8, r_max8, r_min8, r_relu8, r_pool2;
  genvar g;
  generate
    for (g = 0; g < 16; g = g + 1) begin : G_I8
      wire signed [7:0]  x  = s1[g*8 +: 8];
      wire signed [7:0]  y  = s2[g*8 +: 8];
      wire signed [8:0]  su = {x[7], x} + {y[7], y};
      wire signed [8:0]  ss = {x[7], x} - {y[7], y};
      assign r_add8[g*8 +: 8]  = sat8_9(su, v_sat);
      assign r_sub8[g*8 +: 8]  = sat8_9(ss, v_sat);
      assign r_max8[g*8 +: 8]  = (x > y) ? x : y;
      assign r_min8[g*8 +: 8]  = (x < y) ? x : y;
      assign r_relu8[g*8 +: 8] = (x < 8'sd0) ? 8'sd0 : x;
    end
    for (g = 0; g < 8; g = g + 1) begin : G_POOL
      wire signed [7:0] p = s1[g*16 +: 8];
      wire signed [7:0] q = s1[g*16 + 8 +: 8];
      assign r_pool2[g*8 +: 8] = (p > q) ? p : q;
    end
  endgenerate
  assign r_pool2[127:64] = 64'h0;

  localparam DOT_STEPS = 16 / DOT_LANES;
  localparam REQ_STEPS = 4 / REQ_LANES;
  reg        calc_run;
  reg  [4:0] calc_cnt;
  reg [127:0] req_acc;
  wire       calc_op = c1_dot | c1_mac4 | c1_req4;
  wire       calc_multi = (c1_dot || c1_mac4) ? (DOT_STEPS > 1) : (REQ_STEPS > 1);
  wire [4:0] calc_last_count = (c1_dot || c1_mac4) ? (DOT_STEPS - 1) : (REQ_STEPS - 1);
  wire       calc_last = calc_op &&
                          (calc_run ? (calc_cnt == calc_last_count) : !calc_multi);
  wire       calc_start = active && calc_op && !calc_run;
  wire       calc_done  = active && calc_op && calc_last;

  function signed [17:0] mul8_lut;
    input signed [7:0] a;
    input signed [7:0] b;
    reg [7:0] aa, bb;
    reg [15:0] mag, partial;
    reg neg;
    integer pi, pj;
    begin
      aa = a[7] ? (~a + 8'd1) : a;
      bb = b[7] ? (~b + 8'd1) : b;
      mag = 16'd0;
      for (pi = 0; pi < 8; pi = pi + 1) begin
        partial = 16'd0;
        for (pj = 0; pj < 8; pj = pj + 1)
          if (aa[pi] && bb[pj]) partial[pj + pi] = 1'b1;
        mag = mag + partial;
      end
      neg = a[7] ^ b[7];
      mul8_lut = neg ? -$signed({2'b00, mag}) : $signed({2'b00, mag});
    end
  endfunction

  function signed [63:0] mul32_lut;
    input signed [31:0] a;
    input signed [31:0] b;
    reg [31:0] aa, bb;
    reg [63:0] mag, partial;
    reg neg;
    integer pi;
    begin
      aa = a[31] ? (~a + 32'd1) : a;
      bb = b[31] ? (~b + 32'd1) : b;
      mag = 64'd0;
      for (pi = 0; pi < 32; pi = pi + 1) begin
        partial = {32'b0, aa} << pi;
        if (bb[pi]) mag = mag + partial;
      end
      neg = a[31] ^ b[31];
      mul32_lut = neg ? -$signed(mag) : $signed(mag);
    end
  endfunction

  wire [4:0] dot_base = calc_cnt * DOT_LANES;
  wire [127:0] dot_left = c1_mac4s ? {4{i_gpr1}} : s1;
  wire [DOT_LANES*18-1:0] prod18;
  generate
    for (g = 0; g < DOT_LANES; g = g + 1) begin : G_DOT
      wire signed [7:0] dx = $signed(dot_left[(dot_base + g)*8 +: 8]);
      wire signed [7:0] dy = $signed(s2[(dot_base + g)*8 +: 8]);
      if (MUL_IMPL == "dsp") begin : G_DOT_DSP
        assign prod18[g*18 +: 18] = dx * dy;
      end else begin : G_DOT_LUT
        assign prod18[g*18 +: 18] = mul8_lut(dx, dy);
      end
    end
  endgenerate

  reg [31:0] batch_active;
  integer pl;
  always @* begin
    batch_active = 32'd0;
    for (pl = 0; pl < DOT_LANES; pl = pl + 1)
      if (prod18[pl*18 +: 18] != 18'd0) batch_active = batch_active + 32'd1;
  end

  reg [31:0] prof_mem_words, prof_dot_ops, prof_mac_ops;
  reg [31:0] prof_active_lanes, prof_total_lanes, prof_stall_cycles, prof_traps;
  assign o_prof_mem_words    = prof_mem_words;
  assign o_prof_dot_ops      = prof_dot_ops;
  assign o_prof_mac_ops      = prof_mac_ops;
  assign o_prof_active_lanes = prof_active_lanes;
  assign o_prof_total_lanes  = prof_total_lanes;
  assign o_prof_stall_cycles = prof_stall_cycles;
  assign o_prof_traps        = prof_traps;

  reg signed [31:0] dot_acc;
  reg signed [31:0] dot_chunk;
  integer kd;
  always @* begin
    dot_chunk = 32'sd0;
    for (kd = 0; kd < DOT_LANES; kd = kd + 1)
      dot_chunk = dot_chunk +
        $signed({{14{prod18[kd*18 + 17]}}, prod18[kd*18 +: 18]});
  end
  wire signed [31:0] dot_result = dot_chunk + (calc_run ? dot_acc : 32'sd0);

  wire [127:0] r_mac4;
  reg  [127:0] mac_acc;
  reg  signed [31:0] mac_word [0:3];
  integer gm, li;
  always @* begin
    for (gm = 0; gm < 4; gm = gm + 1) begin
      mac_word[gm] = calc_run ? $signed(mac_acc[gm*32 +: 32])
                              : $signed(sdst[gm*32 +: 32]);
      for (li = 0; li < 16; li = li + 1) begin
        if ((li >= dot_base) && (li < dot_base + DOT_LANES) &&
            ((li / 4) == gm)) begin
          mac_word[gm] = mac_word[gm] +
            $signed({{14{prod18[(li-dot_base)*18 + 17]}},
                     prod18[(li-dot_base)*18 +: 18]});
        end
      end
    end
  end
  generate
    for (g = 0; g < 4; g = g + 1) begin : G_MAC_OUT
      assign r_mac4[g*32 +: 32] = mac_word[g];
    end
  endgenerate

  wire [127:0] dot2t;
  epv32_tmac u_tmac (.i_act(s1), .i_tern(s2), .i_acc(sdst), .o_acc(dot2t));

  wire [127:0] r_sra4;
  generate
    for (g = 0; g < 4; g = g + 1) begin : G_SRA
      wire signed [31:0] xv    = $signed(s1[g*32 +: 32]);
      wire signed [31:0] bias  = (v_rnd && (v_s != 5'd0)) ? (32'sd1 << (v_s - 5'd1))
                                                          : 32'sd0;
      wire        [32:0] sum9  = {xv[31], xv} + {bias[31], bias};
      wire [32:0] rsh9 = $signed(sum9) >>> v_s;
      assign r_sra4[g*32 +: 32] = rsh9[31:0];
    end
  endgenerate

  wire [4:0] req_base = calc_cnt * REQ_LANES;
  wire [127:0] r_req_chunk;
  wire [127:0] r_req4 = r_req_chunk << (req_base * 8);
  generate
    for (g = 0; g < REQ_LANES; g = g + 1) begin : G_REQ
      wire signed [31:0] av = $signed(s1[(req_base + g)*32 +: 32]);
      wire signed [31:0] mv = $signed(s2[(req_base + g)*32 +: 32]);
      wire signed [63:0] prd;
      if (MUL_IMPL == "dsp") begin : G_REQ_DSP
        assign prd = av * mv;
      end else begin : G_REQ_LUT
        assign prd = mul32_lut(av, mv);
      end

      wire signed [32:0] hi33 = prd[63:31] + {32'b0, prd[30]};
      wire signed [63:0] hi   = {{31{hi33[32]}}, hi33};
      wire signed [63:0] rnd = (v_rnd && (v_s != 5'd0)) ? (64'sd1 << (v_s - 5'd1))
                                                        : 64'sd0;
      wire signed [63:0] sh  = (hi + rnd) >>> v_s;

      wire signed [63:0] rb_ext = {{56{v_rb[7]}}, v_rb};
      wire signed [63:0] of  = sh + rb_ext;
`ifdef EPV_ENABLE_VREQ4_RELU
      assign r_req_chunk[g*8 +: 8] = (req_relu && of[63]) ? 8'b0 : sat8_64(of);
`else
      assign r_req_chunk[g*8 +: 8] = sat8_64(of);
`endif
    end
  endgenerate
  assign r_req_chunk[127:REQ_LANES*8] = {(128-REQ_LANES*8){1'b0}};
  wire [127:0] req_result = req_acc | r_req4;

  wire [127:0] r_mvx = {4{i_gpr1}};

  reg  [1:0]   wc;
  reg  [127:0] macc;

  reg  [31:0]  base_q;
  reg         base_valid;

  wire         addr_start = mem_start_raw && !base_valid;
  wire [31:0]  base       = (mrun || base_valid) ? base_q : i_gpr1;
  wire         granted  = mem_ph && i_mem_grant;

  wire         word_av;
  wire [127:0] macc_nxt;
  wire         mem_fin;
  generate if (MEM_SYNC != 0) begin : G_MEMLAG
    reg        granted_d;
    reg [1:0]  wc_d;
    always @(posedge clk or negedge rst_n) begin
      if (!rst_n) begin
        granted_d <= 1'b0; wc_d <= 2'd0;
      end else begin
        granted_d <= granted;
        wc_d      <= wc;
      end
    end
    assign word_av  = granted_d && mrun;
    assign macc_nxt = macc | ({96'b0, i_mem_rdata} << {wc_d, 5'b0});
    assign mem_fin  = (word_av && (wc_d == 2'd3)) || wbuf_hit;
  end else begin : G_MEMLAG0
    assign word_av  = granted;
    assign macc_nxt = macc | ({96'b0, i_mem_rdata} << {wc, 5'b0});
    assign mem_fin  = (granted && (wc == 2'd3)) || wbuf_hit;
  end endgenerate

`ifdef EPV_WBUF36_ENABLE

  wire [127:0] wbuf_data;
  wire         wbuf_hit;
  wire         wbuf_group_change;
  wire [31:0]  wbuf_hits, wbuf_misses, wbuf_fills;
  wire [31:0]  wbuf_group_changes, wbuf_invalidations;
  wire         wbuf_in_range = ((base >= WBUF0_BASE) && (base < WBUF0_END)) ||
                               ((base >= WBUF1_BASE) && (base < WBUF1_END)) ||
                               ((base >= WBUF2_BASE) && (base < WBUF2_END)) ||
                               ((base >= WBUF3_BASE) && (base < WBUF3_END));
  wire         wbuf_request = c0_lvb && mem_ph && !mrun && wbuf_in_range && (base[3:0] == 4'hc);
  wire         wbuf_fill = c0_lvb && mem_fin && !wbuf_hit && wbuf_in_range && (base[3:0] == 4'hc);
  epv32_wbuf36 u_wbuf36 (
    .clk(clk), .rst_n(rst_n), .enable(1'b1),
    .request(wbuf_request), .address(base),

    .invalidate(c0_svb && mem_start_raw),
    .fill(wbuf_fill), .fill_address(base), .fill_data(macc_nxt),
    .hit(wbuf_hit), .data(wbuf_data), .group_change(wbuf_group_change),
    .hits(wbuf_hits), .misses(wbuf_misses), .fills(wbuf_fills),
    .group_changes(wbuf_group_changes), .invalidations(wbuf_invalidations));
`else
  wire         wbuf_hit = 1'b0;
  wire [127:0] wbuf_data = 128'b0;
  wire         wbuf_group_change = 1'b0;
  wire [31:0]  wbuf_hits = 0, wbuf_misses = 0, wbuf_fills = 0;
  wire [31:0]  wbuf_group_changes = 0, wbuf_invalidations = 0;
`endif

  assign o_mem_req   = mem_ph && !wbuf_hit;

  assign o_mem_addr  = base + {28'b0, wc, 2'b00};
  assign o_mem_we    = c0_svb && mem_ph;
  assign o_mem_wdata = svb_src[{wc, 5'b0} +: 32];

  wire [127:0] res_vec =
      c0_lvb   ? (wbuf_hit ? wbuf_data : macc_nxt)
    : c0_mvx   ? r_mvx
    : c1_mac4  ? r_mac4
    : c1_dot2t ? dot2t
    : c1_add8  ? r_add8
    : c1_sub8  ? r_sub8
    : c1_max8  ? r_max8
    : c1_min8  ? r_min8
    : c1_relu8 ? r_relu8
    : c1_sra4  ? r_sra4
    : c1_req4  ? req_result
    : c1_pool2 ? r_pool2
    : c1_zero  ? 128'h0
    :            128'h0;

  wire vec_wr = c0_lvb | c0_mvx | c1_mac4 | c1_dot2t | c1_add8 | c1_sub8 | c1_max8 |
                c1_min8 | c1_relu8 | c1_sra4 | c1_req4 | c1_pool2 | c1_zero;

  assign o_xres = c1_dot  ? dot_result
                : c0_xmv  ? s2[31:0]
                : c0_cfgr ? o_vcfg
                :           32'h0;
  assign o_xwr  = o_done && (c1_dot | c0_xmv | c0_cfgr);

  assign o_done = is_mem ? mem_fin : (active && (!calc_op || calc_last));

  assign o_busy = i_valid && !o_illegal && !o_done;
  assign o_vrf_wr = o_done && vec_wr && !i_trap_block;
  assign o_vcfg_wr = o_done && c0_cfg && !i_trap_block;
  assign o_vd   = c0_lvb ? mv_n : vd_n;
  assign o_vres = res_vec;

  assign o_vcfg_nxt = o_vcfg_wr ? (i_gpr1 & 32'h0003_FFFF) : o_vcfg;

`ifdef FORMAL
  assign formal_s1 = s1;
  assign formal_s2 = s2;
  assign formal_sdst = sdst;
  assign formal_res = res_vec;
  assign formal_dot = dot_result;
`endif

  integer vi;
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      calc_run <= 1'b0; calc_cnt <= 5'd0;
      dot_acc <= 32'sd0; mac_acc <= 128'h0; req_acc <= 128'h0;
      wc     <= 2'd0;
      macc   <= 128'h0;
      mrun   <= 1'b0;
      base_valid <= 1'b0;
      o_vcfg <= 32'h0;
      prof_mem_words <= 32'd0; prof_dot_ops <= 32'd0; prof_mac_ops <= 32'd0;
      prof_active_lanes <= 32'd0; prof_total_lanes <= 32'd0;
      prof_stall_cycles <= 32'd0; prof_traps <= 32'd0;
      for (vi = 0; vi < NV; vi = vi + 1) vrf[vi] <= 128'h0;
    end else begin
      if (i_prof_reset) begin
        prof_mem_words <= 32'd0; prof_dot_ops <= 32'd0; prof_mac_ops <= 32'd0;
        prof_active_lanes <= 32'd0; prof_total_lanes <= 32'd0;
        prof_stall_cycles <= 32'd0; prof_traps <= 32'd0;
      end else begin
        if (word_av) prof_mem_words <= prof_mem_words + 32'd1;
        if (o_done && c1_dot) prof_dot_ops <= prof_dot_ops + 32'd1;
        if (o_done && c1_mac4) prof_mac_ops <= prof_mac_ops + 32'd1;
        if ((c1_dot || c1_mac4) && (calc_start || calc_run)) begin
          prof_active_lanes <= prof_active_lanes + batch_active;
          prof_total_lanes  <= prof_total_lanes + DOT_LANES;
        end
        if (o_busy && !i_trap_block)
          prof_stall_cycles <= prof_stall_cycles + 32'd1;
        if ((i_valid && o_illegal) || (mem_start_raw && i_trap_block))
          prof_traps <= prof_traps + 32'd1;
      end

      if (!calc_op || calc_last) begin
        calc_run <= 1'b0; calc_cnt <= 5'd0;
      end else if (calc_start || calc_run) begin
        calc_run <= 1'b1;
        calc_cnt <= calc_cnt + 5'd1;
        if (c1_dot)  dot_acc <= dot_result;
        if (c1_mac4) mac_acc <= r_mac4;
        if (c1_req4) req_acc <= calc_start ? r_req4 : req_result;
      end

      if (addr_start)            base_q <= i_gpr1;
      if (mem_fin || (!mem_ph && !mem_start_raw)) base_valid <= 1'b0;
      else if (addr_start)      base_valid <= 1'b1;

      if (mem_fin || !mem_ph) begin
        wc <= 2'd0; macc <= 128'h0; mrun <= 1'b0;
      end else begin
        if (!mrun)       mrun <= 1'b1;
        if (granted) begin
          if (wc != 2'd3) wc <= wc + 2'd1;
        end

        if (word_av && c0_lvb) macc <= macc_nxt;
      end

      if (o_vrf_wr && c0_lvb)     vrf[mv_n] <= wbuf_hit ? wbuf_data : macc_nxt;
      else if (o_vrf_wr)          vrf[(c0_lvb ? mv_n : vd_n)] <= res_vec;
      if (o_vcfg_wr)              o_vcfg    <= i_gpr1 & 32'h0003_FFFF;
    end
  end

  wire _unused_ok = &{1'b0, i_gpr2, 1'b0};

`ifdef EPV_ASSERTIONS
  `include "epv32_assert_epv.vh"
`endif

endmodule
