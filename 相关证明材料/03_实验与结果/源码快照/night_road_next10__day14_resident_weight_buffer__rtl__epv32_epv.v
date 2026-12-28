// ============================================================================
//  epv32_epv.v  --  EPV (Embedded Packed-Vector) 自定义指令向量运算单元
//
//  数据通路
//    * `EPV_VRF_WORDS 个 128bit 向量寄存器 (当前 20 个), 同一份位流可按
//      16 x int8 / 8 x int16 / 4 x int32 三种视角使用 (lane i 占 bit[i*W +: W])
//    * 16 x (8bit x 8bit) 有符号乘法器 + int32 归约树   -> VDOT8 / VMAC4
//    * 4  x (32bit x 32bit) 有符号乘法器 + 64bit 舍入移位 -> VREQ4 逐通道重量化
//    * 逐 lane int8 加/减/取大/取小/ReLU/2x1 池化        -> generate 展开
//    * 多周期状态机借核的数据总线做 16 字节搬运          -> LVB / SVB (4 次字访问)
//    * 32bit 配置寄存器 vcfg: S / RB / RND / SAT
//
//  流水线约定
//    本单元整个生命周期都待在 EX 级: 向量寄存器只在 EX 组合读、只在完成拍的
//    时钟沿写, 而下一条 EPV 指令最早只能在完成拍的下一拍进入 EX, 所以向量 RAW
//    相关由 o_busy 造成的 EX 冻结天然串行化, 不需要额外的向量前递网络。
//    需要写回 GPR 的三条 (VDOT8 / XMV / CFGR) 走 o_xres, 由核并入 EX 结果选择器。
//
//  语义与 tb/golden/epv_iss.py、sw/inc/epv32_hw.h 逐条对齐;
//  tools/check_encoding_consistency.py 三方比对编码表。
// ============================================================================
`include "epv32_defs.vh"

// ---------------------------------------------------------------- VDOT2T
// 0-DSP ternary MAC unit, kept as a separate module so synthesis can prove the
// new datapath independently of VDOT8/VMAC4/VREQ4's existing multipliers.
// vs1 = 16 signed int8 activations, vs2 = four consecutive 16-weight groups.
// Each 32-bit group encodes 16 little-endian 2-bit weights:
//   00=-1, 01=0, 10=+1, 11=0 (reserved zero; no illegal-weight exception).
// vd.w[k] += sum_{i=0..15} vs1.b[i] * ternary(vs2 bits[32k+2i+:2]).
// Conditional negate/skip plus four balanced 4-level adder trees: no '*'.
// Accumulation is modulo 2^32 (same as VMAC4); vcfg is ignored.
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
  /* MEM_SYNC=1: 存储器为同步读 BRAM, LVB 的四个字滞后地址一拍到达。
   * 默认 0 = 异步读, 时序与认证档完全一致。 */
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
  // ---- EX 级送来的指令与已前递操作数
  input  wire         i_valid,
  input  wire         i_is_c0,      // opcode == CUSTOM0
  input  wire [2:0]   i_f3,
  input  wire [6:0]   i_f7,
  input  wire [4:0]   i_rd,         // vd (搬运/计算) 或 rd (VDOT8/XMV/CFGR)
  input  wire [4:0]   i_rs1f,       // vs1 号; 对 LVB/SVB/MVX/CFG 同时也是 GPR 号
  input  wire [4:0]   i_rs2f,       // vs2 号
  input  wire [31:0]  i_gpr1,
  input  wire [31:0]  i_gpr2,       // 预留: 标量-向量混合运算用, 当前未接入
  input  wire [11:0]  i_imm,
  input  wire         i_trap_block,   // 核预检失败: 禁止首笔搬运访问
  input  wire         i_mem_allow,    // 同步档预检完成后放行
  input  wire         i_prof_reset,   // CSR 0x7C8 写 1: 清零 profile 计数器
  // ---- 数据总线申请 (由核与 MEM 级访存做仲裁)
  output wire         o_mem_req,
  output wire         o_mem_start,    // 搬运首拍, 供核做四字地址/PMP 预检
  output wire [31:0]  o_mem_addr,
  output wire         o_mem_we,
  output wire [31:0]  o_mem_wdata,
  input  wire [31:0]  i_mem_rdata,
  input  wire         i_mem_grant,
  // ---- 握手与结果
  output wire [31:0]  o_xres,
  output wire         o_xwr,
  output wire         o_done,
  output wire         o_busy,
  output wire         o_illegal,
  output reg  [31:0]  o_vcfg,
  // ---- 可见性 (仿真断言 / 覆盖率用)
  output wire [127:0] o_v0,
  output wire         o_vrf_wr,
  output wire         o_vcfg_wr,     // architectural vcfg write completion pulse
  /* ---- 轨迹投影 (差分器 E 行的数据源): 完成拍要写的向量号与整条 128bit 值。
   * LVB 的向量号在 rs2 字段 (mv_n), 其余在 rd[4:0] (vd_n); 写值即 res_vec。
   * 纯可见性输出, 不进任何时序路径。 */
  output wire [4:0]   o_vd,
  output wire [127:0] o_vres,
  output wire [31:0]  o_vcfg_nxt,
  // ---- EPV profile: 架构 CSR 0x7C1..0x7C7 的只读事件计数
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

  // ------------------------------------------------------------ 向量寄存器堆
  reg [127:0] vrf [0:NV-1];
  wire [4:0]   vd_n  = i_rd;
  wire [4:0]   vs1_n = i_rs1f;
  wire [4:0]   vs2_n = i_rs2f;
  wire [127:0] s1    = vrf[vs1_n];
  wire [127:0] s2    = vrf[vs2_n];
  wire [127:0] sdst  = vrf[vd_n];
  assign o_v0 = vrf[0];

  // ------------------------------------------------------------ 解码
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
  /* 向量号字段的非法判定。三条规矩, 逐字段写清, 不用条件运算符:
   *   [11:7] 是向量号  <=> 除 XMV / CFGR / VDOT8 之外的所有 EPV 指令
   *                      (那三条的 [11:7] 是真正的 GPR 目的寄存器, 允许 0..31)
   *   [24:20] 是向量号 <=> LVB/SVB/XMV 或用到 vs2 的计算类
   *   [19:15] 是向量号 <=> 用到 vs1 的计算类 (CUSTOM0 的 rs1 是 GPR 基址/源)
   * 2026-12-06: 向量寄存器由 18 扩到 20 (v0..v19), 采样完整 [4:0] 五位;
   * 逐字段用 >= 20 判非法，绝不截成低 4 位；v0..v18 旧编码逐位不变。 */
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
  /* SVB 刻意编成 I 型: 源向量号占 [11:7] 而不是 S 型的 [24:20]。
   * 原因是本机 binutils 不支持 ".insn s"/".insn ss" (实测报
   * "illegal operands ... extension `f' required"), 而 ".insn i" 可用;
   * I 型还顺带保住了 12 位偏移量。软件侧 epv32_hw.h 的 epv_svb() 与此一致,
   * 由 tools/check_encoding_consistency.py 汇编-反汇编逐位核对。 */
  /* LVB/SVB 现在是 R 型: 向量号在 [24:20] (rs2 字段), 基址就是 rs1, 不带
   * 立即数。改用 R 型的原因: 本机 GAS 对 ".insn i" 的 simm12 操作数会填进
   * 别的东西 (实测 epv_lvb(0,0,bs) 编出 0x0004800b, imm=72 而不是 0),
   * 而 ".insn r" 的六个字段逐位核对正确。 */
  reg          mrun;
  wire [4:0]   mv_n    = i_rs2f;
  wire [127:0] svb_src = vrf[mv_n];
  wire         mem_start_raw = i_valid && is_mem && !o_illegal && !mrun;
  wire         mem_ph = i_valid && !o_illegal && !i_trap_block && is_mem &&
                         (mrun || i_mem_allow);
  assign o_mem_start = mem_start_raw;

  // ------------------------------------------------------------ vcfg 字段
  wire        v_s_sat = (o_vcfg[7:0] > 8'd31);
  wire [4:0]  v_s     = v_s_sat ? 5'd31 : o_vcfg[4:0];
  wire        v_rnd   = o_vcfg[16];
  wire        v_sat   = o_vcfg[17];
  wire signed [7:0] v_rb = o_vcfg[15:8];

  // ------------------------------------------------------------ 饱和函数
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

  // ------------------------------------------------------------ int8 逐 lane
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

  // ------------------------------------------------------------ 串行计算状态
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

  // ------------------------------------------------------------ 可参数化乘法器
  /* LUT 档显式生成部分积，不用 "*"：
   *   8bit  : 逐位 AND 部分积 -> 16bit 无符号和 -> 符号幅值修正；
   *   32bit : 每行是一个 (a << i) 部分积 -> 64bit 无符号和 -> 符号修正。
   * -128/-2^31 的幅值在无符号域仍可表示，角例不丢最高位。 */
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

  // ------------------------------------------------------------ 16 路 8x8 乘积
  /* S4/L4 只物化 4 个乘法器；dot_base 随串行拍推进，16 lane 分四批归约。 */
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

  /* lane 利用率口径: 乘积非零才算有效 lane。零 padding/零权重因此计入填充，
   * 而不是把“读过 16 lane”冒充“做了 16 个有效 MAC”。S4/L4 每个串行批
   * 累加 DOT_LANES 个物理 lane，一个 16-lane 指令累计仍是 16。 */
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

  // ------------------------------------------------------------ VDOT8 归约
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

  // ------------------------------------------------------------ VMAC4
  // vd.w[j] = vd.w[j] + sum_{m=0..3} vs1.b[4j+m] * vs2.b[4j+m]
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

  // ------------------------------------------------------------ VDOT2T
  wire [127:0] dot2t;
  epv32_tmac u_tmac (.i_act(s1), .i_tern(s2), .i_acc(sdst), .o_acc(dot2t));

  // ------------------------------------------------------------ VSRA4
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

  // ------------------------------------------------------------ VREQ4
  //  t = (acc * M + 2^30) >>> 31;   r = (t + rnd) >>> S;   o = sat8(r + RB)
  /* S4/L4 只物化 1 个 32bit 乘法器，四组通道分四拍完成；vcfg 与算术式不变。 */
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
      /* (prd + 2^30) >>> 31 == (prd >>> 31) + prd[30]。
       * 先做 33 位增量再符号扩展，去掉 64bit 前置加法，不改变舍入语义。 */
      wire signed [32:0] hi33 = prd[63:31] + {32'b0, prd[30]};
      wire signed [63:0] hi   = {{31{hi33[32]}}, hi33};
      wire signed [63:0] rnd = (v_rnd && (v_s != 5'd0)) ? (64'sd1 << (v_s - 5'd1))
                                                        : 64'sd0;
      wire signed [63:0] sh  = (hi + rnd) >>> v_s;
      /* RB 是有符号 int8 零点偏置, 必须**符号**扩展: 原先拼成 {55'b0,v_rb}
       * 即零扩展, RB=-1 会变成 +255。自测此前只覆盖正 RB, 抓不到。 */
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

  // ------------------------------------------------------------ MVX / 搬运拼接
  wire [127:0] r_mvx = {4{i_gpr1}};

  reg  [1:0]   wc;
  reg  [127:0] macc;
  /* 立即数必须按 I 型语义符号扩展: 零扩展会让负偏移 (如 lw 的 -10) 算成
   * rs1+4086, 静默读到别处去。 */
  /* 基址同样需要快照: LVB/SVB 的 4 次总线访问跨多拍, 而这期间 rs1 的前递源
   * 会排空。start_addr 打上一次, 整段搬运用它。 */
  reg  [31:0]  base_q;
  reg         base_valid;
  // Ignore later forwarding values while the synchronous address check runs.
  wire         addr_start = mem_start_raw && !base_valid;
  wire [31:0]  base       = (mrun || base_valid) ? base_q : i_gpr1;
  wire         granted  = mem_ph && i_mem_grant;
  /* MEM_SYNC 档: 「上一 granted 拍要的字」本拍才在线上。消费窗必须再用 mrun
   * 门一道: 两条搬运指令背靠背时, 上一条完成拍的地址重发 (wc 停在 3 继续呈现)
   * 会把 granted 拖进下一条的第一个 EX 拍 —— 不加门控, 残影会被当成下一条的
   * 首字, mem_fin 还会在它进 EX 的当拍误触发。 */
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
  // Research-only transparent LVB buffer.  The first request cycle is after
  // the core's normal address/PMP precheck, so a hit cannot bypass a fault.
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
    // Any vector store may reload model data.  Invalidating all 36 entries is
    // conservative and keeps ordinary SVB semantics unchanged.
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
  /* wc 是「第几个字」(0..3), 地址偏移要乘 4: 之前写成 base + wc,
   * 于是四次访问落在 base..base+3 同一个字内 (且 1/2/3 是非对齐地址),
   * 而 RAM 按 addr[..:2] 索引 -> 四次都读到同一个字。
   * 实测: LVB -> SVB 逐字节回环拿不到源数据。 */
  assign o_mem_addr  = base + {28'b0, wc, 2'b00};
  assign o_mem_we    = c0_svb && mem_ph;
  assign o_mem_wdata = svb_src[{wc, 5'b0} +: 32];

  // ------------------------------------------------------------ 结果选择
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
                : c0_xmv  ? s2[31:0]      /* XMV 的向量号在 [24:20] => s2, 不是 s1 */
                : c0_cfgr ? o_vcfg
                :           32'h0;
  assign o_xwr  = o_done && (c1_dot | c0_xmv | c0_cfgr);

  assign o_done = is_mem ? mem_fin : (active && (!calc_op || calc_last));
  /* Illegal EPV encodings must reach the core's precise trap in EX.  Leaving
   * o_busy asserted here freezes the pipeline forever because active is false. */
  assign o_busy = i_valid && !o_illegal && !o_done;
  assign o_vrf_wr = o_done && vec_wr && !i_trap_block;
  assign o_vcfg_wr = o_done && c0_cfg && !i_trap_block;
  assign o_vd   = c0_lvb ? mv_n : vd_n;
  assign o_vres = res_vec;
  /* 完成拍 E 行要的 vcfg = 「本条指令之后的 vcfg」: CFG 写入是寄存器,
   * o_vcfg 要下一拍才见新值, 所以这里给写入值的组合直通, 与
   * tb/golden/epv_iss.py 的 sr.vcfg (指令后值) 同拍同源。 */
  assign o_vcfg_nxt = o_vcfg_wr ? (i_gpr1 & 32'h0003_FFFF) : o_vcfg;

`ifdef FORMAL
  assign formal_s1 = s1;
  assign formal_s2 = s2;
  assign formal_sdst = sdst;
  assign formal_res = res_vec;
  assign formal_dot = dot_result;
`endif

  // ------------------------------------------------------------ 时序部分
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
      /* 串行计算只在完成拍清状态；非完成拍把本批部分和/部分向量累加值
       * 打一拍。A16 的 DOT_STEPS=REQ_STEPS=1，整段在综合时退化为单拍。 */
      if (!calc_op || calc_last) begin
        calc_run <= 1'b0; calc_cnt <= 5'd0;
      end else if (calc_start || calc_run) begin
        calc_run <= 1'b1;
        calc_cnt <= calc_cnt + 5'd1;
        if (c1_dot)  dot_acc <= dot_result;
        if (c1_mac4) mac_acc <= r_mac4;
        if (c1_req4) req_acc <= calc_start ? r_req4 : req_result;
      end
      /* 地址快照单独一条 if。之前把它塞进了搬运链的 if/else if 里, 结果
       * else if (granted) 挂到了 if (addr_start) 上 —— 第 1 拍的传输整拍被
       * 跳过, LVB -> SVB 回环读回全 0 (实测 epv_bisect 的 A 段)。 */
      if (addr_start)            base_q <= i_gpr1;
      if (mem_fin || (!mem_ph && !mem_start_raw)) base_valid <= 1'b0;
      else if (addr_start)      base_valid <= 1'b1;

      /* 每条搬运指令的状态必须在「本条完成拍」清空, 不能等「下一拍没有搬运指令」。
       * 原写法在两条搬运指令紧邻时永不触发: LVB 完成拍的下一拍 SVB 已经进了 EX,
       * mem_ph 全程为 1 -> mrun 保持 1 -> addr_start 不再触发 -> SVB 沿用 LVB 的
       * base_q 与 wc=3, 只写一个字且写错地址 (实测 epv_bisect 的 dst 全 0,
       * 而波形里 LVB 自己拼出的 0xAFAEADAC_A7A6A5A4_A3A2A1A0 是正确的)。 */
      if (mem_fin || !mem_ph) begin
        wc <= 2'd0; macc <= 128'h0; mrun <= 1'b0;
      end else begin
        if (!mrun)       mrun <= 1'b1;
        if (granted) begin
          if (wc != 2'd3) wc <= wc + 2'd1;
        end
        /* 完成拍走上面的清空支, macc 寄存器不吃末字 —— 向量写回用的
         * res_vec = macc_nxt 已经把末字并进去了 (异步档同一形状)。 */
        if (word_av && c0_lvb) macc <= macc_nxt;
      end
      /* LVB 完成拍直接写专用拼接链路, 不穿过 12 路 res_vec 结果选择器。
       * 其它向量指令仍共用 res_vec; 两条路径的写使能都由 o_vrf_wr 决定。 */
      if (o_vrf_wr && c0_lvb)     vrf[mv_n] <= wbuf_hit ? wbuf_data : macc_nxt;
      else if (o_vrf_wr)          vrf[(c0_lvb ? mv_n : vd_n)] <= res_vec;
      if (o_vcfg_wr)              o_vcfg    <= i_gpr1 & 32'h0003_FFFF;
    end
  end

  /* i_gpr2 由核侧的前递结果 fwd2 驱动, 当前不参与任何架构可见输出。
   * 「不参与」不是注释而是被实测过的一条性质: tb/epv_unit.cpp 的 GPR2 反事实臂
   * 把该端口换成全 1 激励, 17 条指令的输出逐位不变 (归档 results/epv_unit/)。
   * 所以它不是悬空端口, 而是一个已证明惰性的预留接口 —— 保留它比删掉它便宜:
   * 删要动核侧连线, 而 fwd2 本来就已经算好了。
   * 本行也放在 `ifdef 之外: _unused_ok 那一份吃掉的是 lint, 与断言臂无关。 */
  wire _unused_ok = &{1'b0, i_gpr2, 1'b0};

`ifdef EPV_ASSERTIONS
  `include "epv32_assert_epv.vh"
`endif

endmodule
