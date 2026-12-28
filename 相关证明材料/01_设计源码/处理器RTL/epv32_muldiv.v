// epv32_muldiv.v -- RV32M 乘除单元：乘法单拍，除法 32 拍移位减法，启动拍锁存操作数。
module epv32_muldiv #(

  parameter MUL_IMPL = "dsp"
)(
  input  wire        clk,
  input  wire        rst_n,
  input  wire        i_valid,
  input  wire [2:0]  i_op,
  input  wire [31:0] i_a,
  input  wire [31:0] i_b,
  output wire [31:0] o_result,
  output wire        o_done,
  output wire        o_busy
);

  localparam M_MUL    = 3'd0, M_MULH  = 3'd1, M_MULHSU = 3'd2, M_MULHU = 3'd3,
             M_DIV    = 3'd4, M_DIVU  = 3'd5, M_REM    = 3'd6, M_REMU  = 3'd7;

  wire is_div_op = (i_op == M_DIV) || (i_op == M_DIVU) ||
                   (i_op == M_REM) || (i_op == M_REMU);
  wire is_rem    = (i_op == M_REM) || (i_op == M_REMU);
  wire is_udiv   = (i_op == M_DIVU) || (i_op == M_REMU);

  function [63:0] mul_uu_lut;
    input [31:0] a;
    input [31:0] b;
    reg [63:0] acc;
    reg [63:0] partial;
    integer bit_i;
    begin
      acc = 64'd0;
      for (bit_i = 0; bit_i < 32; bit_i = bit_i + 1) begin
        partial = {32'b0, a} << bit_i;
        if (b[bit_i]) acc = acc + partial;
      end
      mul_uu_lut = acc;
    end
  endfunction

  wire [63:0] p_uu;
  generate if (MUL_IMPL == "dsp") begin : G_MUL_DSP
    assign p_uu = {32'b0, i_a} * {32'b0, i_b};
  end else begin : G_MUL_LUT
    assign p_uu = mul_uu_lut(i_a, i_b);
  end endgenerate
  wire [31:0] hi_u   = p_uu[63:32];
  wire [31:0] corr_a = i_a[31] ? i_b : 32'h0;
  wire [31:0] corr_b = i_b[31] ? i_a : 32'h0;

  wire [31:0] mul_res =
      (i_op == M_MUL)    ? p_uu[31:0]
    : (i_op == M_MULH)   ? (hi_u - corr_a - corr_b)
    : (i_op == M_MULHU)  ? hi_u
    : (i_op == M_MULHSU) ? (hi_u - corr_a)
    : 32'h0;

  wire [31:0] a_abs_lv = ((!is_udiv) && i_a[31]) ? (~i_a + 32'd1) : i_a;
  wire [31:0] b_abs_lv = ((!is_udiv) && i_b[31]) ? (~i_b + 32'd1) : i_b;
  wire        negq_lv  = (!is_udiv) && (i_a[31] ^ i_b[31]);
  wire        ovf_lv   = (!is_udiv) && (i_a == 32'h8000_0000) && (i_b == 32'hFFFF_FFFF);
  wire        zer_lv   = (i_b == 32'd0);

  reg  [31:0] dvnd_abs;
  reg  [31:0] dvnd_raw;
  reg  [31:0] dvrs_abs;
  reg         rsign_r;
  reg         negq_r;
  reg         zer_r;
  reg         ovf_r;
  reg         is_rem_r;

  reg  [32:0] rem;
  reg  [31:0] quo;
  reg  [5:0]  cnt;
  reg         running;

  wire start = i_valid && is_div_op && !running;
  wire last  = running && (cnt == 6'd31);

  wire [32:0] rem_shift = {rem[31:0], quo[31]};
  wire        do_sub    = (rem_shift >= {1'b0, dvrs_abs});
  wire [32:0] rem_next  = do_sub ? (rem_shift - {1'b0, dvrs_abs}) : rem_shift;
  wire [31:0] quo_next  = {quo[30:0], do_sub};

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      running  <= 1'b0;  rem <= 33'd0;  quo <= 32'd0;  cnt <= 6'd0;
      dvnd_abs <= 32'd0; dvnd_raw <= 32'd0; dvrs_abs <= 32'd0;
      rsign_r  <= 1'b0;  negq_r <= 1'b0;
      zer_r    <= 1'b0;  ovf_r <= 1'b0;  is_rem_r <= 1'b0;
    end else if (start) begin
      dvnd_abs <= a_abs_lv;
      dvnd_raw <= i_a;
      dvrs_abs <= b_abs_lv;
      rsign_r  <= (!is_udiv) && i_a[31];
      negq_r   <= negq_lv;
      zer_r    <= zer_lv;
      ovf_r    <= ovf_lv;
      is_rem_r <= is_rem;
      rem      <= 33'd0;
      quo      <= a_abs_lv;
      cnt      <= 6'd0;
      running  <= 1'b1;
    end else if (running) begin
      rem <= rem_next;
      quo <= quo_next;
      if (cnt == 6'd31) begin running <= 1'b0; cnt <= 6'd0; end
      else                     cnt <= cnt + 6'd1;
    end
  end

  wire [31:0] q_raw = negq_r   ? (~quo_next + 32'd1)        : quo_next;
  wire [31:0] r_raw = rsign_r  ? (~rem_next[31:0] + 32'd1)  : rem_next[31:0];

  wire [31:0] div_final =
      zer_r    ? (is_rem_r ? dvnd_raw : 32'hFFFF_FFFF)
    : ovf_r    ? (is_rem_r ? 32'd0 : 32'h8000_0000)
    : is_rem_r ? r_raw
    :            q_raw;

  assign o_done   = i_valid && (is_div_op ? last : 1'b1);
  assign o_busy   = i_valid && is_div_op && !last;
  assign o_result = is_div_op ? div_final : mul_res;

endmodule
