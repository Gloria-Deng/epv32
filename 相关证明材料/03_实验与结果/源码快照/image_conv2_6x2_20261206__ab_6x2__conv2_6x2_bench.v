`timescale 1ns / 1ps
/* Day-8 A/B bench: run the resident image10 firmware on the widened RTL,
 * wait for the request tag to complete, dump every result word (scores,
 * conv2 cycles) and the traced weight-LVB count. */
module pynq_conv2_profile;
  reg clk = 0, axi_reset_n = 0;
  reg [31:0] host_control = 0, host_input_data = 0;
  reg [11:0] host_input_addr = 0;
  reg host_input_enable = 0;
  reg [3:0] host_input_we = 0;
  wire [31:0] host_input_read;
  reg [31:0] image [0:107];
  reg [31:0] value;
  integer word, i;

  always #5 clk = ~clk;

  epv32_pynq_top #(.HOST_FEATURES(4)) dut (
    .clk(clk), .axi_reset_n(axi_reset_n), .host_control(host_control),
    .host_status(), .led0(), .host_input_enable(host_input_enable),
    .host_input_addr(host_input_addr), .host_input_we(host_input_we),
    .host_input_data(host_input_data), .host_input_read(host_input_read)
  );

  task write_word(input [11:0] address, input [31:0] data);
    begin
      host_input_enable = 1;
      host_input_we = 4'b1111;
      host_input_addr = address;
      host_input_data = data;
      @(negedge clk);
      host_input_enable = 0;
      host_input_we = 0;
    end
  endtask

  task read_word(input [11:0] address, output [31:0] data);
    begin
      host_input_enable = 1;
      host_input_addr = address;
      @(negedge clk);
      data = host_input_read;
      host_input_enable = 0;
    end
  endtask

  reg [31:0] entry, limit_pc, weight_start, weight_stop;
  reg [31:0] act_start, act_end, multiplier_start, multiplier_end;
  reg [31:0] bias_start, bias_end;
  wire [31:0] active_pc = dut.u_core.idex_pc;
  wire active = dut.u_core.idex_valid && active_pc >= entry && active_pc < limit_pc;
  wire vector_load = dut.u_core.idex_inst[6:0] == 7'h0b && dut.u_core.idex_inst[14:12] == 3'd0;
  integer weight_words = 0, weight_events = 0;
  integer weight_lvb_issues = 0, bias_lvb_issues = 0, multiplier_lvb_issues = 0;
  integer scalar_reads = 0, word_reads = 0;
  wire [31:0] load_base = dut.u_core.G_EPV.u_epv.base_q;
  wire using_weight = load_base >= weight_start && load_base < weight_stop;
  wire using_bias = load_base >= bias_start && load_base < bias_end;
  wire using_multiplier = load_base >= multiplier_start && load_base < multiplier_end;
  wire [1:0] wc_now = dut.u_core.G_EPV.u_epv.G_MEMLAG.wc_d;
  always @(posedge clk) begin
    if (active && dut.u_core.idex_inst[6:0] == 7'h0b && dut.u_core.ex_commit && dut.u_core.G_EPV.u_epv.c0_lvb) begin
      if (using_weight) weight_lvb_issues <= weight_lvb_issues + 1;
      if (using_bias) bias_lvb_issues <= bias_lvb_issues + 1;
      if (using_multiplier) multiplier_lvb_issues <= multiplier_lvb_issues + 1;
    end
    if (active && !vector_load && dut.u_core.ex_commit && dut.u_core.idex_mem_read) begin
      scalar_reads <= scalar_reads + 1;
      if (dut.u_core.idex_f3 == 3'd2) word_reads <= word_reads + 1;
    end
    if (active && dut.u_core.G_EPV.u_epv.word_av && vector_load && using_weight) begin
      weight_words <= weight_words + 1;
      if (wc_now == 2'd0) weight_events <= weight_events + 1;
    end
  end

  initial begin
    if (!$value$plusargs("entry=%h", entry) || !$value$plusargs("end=%h", limit_pc) ||
        !$value$plusargs("weights=%h", weight_start) || !$value$plusargs("weights_end=%h", weight_stop))
      $fatal(1, "need plusargs");
    if (!$value$plusargs("activations=%h", act_start) || !$value$plusargs("activations_end=%h", act_end) ||
        !$value$plusargs("multipliers=%h", multiplier_start) || !$value$plusargs("multipliers_end=%h", multiplier_end) ||
        !$value$plusargs("bias=%h", bias_start) || !$value$plusargs("bias_end=%h", bias_end))
      $fatal(1, "need plusargs 2");
    $readmemh("../image12.mem", image);
    repeat (3) @(negedge clk);
    axi_reset_n = 1;
    for (word = 0; word < 108; word = word + 1)
      write_word(4*word, image[word]);
    host_control = 32'h801f0000;
    write_word(12'h200, 32'd1);
    for (i = 0; i < 60000; i = i + 1) begin
      repeat (10) @(negedge clk);
      read_word(12'h204, value);
      if (value !== 32'b0) begin
        $write("RESULTS");
        for (word = 0; word < 6; word = word + 1) begin
          read_word(12'h208 + word * 4, value);
          $write(" %0d", value);
        end
        for (word = 0; word < 8; word = word + 1) begin
          read_word(12'h228 + word * 4, value);
          $write(" %0d", value);
        end
        $write(" weight_words=%0d weight_events=%0d weight_lvb_issues=%0d bias_lvb_issues=%0d multiplier_lvb_issues=%0d scalar_reads=%0d word_reads=%0d\n", weight_words, weight_events, weight_lvb_issues, bias_lvb_issues, multiplier_lvb_issues, scalar_reads, word_reads);
        $finish;
      end
    end
    $display("TIMEOUT tag_out never published");
    $finish;
  end
endmodule
