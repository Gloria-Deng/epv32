`timescale 1ns / 1ps

module pynq_conv2_profile;
  reg clk = 0, axi_reset_n = 0;
  reg [31:0] host_control = 0, host_input_data = 0;
  reg [11:0] host_input_addr = 0;
  reg host_input_enable = 0;
  reg [3:0] host_input_we = 0;
  wire [31:0] host_input_read;
  reg [31:0] image [0:107];
  reg [31:0] value;
  integer word;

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
  integer weight_words = 0, other_words = 0;
  reg [31:0] act_start, act_end, multiplier_start, multiplier_end;
  integer activation_reads = 0, scalar_other_reads = 0, multiplier_words = 0;
  integer mac_stall = 0, load_stall = 0;
  integer count_start_words = 0, count_start_mac = 0, count_start_stall = 0;
  integer count_end_words = 0, count_end_mac = 0, count_end_stall = 0;
  reg inside_conv = 0, saw_conv = 0;
  wire [31:0] active_pc = dut.u_core.idex_pc;
  wire [31:0] opcode = dut.u_core.idex_inst;
  wire vector_load = opcode[6:0] == 7'h0b && opcode[14:12] == 3'd0;
  wire vector_mac = opcode[6:0] == 7'h2b && opcode[31:25] == 7'd2;
  wire active = dut.u_core.idex_valid && active_pc >= entry && active_pc < limit_pc;
  wire [31:0] load_base = dut.u_core.G_EPV.u_epv.base_q;
  wire using_weight = load_base >= weight_start && load_base < weight_stop;
  always @(posedge clk) begin
    if (active) begin
      if (dut.u_core.ex_commit && dut.u_core.idex_mem_read) begin
        if (dut.u_core.mem_addr >= act_start && dut.u_core.mem_addr < act_end)
          activation_reads <= activation_reads + 1;
        else scalar_other_reads <= scalar_other_reads + 1;
      end
      if (!saw_conv) begin
        count_start_words <= dut.u_core.epv_prof_mem_words;
        count_start_mac <= dut.u_core.epv_prof_mac_ops;
        count_start_stall <= dut.u_core.epv_prof_stall_cycles;
      end
      inside_conv <= 1;
      saw_conv <= 1;
      if (dut.u_core.G_EPV.u_epv.word_av && vector_load) begin
        if (using_weight) weight_words <= weight_words + 1;
        else begin
          other_words <= other_words + 1;
          if (load_base >= multiplier_start && load_base < multiplier_end)
            multiplier_words <= multiplier_words + 1;
        end
      end
      if (dut.u_core.epv_busy && !dut.u_core.epv_mem_fault) begin
        if (vector_load) load_stall <= load_stall + 1;
        if (vector_mac) mac_stall <= mac_stall + 1;
      end
    end else if (inside_conv && dut.u_core.idex_valid) begin
      inside_conv <= 0;
      // Branches within the function can leave invalid slots, but the first
      // valid instruction outside the function is the return to its caller.
      count_end_words <= dut.u_core.epv_prof_mem_words;
      count_end_mac <= dut.u_core.epv_prof_mac_ops;
      count_end_stall <= dut.u_core.epv_prof_stall_cycles;
    end
  end
  initial begin
    if (!$value$plusargs("entry=%h", entry) || !$value$plusargs("end=%h", limit_pc) ||
        !$value$plusargs("weights=%h", weight_start) || !$value$plusargs("weights_end=%h", weight_stop))
      $fatal(1, "Provide conv2 and weight address ranges from the linked firmware");
    if (!$value$plusargs("activations=%h", act_start) || !$value$plusargs("activations_end=%h", act_end) ||
        !$value$plusargs("multipliers=%h", multiplier_start) || !$value$plusargs("multipliers_end=%h", multiplier_end))
      $fatal(1, "Provide activation and requantization multiplier address ranges");
    $readmemh("../image12.mem", image);
    repeat (3) @(negedge clk);
    axi_reset_n = 1;
    for (word = 0; word < 108; word = word + 1)
      write_word(4*word, image[word]);
    host_control = 32'h801f0000;
    write_word(12'h200, 32'd1);
    repeat (130000) @(negedge clk);
    read_word(12'h204, value);
    if (value !== 1 || !saw_conv)
      $fatal(1, "Inference did not finish");
    read_word(12'h20c, value);
    $display("Conv2 cycles=%0d weight_words=%0d other_words=%0d vector_words=%0d VMAC4=%0d vector_busy=%0d LVB_busy=%0d VMAC4_busy=%0d",
             value, weight_words, other_words, count_end_words-count_start_words,
             count_end_mac-count_start_mac, count_end_stall-count_start_stall, load_stall, mac_stall);
    $display("conv2 activation_reads=%0d scalar_other_reads=%0d multiplier_words=%0d",
             activation_reads, scalar_other_reads, multiplier_words);
    $finish;
  end
endmodule


