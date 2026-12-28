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
  reg [31:0] stack_start, stack_limit;
  reg [31:0] frame_start, frame_end;
  wire [31:0] active_pc = dut.u_core.idex_pc;
  wire active = dut.u_core.idex_valid && active_pc >= entry && active_pc < limit_pc;
  wire vector_load = dut.u_core.idex_inst[6:0] == 7'h0b && dut.u_core.idex_inst[14:12] == 3'd0;
  integer weight_words = 0, weight_events = 0;
  integer active_cycles = 0, stall_cycles = 0, commit_cycles = 0;
  integer prepack_cycles = 0, weight_cycles = 0, parm_cycles = 0, scalar_cycles = 0;
  integer vmac_cycles = 0, writeback_cycles = 0, other_cycles = 0;
  integer prepack_stalls = 0, weight_stalls = 0, parm_stalls = 0, scalar_stalls = 0;
  integer vmac_stalls = 0, writeback_stalls = 0, other_stalls = 0;
  integer prepack_inst = 0, weight_inst = 0, parm_inst = 0, scalar_inst = 0;
  integer vmac_inst = 0, writeback_inst = 0, other_inst = 0;
  integer weight_issues = 0, bias_issues = 0, multiplier_issues = 0, vmac_issues = 0;
  integer input_lw = 0, packed_lw = 0, output_sw = 0, stack_sw = 0, lvb_issues = 0, svb_issues = 0;
   integer all_scalar_loads = 0, all_scalar_stores = 0, other_loads = 0;
  reg [31:0] prepack_limit;
  wire [31:0] load_base = dut.u_core.G_EPV.u_epv.base_q;
  wire using_weight = load_base >= weight_start && load_base < weight_stop;
  wire using_bias = load_base >= bias_start && load_base < bias_end;
  wire using_multiplier = load_base >= multiplier_start && load_base < multiplier_end;
  wire [31:0] scalar_addr = dut.u_core.mem_addr;
  wire is_scalar_load = dut.u_core.idex_inst[6:0] == 7'h03; wire is_scalar_store = dut.u_core.idex_inst[6:0] == 7'h23; wire scalar_input = is_scalar_load &&
      ((scalar_addr >= stack_start && scalar_addr < stack_limit) ||
       (scalar_addr >= frame_start && scalar_addr < frame_end));
  wire scalar_output = is_scalar_store && dut.u_core.idex_f3 == 3'd2 &&
       scalar_addr >= act_start && scalar_addr < act_end;
  wire is_lvb = dut.u_core.idex_inst[6:0] == 7'h0b && dut.u_core.idex_inst[14:12] == 3'd0;
  wire is_svb = dut.u_core.idex_inst[6:0] == 7'h0b && dut.u_core.idex_inst[14:12] == 3'd1;
  wire is_vmac4s = dut.u_core.idex_inst[6:0] == 7'h2b && dut.u_core.idex_inst[31:25] == 7'd13;
  wire is_requant = dut.u_core.idex_inst[6:0] == 7'h2b &&
       (dut.u_core.idex_inst[31:25] == 7'd4 || dut.u_core.idex_inst[31:25] == 7'd14);
  wire is_relu = dut.u_core.idex_inst[6:0] == 7'h2b && dut.u_core.idex_inst[31:25] == 7'd6;
  wire is_xmv = is_lvb && dut.u_core.idex_inst[14:12] == 3'd3;
  reg [2:0] category;
  wire [1:0] wc_now = dut.u_core.G_EPV.u_epv.G_MEMLAG.wc_d;
  always @(posedge clk) begin
    if (active) begin
      active_cycles <= active_cycles + 1;
      if (dut.u_core.ex_stall) stall_cycles <= stall_cycles + 1;
      if (dut.u_core.ex_commit) commit_cycles <= commit_cycles + 1;
      if (scalar_input) category = 3;
      else if (active_pc < prepack_limit) category = 0;
      else if (is_lvb && using_weight) category = 1;
      else if (is_lvb && (using_bias || using_multiplier)) category = 2;
      else if (is_vmac4s) category = 4;
      else if (is_requant || is_relu || is_xmv || scalar_output || is_svb) category = 5;
      else category = 6;
      case (category)
        0: begin prepack_cycles <= prepack_cycles + 1; if (dut.u_core.ex_stall) prepack_stalls <= prepack_stalls + 1; if (dut.u_core.ex_commit) prepack_inst <= prepack_inst + 1; end
        1: begin weight_cycles <= weight_cycles + 1; if (dut.u_core.ex_stall) weight_stalls <= weight_stalls + 1; if (dut.u_core.ex_commit) weight_inst <= weight_inst + 1; end
        2: begin parm_cycles <= parm_cycles + 1; if (dut.u_core.ex_stall) parm_stalls <= parm_stalls + 1; if (dut.u_core.ex_commit) parm_inst <= parm_inst + 1; end
        3: begin scalar_cycles <= scalar_cycles + 1; if (dut.u_core.ex_stall) scalar_stalls <= scalar_stalls + 1; if (dut.u_core.ex_commit) scalar_inst <= scalar_inst + 1; end
        4: begin vmac_cycles <= vmac_cycles + 1; if (dut.u_core.ex_stall) vmac_stalls <= vmac_stalls + 1; if (dut.u_core.ex_commit) vmac_inst <= vmac_inst + 1; end
        5: begin writeback_cycles <= writeback_cycles + 1; if (dut.u_core.ex_stall) writeback_stalls <= writeback_stalls + 1; if (dut.u_core.ex_commit) writeback_inst <= writeback_inst + 1; end
        6: begin other_cycles <= other_cycles + 1; if (dut.u_core.ex_stall) other_stalls <= other_stalls + 1; if (dut.u_core.ex_commit) other_inst <= other_inst + 1; end
      endcase
      if (dut.u_core.ex_commit) begin
        if (is_lvb) begin
          lvb_issues <= lvb_issues + 1;
          if (using_weight) weight_issues <= weight_issues + 1;
          if (using_bias) bias_issues <= bias_issues + 1;
          if (using_multiplier) multiplier_issues <= multiplier_issues + 1;
        end
        if (is_svb) svb_issues <= svb_issues + 1;
        if (is_vmac4s) vmac_issues <= vmac_issues + 1;
        if (1'b0) begin
          if (1'b0) input_lw <= input_lw + 1;
          else packed_lw <= packed_lw + 1;
        end
        if (1'b0) output_sw <= output_sw + 1;
         if (1'b0) stack_sw <= stack_sw + 1;
      end
    end
    if (active && dut.u_core.ex_commit) begin
      if (dut.u_core.idex_mem_read) begin
        all_scalar_loads <= all_scalar_loads + 1;
        if (scalar_addr >= stack_start && scalar_addr < stack_limit) input_lw <= input_lw + 1;
        else if (scalar_addr >= frame_start && scalar_addr < frame_end) packed_lw <= packed_lw + 1;
        else other_loads <= other_loads + 1;
      end
      if (dut.u_core.idex_mem_write) begin
        all_scalar_stores <= all_scalar_stores + 1;
        if (scalar_addr >= act_start && scalar_addr < act_end) output_sw <= output_sw + 1;
        else if (scalar_addr >= frame_start && scalar_addr < frame_end) stack_sw <= stack_sw + 1;
      end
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
        !$value$plusargs("bias=%h", bias_start) || !$value$plusargs("bias_end=%h", bias_end) ||
        !$value$plusargs("input_start=%h", stack_start) || !$value$plusargs("input_end=%h", stack_limit) ||
        !$value$plusargs("frame_start=%h", frame_start) || !$value$plusargs("frame_end=%h", frame_end) ||
        !$value$plusargs("prepack_end=%h", prepack_limit))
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
        $write(" weight_words=%0d weight_events=%0d active_cycles=%0d stall_cycles=%0d commit_cycles=%0d\n", weight_words, weight_events, active_cycles, stall_cycles, commit_cycles);
        $write("CATEGORIES prepack=%0d,%0d,%0d weight=%0d,%0d,%0d parm=%0d,%0d,%0d scalar=%0d,%0d,%0d vmac=%0d,%0d,%0d writeback=%0d,%0d,%0d other=%0d,%0d,%0d\n", prepack_inst,prepack_stalls,prepack_cycles, weight_inst,weight_stalls,weight_cycles, parm_inst,parm_stalls,parm_cycles, scalar_inst,scalar_stalls,scalar_cycles, vmac_inst,vmac_stalls,vmac_cycles, writeback_inst,writeback_stalls,writeback_cycles, other_inst,other_stalls,other_cycles);
        $write("ISSUES lvb=%0d svb=%0d weight=%0d bias=%0d multiplier=%0d vmac4s=%0d input_lw=%0d packed_lw=%0d output_sw=%0d stack_sw=%0d all_scalar_loads=%0d all_scalar_stores=%0d other_loads=%0d\n", lvb_issues,svb_issues,weight_issues,bias_issues,multiplier_issues,vmac_issues,input_lw,packed_lw,output_sw,stack_sw,all_scalar_loads,all_scalar_stores,other_loads);
        $finish;
      end
    end
    $display("TIMEOUT tag_out never published");
    $finish;
  end
endmodule
