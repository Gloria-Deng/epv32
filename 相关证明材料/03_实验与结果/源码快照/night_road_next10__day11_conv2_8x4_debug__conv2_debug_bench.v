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
  integer word, i, rawfd, svbfd;
  reg [1023:0] raw_path, svb_path;
  reg [31:0] spill_pc, vmac_pc;
  reg spill_captured = 0, vmac_pending = 0;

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
  integer weight_words = 0, weight_events = 0;
  integer active_cycles = 0, stall_cycles = 0, commit_cycles = 0;
  integer cat_cycles[0:5], cat_stalls[0:5], cat_inst[0:5];
  integer weight_issues = 0, bias_issues = 0, multiplier_issues = 0, vmac_issues = 0;
  integer bias_words = 0, multiplier_words = 0;
  integer input_lw = 0, stack_lw = 0, output_sw = 0, stack_sw = 0;
  integer other_loads = 0, other_stores = 0, all_loads = 0, all_stores = 0;
  integer active_index = 0, clock_cycle = 0, cat, fd, frame_bytes;
  reg last_active = 0;
  reg [1023:0] event_path;
  reg [31:0] stack_start, stack_end, bias_start, bias_end, output_start, output_end;
  reg [31:0] scalar_addr;
  reg [31:0] l1_start, l2_start, pool_start, score_start, debug_ptr_addr;

  wire [31:0] active_pc = dut.u_core.idex_pc;
  wire active = dut.u_core.idex_valid && active_pc >= entry && active_pc < limit_pc;
  wire vector_load = dut.u_core.idex_inst[6:0] == 7'h0b && dut.u_core.idex_inst[14:12] == 3'd0;
  wire using_bias = class_base >= bias_start && class_base < bias_end;
  wire using_multiplier = class_base >= multiplier_start && class_base < multiplier_end;
  wire is_scalar_load = dut.u_core.idex_inst[6:0] == 7'h03;
  wire is_scalar_store = dut.u_core.idex_inst[6:0] == 7'h23;
  wire scalar_input = is_scalar_load && scalar_addr >= act_start && scalar_addr < act_end;
  wire scalar_output = is_scalar_store && scalar_addr >= output_start && scalar_addr < output_end;
  wire is_lvb = vector_load;
  wire is_svb = dut.u_core.idex_inst[6:0] == 7'h0b && dut.u_core.idex_inst[14:12] == 3'd1;
  wire is_vmac4s = dut.u_core.idex_inst[6:0] == 7'h2b && dut.u_core.idex_inst[31:25] == 7'd13;
  wire is_requant = dut.u_core.idex_inst[6:0] == 7'h2b &&
      (dut.u_core.idex_inst[31:25] == 7'd4 || dut.u_core.idex_inst[31:25] == 7'd14);
  wire is_relu = dut.u_core.idex_inst[6:0] == 7'h2b && dut.u_core.idex_inst[31:25] == 7'd6;
  wire is_xmv = is_lvb && dut.u_core.idex_inst[14:12] == 3'd3;
  initial begin
    for (cat = 0; cat < 6; cat = cat + 1) begin cat_cycles[cat] = 0; cat_stalls[cat] = 0; cat_inst[cat] = 0; end
  end
  wire [31:0] load_base = dut.u_core.G_EPV.u_epv.base_q;
  wire [31:0] class_base = (dut.u_core.G_EPV.u_epv.mrun || dut.u_core.G_EPV.u_epv.base_valid) ? load_base : dut.u_core.G_EPV.u_epv.i_gpr1;
  wire using_weight = class_base >= weight_start && class_base < weight_stop;
  assign scalar_addr = dut.u_core.mem_addr;
  wire [1:0] wc_now = dut.u_core.G_EPV.u_epv.G_MEMLAG.wc_d;
  always @(posedge clk) begin
    clock_cycle <= clock_cycle + 1;
    if (active) begin
      if (!last_active) active_index <= 0;
      else active_index <= active_index + 1;
      last_active <= 1;
      active_cycles <= active_cycles + 1;
      if (dut.u_core.ex_stall) stall_cycles <= stall_cycles + 1;
      if (dut.u_core.ex_commit) commit_cycles <= commit_cycles + 1;
      if (is_lvb && using_weight) cat = 0;
      else if (is_lvb && (using_bias || using_multiplier)) cat = 1;
      else if (scalar_input) cat = 2;
      else if (is_vmac4s) cat = 3;
      else if (is_requant || is_relu || is_xmv || scalar_output || is_svb) cat = 4;
      else cat = 5;
      cat_cycles[cat] <= cat_cycles[cat] + 1;
      if (dut.u_core.ex_stall) cat_stalls[cat] <= cat_stalls[cat] + 1;
      if (dut.u_core.ex_commit) cat_inst[cat] <= cat_inst[cat] + 1;
      $fdisplay(fd, "%0d,%0d,%08x,%08x,%0d,%0d,%0d,%08x,%08x", active_index, clock_cycle,
                active_pc, dut.u_core.idex_inst, cat, dut.u_core.ex_stall, dut.u_core.ex_commit,
                scalar_addr, class_base);
      if (dut.u_core.ex_commit) begin
        if (is_lvb) begin
          if (using_weight) weight_issues <= weight_issues + 1;
          if (using_bias) bias_issues <= bias_issues + 1;
          if (using_multiplier) multiplier_issues <= multiplier_issues + 1;
        end
        if (is_vmac4s) vmac_issues <= vmac_issues + 1;
        if (is_scalar_load) begin
          all_loads <= all_loads + 1;
          if (scalar_input) input_lw <= input_lw + 1;
          else if (scalar_addr >= stack_start && scalar_addr < stack_end) stack_lw <= stack_lw + 1;
          else other_loads <= other_loads + 1;
        end
        if (is_scalar_store) begin
          all_stores <= all_stores + 1;
          if (scalar_output) output_sw <= output_sw + 1;
          else if (scalar_addr >= stack_start && scalar_addr < stack_end) stack_sw <= stack_sw + 1;
          else other_stores <= other_stores + 1;
        end
      end
    end else last_active <= 0;
    if (active && dut.u_core.G_EPV.u_epv.word_av && vector_load) begin
      if (using_weight) weight_words <= weight_words + 1;
      if (using_bias) bias_words <= bias_words + 1;
      if (using_multiplier) multiplier_words <= multiplier_words + 1;
    end
    if (active && dut.u_core.G_EPV.u_epv.word_av && vector_load && using_weight) begin
      weight_words <= weight_words + 1;
      if (wc_now == 2'd0) weight_events <= weight_events + 1;
    end
  end

  function [31:0] ram_word(input [31:0] address);
    begin
      if (address[15]) ram_word = dut.u_ram_hi.mem[(address - 32'h80008000) >> 2];
      else ram_word = dut.u_ram_lo.mem[(address - 32'h80000000) >> 2];
    end
  endfunction

  task dump_range(input [31:0] first, input [31:0] last);
    integer address;
    begin
      for (address = first; address < last; address = address + 4)
        $fdisplay(rawfd, "%08x %08x", address, ram_word(address));
    end
  endtask

  always @(posedge clk) begin
    if (vmac_pending) begin
      $fdisplay(svbfd, "A,%0d,%032h", active_index, dut.u_core.G_EPV.u_epv.vrf[15]);
      vmac_pending = 0;
    end
    if (active && dut.u_core.G_EPV.u_epv.c0_svb && dut.u_core.G_EPV.u_epv.o_done)
      $fdisplay(svbfd, "%0d,%08x,%08x,%032h", active_index, active_pc,
                dut.u_core.G_EPV.u_epv.o_mem_addr - 12, dut.u_core.G_EPV.u_epv.svb_src);
    if (active && dut.u_core.G_EPV.u_epv.o_mem_we)
      $fdisplay(svbfd, "W,%0d,%08x,%08x,%08x", active_index, active_pc,
                dut.u_core.G_EPV.u_epv.o_mem_addr, dut.u_core.G_EPV.u_epv.o_mem_wdata);
    if (dut.u_ram_hi.write_enable && dut.u_ram_hi.data_address >= 13'h0f48 && dut.u_ram_hi.data_address <= 13'h0f4f)
      $fdisplay(svbfd, "R,%0d,%08x,%08x,%08x", active_index, active_pc,
                32'h8000bd20 + {17'b0, dut.u_ram_hi.data_address - 13'h0f48, 2'b00},
                dut.u_ram_hi.data_in);
    if (active && dut.u_core.G_EPV.u_epv.c0_lvb && dut.u_core.G_EPV.u_epv.o_done) begin
      $fdisplay(svbfd, "L,%0d,%08x,%08x,%032h", active_index, active_pc,
                dut.u_core.G_EPV.u_epv.o_mem_addr - 12, dut.u_core.G_EPV.u_epv.macc_nxt);
      if (dut.u_core.G_EPV.u_epv.o_mem_addr - 12 == 32'h8000bd20)
        $fdisplay(svbfd, "D,%0d,%08x,%08x,%08x,%08x", active_index, active_pc,
                  dut.u_ram_hi.mem[13'h0f48], dut.u_ram_hi.mem[13'h0f49],
                  dut.u_ram_hi.mem[13'h0f4a], dut.u_ram_hi.mem[13'h0f4b]);
    end
    if (vmac_pc != 0 && active && active_pc == vmac_pc && dut.u_core.G_EPV.u_epv.o_done)
      $fdisplay(svbfd, "M,%0d,%08x,%032h,%032h", active_index, active_pc,
                dut.u_core.G_EPV.u_epv.vrf[15], dut.u_core.G_EPV.u_epv.res_vec);
    if (vmac_pc != 0 && active && dut.u_core.G_EPV.u_epv.c1_mac4 && dut.u_core.G_EPV.u_epv.o_done &&
        dut.u_core.G_EPV.u_epv.vd_n == 15) begin
      $fdisplay(svbfd, "V,%0d,%08x,%08x,%032h,%032h,%032h", active_index, active_pc,
                dut.u_core.G_EPV.u_epv.i_gpr1, dut.u_core.G_EPV.u_epv.vrf[15],
                dut.u_core.G_EPV.u_epv.vrf[16], dut.u_core.G_EPV.u_epv.res_vec);
      vmac_pending = 1;
    end
    if (spill_pc != 0 && active && active_pc == spill_pc && !spill_captured) begin
      spill_captured = 1;
      $fdisplay(rawfd, "SPILL %08x", dut.u_core.u_rf.rf[2] + 176);
      for (integer si = 0; si < 64; si = si + 1)
        $fdisplay(rawfd, "%08x %08x", dut.u_core.u_rf.rf[2] + 176 + si * 4,
                  ram_word(dut.u_core.u_rf.rf[2] + 176 + si * 4));
    end
  end

  initial begin
    if (!$value$plusargs("entry=%h", entry) || !$value$plusargs("end=%h", limit_pc) ||
        !$value$plusargs("weights=%h", weight_start) || !$value$plusargs("weights_end=%h", weight_stop))
      $fatal(1, "need plusargs");
    if (!$value$plusargs("activations=%h", act_start) || !$value$plusargs("activations_end=%h", act_end) ||
        !$value$plusargs("multipliers=%h", multiplier_start) || !$value$plusargs("multipliers_end=%h", multiplier_end) ||
        !$value$plusargs("bias=%h", bias_start) || !$value$plusargs("bias_end=%h", bias_end) ||
        !$value$plusargs("output=%h", output_start) || !$value$plusargs("output_end=%h", output_end) ||
        !$value$plusargs("stack_start=%h", stack_start) || !$value$plusargs("stack_end=%h", stack_end) ||
        !$value$plusargs("frame_bytes=%d", frame_bytes) || !$value$plusargs("event_csv=%s", event_path))
      $fatal(1, "need plusargs 2");
    if (!$value$plusargs("spill_pc=%h", spill_pc) || !$value$plusargs("vmac_pc=%h", vmac_pc) ||
        !$value$plusargs("raw_csv=%s", raw_path) ||
        !$value$plusargs("svb_csv=%s", svb_path) ||
        !$value$plusargs("l1=%h", l1_start) || !$value$plusargs("l2=%h", l2_start) ||
        !$value$plusargs("pool=%h", pool_start) || !$value$plusargs("scores=%h", score_start) ||
        !$value$plusargs("debug_ptr=%h", debug_ptr_addr))
      $fatal(1, "need raw dump plusargs");
    rawfd = $fopen(raw_path, "w");
    if (rawfd == 0) $fatal(1, "cannot open raw CSV");
    svbfd = $fopen(svb_path, "w");
    if (svbfd == 0) $fatal(1, "cannot open SVB CSV");
    $fdisplay(svbfd, "active_index,pc,base,source");
    fd = $fopen(event_path, "w");
    if (fd == 0) $fatal(1, "cannot open event CSV");
    $fdisplay(fd, "active_index,clock_cycle,pc,instruction,category,stall,commit,scalar_addr,lvb_base");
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
        $write("CATEGORIES"); for (cat = 0; cat < 6; cat = cat + 1) $write(" %0d,%0d,%0d", cat_inst[cat],cat_stalls[cat],cat_cycles[cat]); $write("\n");
        $write("ISSUES weight=%0d bias=%0d multiplier=%0d weight_words=%0d bias_words=%0d multiplier_words=%0d vmac4s=%0d input_lw=%0d stack_lw=%0d output_sw=%0d stack_sw=%0d other_loads=%0d other_stores=%0d all_loads=%0d all_stores=%0d\n", weight_issues,bias_issues,multiplier_issues,weight_words,bias_words,multiplier_words,vmac_issues,input_lw,stack_lw,output_sw,stack_sw,other_loads,other_stores,all_loads,all_stores);
        $write("STACK %0d %0d %0d\n", stack_start,stack_end,frame_bytes);
        $fdisplay(rawfd, "L1 %08x", l1_start); dump_range(l1_start, l1_start + 1600);
        $fdisplay(rawfd, "L2 %08x", l2_start); dump_range(l2_start, l2_start + 1024);
        $fdisplay(rawfd, "POOL %08x", pool_start); dump_range(pool_start, pool_start + 128);
        $fdisplay(rawfd, "SCORES %08x", score_start); dump_range(score_start, score_start + 16);
        $fdisplay(rawfd, "ACC %08x", ram_word(debug_ptr_addr));
        dump_range(ram_word(debug_ptr_addr), ram_word(debug_ptr_addr) + 2048);
        $fclose(rawfd);
        $fclose(svbfd);
        $fclose(fd);
        $finish;
      end
    end
    $display("TIMEOUT tag_out never published");
    $finish;
  end
endmodule
