`timescale 1ns / 1ps
module wbuf36_epv_testbench;
  reg clk = 0, rst_n = 0;
  reg i_valid = 0, i_is_c0 = 1;
  reg [2:0] i_f3 = 0;
  reg [6:0] i_f7 = 0;
  reg [4:0] i_rd = 0, i_rs1f = 0, i_rs2f = 0;
  reg [31:0] i_gpr1 = 0, i_gpr2 = 0;
  reg [11:0] i_imm = 0;
  reg i_trap_block = 0, i_mem_allow = 1, i_prof_reset = 0, i_mem_grant = 1;
  wire o_mem_req, o_mem_start, o_mem_we, o_done, o_busy, o_illegal;
  wire [31:0] o_mem_addr, o_mem_wdata, o_xres;
  wire [127:0] o_v0, o_vres;
  wire [4:0] o_vd;
  reg [31:0] mem [0:1023];
  wire [31:0] i_mem_rdata = mem[o_mem_addr >> 2];
  integer failures = 0;

  always #5 clk = ~clk;
  always @(posedge clk)
    if (rst_n && o_mem_req && o_mem_we && i_mem_grant)
      mem[o_mem_addr >> 2] <= o_mem_wdata;

  epv32_epv #(.MEM_SYNC(0)) dut (
    .clk(clk), .rst_n(rst_n), .i_valid(i_valid), .i_is_c0(i_is_c0),
    .i_f3(i_f3), .i_f7(i_f7), .i_rd(i_rd), .i_rs1f(i_rs1f), .i_rs2f(i_rs2f),
    .i_gpr1(i_gpr1), .i_gpr2(i_gpr2), .i_imm(i_imm), .i_trap_block(i_trap_block),
    .i_mem_allow(i_mem_allow), .i_prof_reset(i_prof_reset),
    .o_mem_req(o_mem_req), .o_mem_start(o_mem_start), .o_mem_addr(o_mem_addr),
    .o_mem_we(o_mem_we), .o_mem_wdata(o_mem_wdata), .i_mem_rdata(i_mem_rdata),
    .i_mem_grant(i_mem_grant), .o_xres(o_xres), .o_xwr(), .o_done(o_done),
    .o_busy(o_busy), .o_illegal(o_illegal), .o_vcfg(), .o_v0(o_v0),
    .o_vrf_wr(), .o_vcfg_wr(), .o_vd(o_vd), .o_vres(o_vres), .o_vcfg_nxt(),
    .o_prof_mem_words(), .o_prof_dot_ops(), .o_prof_mac_ops(),
    .o_prof_active_lanes(), .o_prof_total_lanes(), .o_prof_stall_cycles(), .o_prof_traps());

  task check(input [127:0] actual, input [127:0] expected, input [8*80-1:0] label);
    begin
      if (actual !== expected) begin
        $display("FAIL %0s actual=%h expected=%h", label, actual, expected);
        failures = failures + 1;
      end else $display("PASS %0s", label);
    end
  endtask

  task issue_lvb(input [31:0] address, input [4:0] vreg);
    begin
      @(negedge clk);
      i_valid = 1; i_is_c0 = 1; i_f3 = 0; i_f7 = 0;
      i_rd = 0; i_rs1f = 0; i_rs2f = vreg; i_gpr1 = address;
      wait (o_done);
      @(posedge clk);
      @(negedge clk);
      i_valid = 0;
    end
  endtask

  task issue_svb(input [31:0] address, input [4:0] vreg);
    begin
      @(negedge clk);
      i_valid = 1; i_is_c0 = 1; i_f3 = 1; i_f7 = 0;
      i_rd = 0; i_rs1f = 0; i_rs2f = vreg; i_gpr1 = address;
      wait (o_done);
      @(posedge clk);
      @(negedge clk);
      i_valid = 0;
    end
  endtask

  reg [127:0] a, b, c, d, e;
  initial begin
    a = 128'h17161514131211100f0e0d0c0b0a0908;
    b = 128'h27262524232221201f1e1d1c1b1a1918;
    c = 128'h37363534333231302f2e2d2c2b2a2928;
    d = 128'h47464544434241403f3e3d3c3b3a3938;
    e = 128'h57565554535251504f4e4d4c4b4a4948;
    mem[16'h103] = a[31:0];   mem[16'h104] = a[63:32];
    mem[16'h105] = a[95:64];  mem[16'h106] = a[127:96];
    mem[16'h107] = b[31:0];   mem[16'h108] = b[63:32];
    mem[16'h109] = b[95:64];  mem[16'h10a] = b[127:96];
    mem[16'h193] = c[31:0];   mem[16'h194] = c[63:32];
    mem[16'h195] = c[95:64];  mem[16'h196] = c[127:96];
    mem[16'h203] = d[31:0];   mem[16'h204] = d[63:32];
    mem[16'h205] = d[95:64];  mem[16'h206] = d[127:96];
    repeat (3) @(negedge clk);
    rst_n = 1;

    issue_lvb(32'h040c, 0);
    check(dut.vrf[0], a, "first miss and 16B assembly");
    issue_lvb(32'h040c, 0);
    check(dut.vrf[0], a, "same-group hit");
    issue_lvb(32'h041c, 0);
    check(dut.vrf[0], b, "offset 16 miss");
    issue_lvb(32'h064c, 0);
    check(dut.vrf[0], c, "group change plus 576");
    issue_lvb(32'h040c, 0);
    check(dut.vrf[0], a, "return to old group reloads");

    issue_lvb(32'h080c, 1);
    check(dut.vrf[1], d, "load replacement vector");
    issue_svb(32'h040c, 1);
    issue_lvb(32'h040c, 0);
    check(dut.vrf[0], d, "SVB invalidation reads new content");
    if (dut.u_wbuf36.hits !== 1 || dut.u_wbuf36.misses !== 6 ||
        dut.u_wbuf36.fills !== 6 || dut.u_wbuf36.group_changes !== 5 ||
        dut.u_wbuf36.invalidations !== 1) begin
      $display("FAIL counters hits=%0d misses=%0d fills=%0d groups=%0d invalidations=%0d",
               dut.u_wbuf36.hits, dut.u_wbuf36.misses, dut.u_wbuf36.fills,
               dut.u_wbuf36.group_changes, dut.u_wbuf36.invalidations);
      failures = failures + 1;
    end else $display("PASS counters hits=1 misses=6 fills=6 groups=5 invalidations=1");

    @(negedge clk); rst_n = 0;
    repeat (2) @(negedge clk);
    mem[16'h103] = e[31:0];   mem[16'h104] = e[63:32];
    mem[16'h105] = e[95:64];  mem[16'h106] = e[127:96];
    rst_n = 1;
    issue_lvb(32'h040c, 0);
    check(dut.vrf[0], e, "reset plus replacement firmware contents");
    if (failures == 0) begin
      $display("WBUF36_EPV_TEST PASS");
      $finish;
    end else begin
      $fatal(1, "WBUF36_EPV_TEST FAIL failures=%0d", failures);
    end
  end
endmodule
