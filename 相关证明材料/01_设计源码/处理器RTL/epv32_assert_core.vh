// epv32_assert_core.vh -- 核的结构不变量断言（流水冻结、重定向排除期等），仅在 EPV_ASSERTIONS 下装载。
  integer epv_assert_n = 0;

`define EPV_ASSERT_FAIL(tag) \
  begin \
    epv_assert_n = epv_assert_n + 1; \
    $display("EPVASSERT FAIL %s t=%0t", tag, $time); \
  end

  reg         as_ex_stall_q = 1'b0;
  reg         as_hold_ifid_q = 1'b0;
  reg         as_flush_idex_q = 1'b0;
  reg  [31:0] as_pc_prev = 32'h0;
  reg  [31:0] as_ifid_pc_prev = 32'h0;
  reg  [31:0] as_ifid_inst_prev = 32'h0;
  reg  [31:0] as_trap_cnt_prev = 32'h0;

  initial $display("EPVASSERT CORE_ARMED n=12");

  always @(posedge clk) begin
    if (rst_n) begin

      if ({trap_fire, mret_go, branch_take, jump_take}
          === 4'b0000 || ({trap_fire, mret_go, branch_take, jump_take}
          === 4'b0001 || {trap_fire, mret_go, branch_take, jump_take}
          === 4'b0010 || {trap_fire, mret_go, branch_take, jump_take}
          === 4'b0100 || {trap_fire, mret_go, branch_take, jump_take}
          === 4'b1000)) begin

      end else begin
        `EPV_ASSERT_FAIL("A1_TRAP_SRC_NOT_UNIQUE");
      end

      if (trap_fire && ex_stall)   `EPV_ASSERT_FAIL("A2_TRAP_DURING_EXSTALL");

      if ((branch_take | jump_take | mret_go) && ex_stall)
        `EPV_ASSERT_FAIL("A3_REDIRECT_DURING_EXSTALL");

      if (o_dmem_en && (o_dmem_addr[1:0] !== 2'b00))
        `EPV_ASSERT_FAIL("A7_DMEM_UNALIGNED_PORT");

      if (!addr_ok(o_imem_addr))
        `EPV_ASSERT_FAIL("A8_IFETCH_OFF_MAP");
      if (o_dmem_en && !addr_ok(o_dmem_addr))
        `EPV_ASSERT_FAIL("A8_DMEM_OFF_MAP");

      if (o_dbg_trap_cnt < as_trap_cnt_prev)
        `EPV_ASSERT_FAIL("A10_TRAP_CNT_WENT_BACK");
      as_trap_cnt_prev <= o_dbg_trap_cnt;

      if (epv_busy && md_busy)
        `EPV_ASSERT_FAIL("A11_TWO_BUSY_UNITS");

      if (idex_valid && idex_illegal && (idex_do_ecall || idex_do_ebreak))
        `EPV_ASSERT_FAIL("A12_ILLEGAL_AND_SYSCALL");
    end
  end

  always @(posedge clk) begin
    if (rst_n) begin
      if (as_ex_stall_q && (pc_q !== as_pc_prev))
        `EPV_ASSERT_FAIL("A4_PC_MOVED_DURING_EXSTALL");

      if (as_hold_ifid_q && ((ifid_pc !== as_ifid_pc_prev)
                             || (ifid_inst !== as_ifid_inst_prev)))
        `EPV_ASSERT_FAIL("A5_IFID_CHANGED_DURING_HOLD");
      if (as_flush_idex_q && (idex_valid !== 1'b0))
        `EPV_ASSERT_FAIL("A6_IDEX_NOT_FLUSHED");

      as_ex_stall_q    <= ex_stall;
      as_hold_ifid_q   <= hold_ifid && !flush_ifid;
      as_flush_idex_q  <= flush_idex;
      as_pc_prev       <= pc_q;
      as_ifid_pc_prev  <= ifid_pc;
      as_ifid_inst_prev<= ifid_inst;
    end else begin
      as_ex_stall_q    <= 1'b0;
      as_hold_ifid_q   <= 1'b0;
      as_flush_idex_q  <= 1'b0;
      as_pc_prev       <= 32'h0;
      as_ifid_pc_prev  <= 32'h0;
      as_ifid_inst_prev<= 32'h0;
      as_trap_cnt_prev <= 32'h0;
    end
  end
