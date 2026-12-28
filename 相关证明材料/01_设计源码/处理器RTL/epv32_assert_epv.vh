// epv32_assert_epv.vh -- EPV 向量单元的结构不变量断言（搬运期间不得写向量寄存器），仅在 EPV_ASSERTIONS 下装载。
  integer epv_assert_n_e = 0;
  reg         as_busy_q = 1'b0;
  reg  [2:0]  as_f3_q = 3'h0;
  reg  [6:0]  as_f7_q = 7'h0;
  reg  [4:0]  as_rd_q = 5'h0;
  reg  [4:0]  as_rs1_q = 5'h0;
  reg         as_is_c0_q = 1'b0;
  reg         as_valid_q = 1'b0;

  initial $display("EPVASSERT EPV_ARMED n=6");

  always @(posedge clk) begin
    if (!rst_n) begin
      as_busy_q    <= 1'b0;
      as_valid_q   <= 1'b0;
    end else begin

      if (o_vrf_wr && !o_done) begin
        epv_assert_n_e = epv_assert_n_e + 1;
        $display("EPVASSERT FAIL E1_VRF_WR_NOT_ON_DONE t=%0t", $time);
      end

      if (o_illegal && (o_vrf_wr || o_xwr)) begin
        epv_assert_n_e = epv_assert_n_e + 1;
        $display("EPVASSERT FAIL E2_ILLEGAL_STILL_WRITES t=%0t", $time);
      end

      if (o_xwr && !o_done) begin
        epv_assert_n_e = epv_assert_n_e + 1;
        $display("EPVASSERT FAIL E3_XWR_NOT_ON_DONE t=%0t", $time);
      end

      if (o_mem_req && (o_mem_addr[1:0] !== 2'b00)) begin
        epv_assert_n_e = epv_assert_n_e + 1;
        $display("EPVASSERT FAIL E4_EPV_BUS_UNALIGNED t=%0t", $time);
      end

      if (i_mem_grant && !o_mem_req) begin
        epv_assert_n_e = epv_assert_n_e + 1;
        $display("EPVASSERT FAIL E5_GRANT_WITHOUT_REQ t=%0t", $time);
      end

      if (as_busy_q
          && (i_valid !== as_valid_q || i_is_c0 !== as_is_c0_q
              || i_f3 !== as_f3_q || i_f7 !== as_f7_q
              || i_rd !== as_rd_q || i_rs1f !== as_rs1_q)) begin
        epv_assert_n_e = epv_assert_n_e + 1;
        $display("EPVASSERT FAIL E6_EPV_INST_CHANGED_MIDFLIGHT t=%0t", $time);
      end

      as_busy_q    <= o_busy;
      as_valid_q   <= i_valid;
      as_is_c0_q   <= i_is_c0;
      as_f3_q      <= i_f3;
      as_f7_q      <= i_f7;
      as_rd_q      <= i_rd;
      as_rs1_q     <= i_rs1f;
    end
  end
