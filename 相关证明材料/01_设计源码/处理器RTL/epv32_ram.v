// epv32_ram.v -- 主存行为模型（取指口 + 数据口异步读、带字节使能的同步写）。
module epv32_ram #(
  parameter WORDS = 65536,
  parameter MEM_SYNC = 0
)(
  input  wire         clk,

  input  wire         d_en,
  input  wire         d_we,
  input  wire [3:0]   d_be,
  input  wire [31:0]  d_addr,
  input  wire [31:0]  d_wdata,
  output wire [31:0]  d_rdata,

  input  wire [31:0]  i_addr,
  output wire [31:0]  i_rdata,

  input  wire         bld_en,
  input  wire [31:0]  bld_addr,
  input  wire [31:0]  bld_wdata
);
  localparam AW = $clog2(WORDS);

  reg [31:0] mem [0:WORDS-1];

  wire [AW-1:0] didx = d_addr[AW+1:2];
  wire [AW-1:0] iidx = i_addr[AW+1:2];
  wire [AW-1:0] bidx = bld_addr[AW+1:2];

  wire [31:0] d_rdata_async = mem[didx];
  wire [31:0] i_rdata_async = mem[iidx];
  reg  [31:0] d_rdata_sync, i_rdata_sync;
  generate if (MEM_SYNC != 0) begin : G_SYNC_READ
    assign d_rdata = d_rdata_sync;
    assign i_rdata = i_rdata_sync;
  end else begin : G_ASYNC_READ
    assign d_rdata = d_rdata_async;
    assign i_rdata = i_rdata_async;
  end endgenerate

  always @(posedge clk) begin
    if (MEM_SYNC != 0) begin
      d_rdata_sync <= mem[didx];
      i_rdata_sync <= mem[iidx];
    end
  end

  always @(posedge clk) begin
    if (bld_en) begin
      mem[bidx] <= bld_wdata;
    end else if (d_en && d_we) begin
      if (d_be[0]) mem[didx][7:0]   <= d_wdata[7:0];
      if (d_be[1]) mem[didx][15:8]  <= d_wdata[15:8];
      if (d_be[2]) mem[didx][23:16] <= d_wdata[23:16];
      if (d_be[3]) mem[didx][31:24] <= d_wdata[31:24];
    end
  end
endmodule
