// epv32_rf.v -- 32 x 32bit 通用寄存器堆，x0 恒为 0，读端口带 WB 写穿 bypass。
module epv32_rf (
  input  wire        clk,
  input  wire        we,
  input  wire [4:0]  waddr,
  input  wire [31:0] wdata,
  input  wire [4:0]  raddr1,
  output wire [31:0] rdata1,
  input  wire [4:0]  raddr2,
  output wire [31:0] rdata2
);
  reg [31:0] rf [0:31];

  integer i;
  initial begin
    for (i = 0; i < 32; i = i + 1) rf[i] = 32'h0;
  end

  always @(posedge clk) begin
    if (we && (waddr != 5'd0)) rf[waddr] <= wdata;
  end

  assign rdata1 = (raddr1 == 5'd0)                     ? 32'h0
                : (we && waddr == raddr1)              ? wdata
                : rf[raddr1];
  assign rdata2 = (raddr2 == 5'd0)                     ? 32'h0
                : (we && waddr == raddr2)              ? wdata
                : rf[raddr2];

endmodule
