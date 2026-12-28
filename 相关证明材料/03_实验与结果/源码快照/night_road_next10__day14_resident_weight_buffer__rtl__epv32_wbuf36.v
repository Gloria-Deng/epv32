// Research-only 36-entry, group-local weight buffer.
// Vivado distributed-RAM coding: one synchronous write, one asynchronous read,
// and a separate control process for the asynchronous reset and valid bits.
module epv32_wbuf36 (
  input  wire        clk,
  input  wire        rst_n,
  input  wire        enable,
  input  wire        request,
  input  wire [31:0] address,
  input  wire        invalidate,
  input  wire        fill,
  input  wire [31:0] fill_address,
  input  wire [127:0] fill_data,
  output wire        hit,
  output wire [127:0] data,
  output wire        group_change,
  output reg  [31:0] hits,
  output reg  [31:0] misses,
  output reg  [31:0] fills,
  output reg  [31:0] group_changes,
  output reg  [31:0] invalidations
);
  reg [127:0] entries [0:35];
  reg [35:0]  valid;
  reg [31:0]  group_base;
  reg         group_valid;

  wire [31:0] delta = address - group_base;
  wire [31:0] fill_delta = fill_address - group_base;
  wire [5:0]  index = delta[9:4];
  wire [5:0]  fill_index = fill_delta[9:4];
  wire        offset_ok = (address[3:0] == 4'hc) &&
                           (address[3:0] == group_base[3:0]);
  wire        in_group = group_valid && offset_ok && (delta < 36*16);
  wire        selected_hit = enable && request && in_group && valid[index];
  wire        selected_group_change = enable && request &&
                           (address[3:0] == 4'hc) && !in_group;

  assign hit = selected_hit;
  assign data = entries[index];
  assign group_change = selected_group_change;

  // Data RAM has no reset and one write port.  Do not put this process under
  // rst_n: asynchronous reset prevents distributed-RAM inference.
  always @(posedge clk) begin
    if (enable && fill)
      entries[fill_index] <= fill_data;
  end

  // Reset/control state is separate from the data array.
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      valid <= 36'b0;
      group_base <= 32'b0;
      group_valid <= 1'b0;
      hits <= 0;
      misses <= 0;
      fills <= 0;
      group_changes <= 0;
      invalidations <= 0;
    end else begin
      if (invalidate) begin
        valid <= 36'b0;
        group_valid <= 1'b0;
        invalidations <= invalidations + 1;
      end
      if (selected_group_change) begin
        group_base <= address;
        group_valid <= 1'b1;
        valid <= 36'b0;
        group_changes <= group_changes + 1;
      end
      if (enable && request) begin
        if (selected_hit) hits <= hits + 1;
        else misses <= misses + 1;
      end
      if (enable && fill) begin
        valid[fill_index] <= 1'b1;
        fills <= fills + 1;
      end
    end
  end
endmodule
