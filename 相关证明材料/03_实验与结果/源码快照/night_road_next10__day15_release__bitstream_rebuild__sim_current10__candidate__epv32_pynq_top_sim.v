`include "epv32_defs.vh"

module epv32_pynq_top #(
  parameter FIRMWARE_LO = "firmware_lo.mem",
  parameter FIRMWARE_HI = "firmware_hi.mem",
  parameter HOST_FEATURES = 0,
  parameter HOST_ADDR_WIDTH = 12,
  parameter EPV_ENABLE = 1,
  parameter [31:0] WBUF0_BASE = 32'd2147494828,
  parameter [31:0] WBUF0_END = 32'd2147497132,
  parameter [31:0] WBUF1_BASE = 32'd2147497148,
  parameter [31:0] WBUF1_END = 32'd2147499452,
  parameter [31:0] WBUF2_BASE = 32'd0,
  parameter [31:0] WBUF2_END = 32'd0,
  parameter [31:0] WBUF3_BASE = 32'd0,
  parameter [31:0] WBUF3_END = 32'd0
)(
  input  wire        clk,
  input  wire        axi_reset_n,
  input  wire [31:0] host_control,
  output wire [31:0] host_status,
  output wire        led0,
  input  wire        host_input_enable,
  input  wire [HOST_ADDR_WIDTH-1:0] host_input_addr,
  input  wire [3:0]  host_input_we,
  input  wire [31:0] host_input_data,
  output wire [31:0] host_input_read
);
  wire rst_n = axi_reset_n && host_control[31];
  wire [4:0] sample = host_control[20:16];
  wire [31:0] i_addr, d_addr, d_wdata, d_rdata, i_rdata;
  wire [3:0] d_be;
  wire d_en, d_we, dec_ram, dec_uart, dec_timer, dec_sysc, irq_timer;
  wire [5:0] dec_off;

  epv32_core #(.EPV_ENABLE(EPV_ENABLE), .MEM_SYNC(1), .RAM_WORDS(12288),
               .WBUF0_BASE(WBUF0_BASE), .WBUF0_END(WBUF0_END),
               .WBUF1_BASE(WBUF1_BASE), .WBUF1_END(WBUF1_END),
               .WBUF2_BASE(WBUF2_BASE), .WBUF2_END(WBUF2_END),
               .WBUF3_BASE(WBUF3_BASE), .WBUF3_END(WBUF3_END)) u_core (
    .clk(clk), .rst_n(rst_n),
    .o_imem_addr(i_addr), .i_imem_rdata(i_rdata),
    .o_dmem_addr(d_addr), .o_dmem_wdata(d_wdata), .o_dmem_be(d_be),
    .o_dmem_we(d_we), .o_dmem_en(d_en), .i_dmem_rdata(d_rdata),
    .i_irq_timer(irq_timer), .i_irq_soft(1'b0), .i_irq_ext(1'b0));

  epv32_dec u_decode (.addr(d_addr), .ram(dec_ram), .uart(dec_uart),
    .timer(dec_timer), .sysc(dec_sysc), .off(dec_off));

  wire [31:0] lo_data, hi_data, lo_inst, hi_inst;
  wire [15:0] host_addr = {{(16-HOST_ADDR_WIDTH){1'b0}}, host_input_addr};
  wire firmware_write = HOST_FEATURES >= 5 && axi_reset_n && !rst_n &&
                        host_input_enable && host_addr >= 16'h4000 && |host_input_we;
  wire [13:0] firmware_word = host_addr[15:2] - 14'h1000;
  wire firmware_write_lo = firmware_write && !firmware_word[13];
  wire firmware_write_hi = firmware_write && firmware_word[13];
  epv32_pynq_bram #(.ADDR_WIDTH(13), .INIT_FILE(FIRMWARE_LO)) u_ram_lo (
    .clk(clk), .write_enable(firmware_write_lo || (d_en && d_we && dec_ram && !d_addr[15])),
    .byte_enable(firmware_write_lo ? host_input_we : d_be),
    .data_address(firmware_write_lo ? firmware_word[12:0] : d_addr[14:2]),
    .data_in(firmware_write_lo ? host_input_data : d_wdata),
    .data_out(lo_data), .instruction_address(i_addr[14:2]), .instruction(lo_inst));
  // While the core is held in reset, AXI can write the reserved last 512 bytes.
  wire host_feature_write = HOST_FEATURES != 0 && axi_reset_n && !rst_n && host_control[30];
  wire [11:0] host_feature_word = {5'b11111, host_control[23:17]};
  wire [3:0] host_feature_lanes = host_control[16] ? 4'b1100 : 4'b0011;
  wire host_input_access = HOST_FEATURES == 2 && axi_reset_n && !rst_n &&
                           host_input_enable && host_input_addr[11:9] == 3'b000;
  wire [11:0] host_input_word = {5'b11111, host_input_addr[8:2]};
  epv32_pynq_bram #(.ADDR_WIDTH(12), .INIT_FILE(FIRMWARE_HI)) u_ram_hi (
    .clk(clk), .write_enable(firmware_write_hi || (host_input_access && |host_input_we) || host_feature_write ||
                             (d_en && d_we && dec_ram && d_addr[15])),
    .byte_enable(firmware_write_hi || host_input_access ? host_input_we : host_feature_write ? host_feature_lanes : d_be),
    .data_address(firmware_write_hi ? firmware_word[11:0] :
                  host_input_access ? host_input_word : host_feature_write ? host_feature_word : d_addr[13:2]),
    .data_in(firmware_write_hi || host_input_access ? host_input_data :
             host_feature_write ? {2{host_control[15:0]}} : d_wdata),
    .data_out(hi_data), .instruction_address(i_addr[13:2]), .instruction(hi_inst));

  // Memory responses select the bank and peripheral from the address phase.
  reg hi_data_q, hi_inst_q, ram_q, uart_q, timer_q, sysc_q;
  reg [5:0] offset_q;
  always @(posedge clk) begin
    hi_data_q <= d_addr[15];
    hi_inst_q <= i_addr[15];
    ram_q <= dec_ram;
    uart_q <= dec_uart;
    timer_q <= dec_timer;
    sysc_q <= dec_sysc;
    offset_q <= dec_off;
  end
  assign i_rdata = hi_inst_q ? hi_inst : lo_inst;
  wire [31:0] ram_data = hi_data_q ? hi_data : lo_data;
  wire [31:0] core_ram_data, stream_request, suffix_input_data;
  wire [5:0] peripheral_offset = d_we ? dec_off : offset_q;
  wire [31:0] timer_data, system_data;
  wire commit;
  wire [31:0] exit_value;

  epv32_timer u_timer (.clk(clk), .rst_n(rst_n), .tick(1'b1),
    .en(d_en && d_we && dec_timer), .we(d_we), .off(peripheral_offset),
    .wdata(d_wdata), .rdata(timer_data), .o_irq(irq_timer));
  epv32_sysc u_system (.clk(clk), .rst_n(rst_n),
    .en(d_en && d_we && dec_sysc), .we(d_we), .off(peripheral_offset),
    .wdata(d_wdata), .rdata(system_data), .o_commit(commit), .o_commit_val(exit_value));

  wire [31:0] system_read = offset_q == `SYSC_OF_GPIO ? {27'b0, sample}
                           : HOST_FEATURES >= 3 && offset_q == 6'h18 ? stream_request
                           : HOST_FEATURES >= 6 && offset_q[5] ? suffix_input_data : system_data;
  wire [31:0] console_read = {31'b0, (offset_q == `UART_OF_STATUS)};
  assign d_rdata = ram_q   ? core_ram_data
                 : uart_q  ? console_read
                 : timer_q ? timer_data
                 : sysc_q  ? system_read : 32'b0;

  if (HOST_FEATURES >= 3) begin : continuous_image
    // ARM writes pixels before publishing a request. The core reads them from
    // its usual input address and publishes completion after writing results.
    (* ram_style = "block" *) reg [31:0] pixels [0:127];
    reg [31:0] tag_in, tag_out;
    localparam RESULT_WORDS = HOST_FEATURES >= 4 ? 14 : 6;
    reg [31:0] result [0:RESULT_WORDS-1];
    reg [31:0] pixel_data, host_read;
    reg pixel_selected;
    wire idle = tag_in == tag_out;
    wire core_write = d_en && d_we && dec_sysc;
    wire host_write = host_input_enable && (&host_input_we) && idle;
    wire [3:0] host_result_index = host_input_addr[5:2] - 4'd2;
    wire extra_result = HOST_FEATURES >= 4 && (d_addr & 32'hffffffe0) == 32'h8000bfc0;
    wire [3:0] core_result_index = extra_result ? 4'd6 + {1'b0, d_addr[4:2]} : d_addr[5:2] - 4'd8;
    integer lane;
    always @(posedge clk) begin
      pixel_selected <= d_addr[15:9] == 7'h5f;
      pixel_data <= pixels[d_addr[8:2]];
      if (axi_reset_n && host_input_enable && idle && host_addr[15:9] == 7'b0)
        for (lane = 0; lane < 4; lane = lane + 1)
          if (host_input_we[lane])
            pixels[host_input_addr[8:2]][lane*8 +: 8] <= host_input_data[lane*8 +: 8];
      if (rst_n && d_en && d_we && ((dec_sysc && dec_off >= 6'h20 && dec_off <= 6'h34) || extra_result))
        result[core_result_index] <= d_wdata;
      if (host_input_enable) begin
        case (host_addr)
          16'h200: host_read <= tag_in;
          16'h204: host_read <= tag_out;
          16'h220: host_read <= 32'h45505631;
          16'h224: host_read <= HOST_FEATURES >= 4 ? 32'h45505632 : 32'b0;
          16'h248: host_read <= HOST_FEATURES >= 5 ? 32'h45505633 : 32'b0;
          16'h24c: host_read <= HOST_FEATURES >= 6 ? 32'h45505634 : 32'b0;
          default: begin
            if (host_addr >= 16'h208 && host_addr <= 16'h21c)
              host_read <= result[host_result_index];
            else if (HOST_FEATURES >= 4 && host_addr >= 16'h228 && host_addr <= 16'h244)
              host_read <= result[host_result_index - 4'd2];
            else
              host_read <= 32'b0;
          end
        endcase
      end
    end
    always @(posedge clk or negedge rst_n) begin
      if (!rst_n) begin
        tag_in <= 32'b0;
        tag_out <= 32'b0;
      end else begin
        if (host_write && host_addr == 16'h200) tag_in <= host_input_data;
        if (core_write && dec_off == 6'h1c) tag_out <= d_wdata;
      end
    end
    if (HOST_FEATURES >= 6) begin : suffix_input
      reg [31:0] spectral_words [0:7];
      reg [31:0] spectral_read;
      always @(posedge clk) begin
        spectral_read <= spectral_words[d_addr[4:2]];
        if (axi_reset_n && host_write && host_addr[15:5] == 11'h013)
          spectral_words[host_addr[4:2]] <= host_input_data;
      end
      assign suffix_input_data = spectral_read;
    end else begin : no_suffix_input
      assign suffix_input_data = 32'b0;
    end
    assign stream_request = tag_in;
    assign host_input_read = host_read;
    assign core_ram_data = pixel_selected ? pixel_data : ram_data;
  end else begin : reset_per_image
    assign stream_request = 32'b0;
    assign suffix_input_data = 32'b0;
    assign host_input_read = hi_data;
    assign core_ram_data = ram_data;
  end

  // Retain the firmware's console writes for the AXI reader.
  reg [7:0] console [0:2047];
  reg [11:0] output_count;
  reg [7:0] output_byte, exit_code;
  reg done;
  wire write_console = d_en && d_we && dec_uart && (dec_off == `UART_OF_DATA);
  wire save_byte = rst_n && !done && write_console && !output_count[11];

  always @(posedge clk) begin
    if (save_byte) console[output_count[10:0]] <= d_wdata[7:0];
    output_byte <= console[host_control[10:0]];
  end

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      output_count <= 12'd0;
      exit_code <= 8'd0;
      done <= 1'b0;
    end else begin
      if (save_byte) output_count <= output_count + 12'd1;
      if (commit) begin
        done <= 1'b1;
        exit_code <= exit_value[7:0];
      end
    end
  end

  assign host_status = {done, 3'b0, exit_code, output_count, output_byte};
  assign led0 = done && (exit_code == 8'd0);
endmodule

module epv32_pynq_bram #(
  parameter ADDR_WIDTH = 13,
  parameter INIT_FILE = "firmware_lo.mem"
)(
  input  wire                  clk,
  input  wire                  write_enable,
  input  wire [3:0]            byte_enable,
  input  wire [ADDR_WIDTH-1:0] data_address,
  input  wire [31:0]           data_in,
  output reg  [31:0]           data_out,
  input  wire [ADDR_WIDTH-1:0] instruction_address,
  output reg  [31:0]           instruction
);
  (* ram_style = "block" *) reg [31:0] mem [0:(1 << ADDR_WIDTH)-1];
  initial $readmemh(INIT_FILE, mem);

  // The data port returns the previous word when writing a byte.
  integer lane;
  always @(posedge clk) begin
    for (lane = 0; lane < 4; lane = lane + 1) begin
      if (write_enable && byte_enable[lane]) begin
        mem[data_address][lane*8 +: 8] <= data_in[lane*8 +: 8];
      end
    end
    data_out <= mem[data_address];
  end

  always @(posedge clk) begin
    instruction <= mem[instruction_address];
  end
endmodule
