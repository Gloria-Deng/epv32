// pynq_image_stream.v -- PYNQ 顶层图像流接口的仿真测试台。
`timescale 1ns / 1ps

module pynq_image_stream;
  reg clk = 0, axi_reset_n = 0;
  reg [31:0] host_control = 0, host_input_data = 0;
  reg [11:0] host_input_addr = 0;
  reg host_input_enable = 0;
  reg [3:0] host_input_we = 0;
  wire [31:0] host_input_read;
  reg [31:0] image [0:47];
  reg [31:0] expected [0:9];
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

  task classify(input [31:0] tag, input integer passes, input integer offset);
    integer reads, k;
    reg [31:0] result;
    begin
      write_word(12'h200, tag);
      result = 0;
      for (reads = 0; reads < 100000 && result != tag; reads = reads + 1)
        read_word(12'h204, result);
      if (result !== tag)
        $fatal(1, "Image request %h did not finish", tag);
      read_word(12'h228, result);
      if (result[7:0] !== passes[7:0] || result[15:8] !== 8'd2)
        $fatal(1, "Image request %h returned incorrect pass count or margin: %h", tag, result);
      for (k = 0; k < 5; k = k + 1) begin
        read_word(12'h234 + 4*k, result);
        if (result !== expected[offset + k])
          $fatal(1, "Image request %h returned incorrect score pair %0d: %h", tag, k, result);
      end
    end
  endtask

  initial begin

    $readmemh("stream_image.mem", image);
    $readmemh("stream_scores.mem", expected);
    repeat (3) @(negedge clk);
    axi_reset_n = 1;
    for (word = 0; word < 48; word = word + 1)
      write_word(4*word, image[word]);
    host_control = 32'h801f0000;
    read_word(12'h224, value);
    if (value !== 32'h45505632)
      $fatal(1, "The adaptive image interface is unavailable");
    classify(32'h00000001, 1, 0);
    classify(32'h80000002, 2, 5);
    classify(32'h00000003, 1, 0);
    $display("Three consecutive image requests passed");
    $finish;
  end
endmodule
