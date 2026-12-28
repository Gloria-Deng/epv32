`timescale 1ns / 1ps

module pynq_image_first;
  reg clk = 0, axi_reset_n = 0;
  reg [31:0] host_control = 0, host_input_data = 0;
  reg [11:0] host_input_addr = 0;
  reg host_input_enable = 0;
  reg [3:0] host_input_we = 0;
  wire [31:0] host_input_read, host_status;

  always #5 clk = ~clk;
  epv32_pynq_top #(.HOST_FEATURES(5), .HOST_ADDR_WIDTH(15)) dut (
    .clk(clk), .axi_reset_n(axi_reset_n), .host_control(host_control),
    .host_status(host_status), .led0(), .host_input_enable(host_input_enable),
    .host_input_addr({3'b000, host_input_addr}), .host_input_we(host_input_we),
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

  integer image_file, expected_file, sample, limit, k, count;
  reg [31:0] data, expected, tag, conv1, conv2, pool_fc, passes, mirror_cycles, total_cycles;
  initial begin
    repeat (3) @(negedge clk);
    axi_reset_n = 1;
    if ($test$plusargs("builtin")) begin
      for (sample = 0; sample < 24; sample = sample + 1) begin
        host_control = 32'h80000000 | (sample << 16);
        for (count = 0; !host_status[31] && count < 12000000; count = count + 1)
          @(negedge clk);
        if (!host_status[31] || host_status[27:20] != 0)
          $fatal(1, "Built-in image %0d failed (%h)", sample, host_status);
        count = host_status[19:8];
        $display("Built-in image %0d", sample);
        for (k = 0; k < count; k = k + 1) begin
          host_control[10:0] = k;
          @(negedge clk);
          $write("%c", host_status[7:0]);
        end
        host_control = 0;
        repeat (3) @(negedge clk);
      end
    end else begin
      if (!$value$plusargs("limit=%d", limit)) limit = 256;
      image_file = $fopen("images.mem", "r");
      expected_file = $fopen("scores.mem", "r");
      if (!image_file || !expected_file) $fatal(1, "Provide images.mem and scores.mem");
      host_control = $test$plusargs("standalone") ? 32'h801d0000 : 32'h801a0000;
      $display("image,conv1,conv2,pool_fc,passes,margin,mirror_cycles,total_cycles");
      for (sample = 0; sample < limit; sample = sample + 1) begin
        for (k = 0; k < 75; k = k + 1) begin
          if ($fscanf(image_file, "%h", data) != 1)
            $fatal(1, "Missing input for image %0d", sample);
          write_word(4*k, data);
        end
        tag = 32'h80000000 | (sample + 1);
        write_word(12'h200, tag);
        repeat (16) @(negedge clk);
        data = 0;
        for (count = 0; data != tag && count < 120000; count = count + 1)
          read_word(12'h204, data);
        if (data !== tag) $fatal(1, "Image %0d did not finish", sample);
        read_word(12'h208, conv1);
        read_word(12'h20c, conv2);
        read_word(12'h210, pool_fc);
        for (k = 0; k < 3; k = k + 1) begin
          read_word(12'h214 + 4*k, data);
          if ($fscanf(expected_file, "%h", expected) != 1 || data !== expected)
            $fatal(1, "Image %0d first pass word %0d: %h, expected %h", sample, k, data, expected);
        end
        read_word(12'h228, passes);
        if ($fscanf(expected_file, "%h", expected) != 1 || passes !== expected)
          $fatal(1, "Image %0d pass count and margin: %h, expected %h", sample, passes, expected);
        read_word(12'h22c, mirror_cycles);
        read_word(12'h230, total_cycles);
        for (k = 0; k < 5; k = k + 1) begin
          read_word(12'h234 + 4*k, data);
          if ($fscanf(expected_file, "%h", expected) != 1 || data !== expected)
            $fatal(1, "Image %0d final score word %0d: %h, expected %h", sample, k, data, expected);
        end
        $display("%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d", sample, conv1, conv2, pool_fc,
                 passes[7:0], passes[15:8], mirror_cycles, total_cycles);
      end
      $fclose(image_file);
      $fclose(expected_file);
    end
    $finish;
  end
endmodule
