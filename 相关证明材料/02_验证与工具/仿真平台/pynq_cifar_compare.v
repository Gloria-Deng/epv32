// pynq_cifar_compare.v -- PYNQ 顶层内置样本推理的仿真测试台。
`timescale 1ns / 1ns

module pynq_cifar_compare;
  reg clk = 0;
  reg axi_reset_n = 0;
  reg [31:0] host_control = 0;
  wire [31:0] host_status;
  wire led0;
  integer sample, sample_count, cycles;

  always #5 clk = ~clk;

  epv32_pynq_top #(.HOST_FEATURES(1)) dut (
    .clk(clk), .axi_reset_n(axi_reset_n), .host_control(host_control),
    .host_status(host_status), .led0(led0)
  );

  initial begin
    sample_count = $test$plusargs("all-samples") ? 24 : 1;
    repeat (3) @(negedge clk);
    axi_reset_n = 1;
    for (sample = 0; sample < sample_count; sample = sample + 1) begin
      host_control = 0;
      repeat (3) @(negedge clk);
      host_control = 32'h80000000 | (sample << 16);
      for (cycles = 0; cycles < 6000000 && !host_status[31]; cycles = cycles + 1)
        @(negedge clk);
      if (!host_status[31])
        $fatal(1, "Built-in CIFAR image %0d did not finish", sample);
      if (host_status[27:20] != 0)
        $fatal(1, "Built-in CIFAR image %0d did not match the scalar reference", sample);
      @(negedge clk);
    end
    $display("PYNQ CIFAR comparison passed for %0d images", sample_count);
    $finish;
  end

  always @(posedge clk) if (dut.save_byte) $write("%c", dut.d_wdata[7:0]);
endmodule
