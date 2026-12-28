# 01_设计源码/sw/bench

裸机测试程序、神经网络基准和 C 头文件，覆盖指令自检、回退路径、定点卷积与板端演示。

- 指令与功能自检：epv_selftest.c、epv_directed.c、epv_vrf18_selftest.c、epv_vrf20_selftest.c、epv_vmac4s_selftest.c、epv_bisect.c、micro_bisect.c、misalign_bisect.c、epv_mem_traps.S、hi_test.c。
- 回退与性能分析：epv_fallback.c、epv_profile.c、tmac_directed.c、tmac_disabled.c、tmac_illegal.c。
- 网络与演示：nn_bench.c、nn_net.c、nn_cifar.c、nn_cifar_bcast16.c、nn_cifar_opt.c、nn_ternary_fc.c、resident_inference.c、board_demo.c。
- 共用头文件：epv32_hw.h（位于 01_设计源码/sw/inc）、epv_conv_kernel.h、cifar_int8.h、cifar_ref_bytes.h、nn_ternary_real_weights.h。
