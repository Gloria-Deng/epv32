# `build/elf/` 清单：ELF ↔ 用例 ↔ 判决归档 ↔ 复跑入口

本表由 `tools/elf_manifest.py` 从盘上现算，不手写；每一列的存在性都由那一步
自己核对（归档不在盘上、生产者脚本不在盘上，都会判红而不是留空）。

| ELF | 用例 | 家族 | 判决归档 | 复跑入口 |
|---|---|---|---|---|
| `build\elf/autotile_cifar_compare.elf` | `autotile_cifar_compare` | bench | `results\sim\autotile_cifar_compare_autotile.json` | `tools\autotile\runner.py` |
| `build\elf/autotile_kws_bench.elf` | `autotile_kws_bench` | bench | `results\sim\autotile_kws_bench_autotile.json` | `tools\autotile\runner.py` |
| `build\elf/epv_bisect.elf` | `epv_bisect` | bench | `results\sim\epv_bisect.json` 与 `results\sim\epv_bisect_epvisco.json` | `flow\rt.py` |
| `build\elf/epv_directed.elf` | `epv_directed` | bench | `results\sim\epv_directed_epvisco.json` | `flow\rt.py` |
| `build\elf/epv_fallback.elf` | `epv_fallback` | bench | `results\sim\epv_fallback_dbg.json` 与 `results\sim\epv_fallback_dbg2.json` 与 `results\sim\epv_fallback_dbg3.json` 与 `results\sim\epv_fallback_dbg4.json` 与 `results\sim\epv_fallback_dbg5.json` 与 `results\sim\epv_fallback_native.json` 与 `results\sim\epv_fallback_noepv.json` | `flow\rt.py` |
| `build\elf/epv_mem_traps.elf` | `epv_mem_traps` | bench | `results\sim\epv_mem_traps_epvisco.json` | `flow\run_all.py` |
| `build\elf/epv_profile.elf` | `epv_profile` | bench | `results\sim\epv_profile.json` | `flow\rt.py` |
| `build\elf/epv_selftest.elf` | `epv_selftest` | bench | `results\sim\epv_selftest.json` 与 `results\sim\epv_selftest_epvisco.json` | `flow\rt.py` |
| `build\elf/hi_test.elf` | `hi_test` | bench | `results\sim\hi_test.json` | `flow\rt.py` |
| `build\elf/kernel_control16.elf` | `kernel_control16` | bench | `results\sim\kernel_control16.json` | `tools\kernel_opt.py` |
| `build\elf/kernel_dot4_nhwc.elf` | `kernel_dot4_nhwc` | bench | `results\sim\kernel_dot4_nhwc.json` | `tools\kernel_opt.py` |
| `build\elf/kernel_dot4_oc_major.elf` | `kernel_dot4_oc_major` | bench | `results\sim\kernel_dot4_oc_major.json` | `tools\kernel_opt.py` |
| `build\elf/kernel_dot4_ws_x4.elf` | `kernel_dot4_ws_x4` | bench | `results\sim\kernel_dot4_ws_x4.json` | `tools\kernel_opt.py` |
| `build\elf/kernel_dot8_nhwc.elf` | `kernel_dot8_nhwc` | bench | `results\sim\kernel_dot8_nhwc.json` | `tools\kernel_opt.py` |
| `build\elf/kernel_vmac_bcast16.elf` | `kernel_vmac_bcast16` | bench | `results\sim\kernel_vmac_bcast16.json` | `tools\kernel_opt.py` |
| `build\elf/kernel_vmac_bcast16_pad16.elf` | `kernel_vmac_bcast16_pad16` | bench | `results\sim\kernel_vmac_bcast16_pad16.json` | `tools\kernel_opt.py` |
| `build\elf/kernel_vmac_bcast16_tail.elf` | `kernel_vmac_bcast16_tail` | bench | `results\sim\kernel_vmac_bcast16_tail.json` | `tools\kernel_opt.py` |
| `build\elf/kernel_vmac_bcast4.elf` | `kernel_vmac_bcast4` | bench | `results\sim\kernel_vmac_bcast4.json` | `tools\kernel_opt.py` |
| `build\elf/kernel_vmac_bcast8.elf` | `kernel_vmac_bcast8` | bench | `results\sim\kernel_vmac_bcast8.json` | `tools\kernel_opt.py` |
| `build\elf/kernel_vmac_joint_space_channel.elf` | `kernel_vmac_joint_space_channel` | bench | `results\sim\kernel_vmac_joint_space_channel.json` | `tools\kernel_opt.py` |
| `build\elf/micro_bisect.elf` | `micro_bisect` | bench | `results\sim\micro_bisect.json` | `flow\rt.py` |
| `build\elf/misalign_bisect.elf` | `misalign_bisect` | bench | `results\sim\misalign_bisect.json` | `flow\rt.py` |
| `build\elf/nn_bench.elf` | `nn_bench` | bench | `results\sim\nn_bench.json` 与 `results\sim\nn_bench_epvisco.json` | `flow\rt.py` |
| `build\elf/nn_cifar.elf` | `nn_cifar` | bench | `results\sim\nn_cifar.json` | `flow\rt.py` |
| `build\elf/nn_cifar_bcast16.elf` | `nn_cifar_bcast16` | bench | `results\sim\nn_cifar_bcast16.json` | `flow\rt.py` |
| `build\elf/nn_net.elf` | `nn_net` | bench | `results\sim\nn_net.json` 与 `results\sim\nn_net_epvisco.json` | `flow\rt.py` |
| `build\elf/rand__corner.elf` | `rand__corner` | probe | `results\sim\rand__corner_isco.json` | `flow\run_all.py` |
| `build\elf/rand__p00.elf` | `rand__p00` | probe | `results\sim\rand__p00_isco.json` | `flow\run_all.py` |
| `build\elf/rand__p01.elf` | `rand__p01` | probe | `results\sim\rand__p01_isco.json` | `flow\run_all.py` |
| `build\elf/rand__p02.elf` | `rand__p02` | probe | `results\sim\rand__p02_isco.json` | `flow\run_all.py` |
| `build\elf/rand__p03.elf` | `rand__p03` | probe | `results\sim\rand__p03_isco.json` | `flow\run_all.py` |
| `build\elf/rand__p04.elf` | `rand__p04` | probe | `results\sim\rand__p04_isco.json` | `flow\run_all.py` |
| `build\elf/rand__p05.elf` | `rand__p05` | probe | `results\sim\rand__p05_isco.json` | `flow\run_all.py` |
| `build\elf/rand__p06.elf` | `rand__p06` | probe | `results\sim\rand__p06_isco.json` | `flow\run_all.py` |
| `build\elf/rand__p07.elf` | `rand__p07` | probe | `results\sim\rand__p07_isco.json` | `flow\run_all.py` |
| `build\elf/rand__p08.elf` | `rand__p08` | probe | `results\sim\rand__p08_isco.json` | `flow\run_all.py` |
| `build\elf/rand__p09.elf` | `rand__p09` | probe | `results\sim\rand__p09_isco.json` | `flow\run_all.py` |
| `build\elf/rand__p10.elf` | `rand__p10` | probe | `results\sim\rand__p10_isco.json` | `flow\run_all.py` |
| `build\elf/rand__p11.elf` | `rand__p11` | probe | `results\sim\rand__p11_isco.json` | `flow\run_all.py` |
| `build\elf/rv32mi__breakpoint.elf` | `rv32mi / breakpoint` | compliance | `results\compliance\rv32mi.json` 与 `results\sim\rv32mi__breakpoint.json` | `flow\rt.py` |
| `build\elf/rv32mi__csr.elf` | `rv32mi / csr` | compliance | `results\compliance\rv32mi.json` 与 `results\sim\rv32mi__csr.json` | `flow\rt.py` |
| `build\elf/rv32mi__illegal.elf` | `rv32mi / illegal` | compliance | `results\compliance\rv32mi.json` 与 `results\sim\rv32mi__illegal.json` | `flow\rt.py` |
| `build\elf/rv32mi__instret_overflow.elf` | `rv32mi / instret_overflow` | compliance | `results\compliance\rv32mi.json` 与 `results\sim\rv32mi__instret_overflow.json` | `flow\rt.py` |
| `build\elf/rv32mi__lh-misaligned.elf` | `rv32mi__lh-misaligned` | bench | `results\sim\rv32mi__lh-misaligned.json` 与 `results\sim\rv32mi__lh-misaligned_isco.json` | `flow\run_all.py` |
| `build\elf/rv32mi__lw-misaligned.elf` | `rv32mi__lw-misaligned` | bench | `results\sim\rv32mi__lw-misaligned.json` 与 `results\sim\rv32mi__lw-misaligned_isco.json` | `flow\run_all.py` |
| `build\elf/rv32mi__ma_addr.elf` | `rv32mi / ma_addr` | compliance | `results\compliance\rv32mi.json` 与 `results\sim\rv32mi__ma_addr.json` | `flow\rt.py` |
| `build\elf/rv32mi__ma_fetch.elf` | `rv32mi / ma_fetch` | compliance | `results\compliance\rv32mi.json` 与 `results\sim\rv32mi__ma_fetch.json` | `flow\rt.py` |
| `build\elf/rv32mi__mcsr.elf` | `rv32mi / mcsr` | compliance | `results\compliance\rv32mi.json` 与 `results\sim\rv32mi__mcsr.json` | `flow\rt.py` |
| `build\elf/rv32mi__pmpaddr.elf` | `rv32mi / pmpaddr` | compliance | `results\compliance\rv32mi.json` 与 `results\sim\rv32mi__pmpaddr.json` | `flow\rt.py` |
| `build\elf/rv32mi__sbreak.elf` | `rv32mi / sbreak` | compliance | `results\compliance\rv32mi.json` 与 `results\sim\rv32mi__sbreak.json` | `flow\rt.py` |
| `build\elf/rv32mi__scall.elf` | `rv32mi / scall` | compliance | `results\compliance\rv32mi.json` 与 `results\sim\rv32mi__scall.json` | `flow\rt.py` |
| `build\elf/rv32mi__sh-misaligned.elf` | `rv32mi__sh-misaligned` | bench | `results\sim\rv32mi__sh-misaligned.json` 与 `results\sim\rv32mi__sh-misaligned_isco.json` | `flow\run_all.py` |
| `build\elf/rv32mi__shamt.elf` | `rv32mi / shamt` | compliance | `results\compliance\rv32mi.json` 与 `results\sim\rv32mi__shamt.json` | `flow\rt.py` |
| `build\elf/rv32mi__sw-misaligned.elf` | `rv32mi__sw-misaligned` | bench | `results\sim\rv32mi__sw-misaligned.json` 与 `results\sim\rv32mi__sw-misaligned_isco.json` | `flow\run_all.py` |
| `build\elf/rv32mi__zicntr.elf` | `rv32mi / zicntr` | compliance | `results\compliance\rv32mi.json` 与 `results\sim\rv32mi__zicntr.json` | `flow\rt.py` |
| `build\elf/rv32ui__add.elf` | `rv32ui / add` | compliance | `results\compliance\rv32ui.json` 与 `results\sim\rv32ui__add.json` | `flow\rt.py` |
| `build\elf/rv32ui__addi.elf` | `rv32ui / addi` | compliance | `results\compliance\rv32ui.json` 与 `results\sim\rv32ui__addi.json` | `flow\rt.py` |
| `build\elf/rv32ui__and.elf` | `rv32ui / and` | compliance | `results\compliance\rv32ui.json` 与 `results\sim\rv32ui__and.json` | `flow\rt.py` |
| `build\elf/rv32ui__andi.elf` | `rv32ui / andi` | compliance | `results\compliance\rv32ui.json` 与 `results\sim\rv32ui__andi.json` | `flow\rt.py` |
| `build\elf/rv32ui__auipc.elf` | `rv32ui / auipc` | compliance | `results\compliance\rv32ui.json` 与 `results\sim\rv32ui__auipc.json` | `flow\rt.py` |
| `build\elf/rv32ui__beq.elf` | `rv32ui / beq` | compliance | `results\compliance\rv32ui.json` 与 `results\sim\rv32ui__beq.json` | `flow\rt.py` |
| `build\elf/rv32ui__bge.elf` | `rv32ui / bge` | compliance | `results\compliance\rv32ui.json` 与 `results\sim\rv32ui__bge.json` | `flow\rt.py` |
| `build\elf/rv32ui__bgeu.elf` | `rv32ui / bgeu` | compliance | `results\compliance\rv32ui.json` 与 `results\sim\rv32ui__bgeu.json` | `flow\rt.py` |
| `build\elf/rv32ui__blt.elf` | `rv32ui / blt` | compliance | `results\compliance\rv32ui.json` 与 `results\sim\rv32ui__blt.json` | `flow\rt.py` |
| `build\elf/rv32ui__bltu.elf` | `rv32ui / bltu` | compliance | `results\compliance\rv32ui.json` 与 `results\sim\rv32ui__bltu.json` | `flow\rt.py` |
| `build\elf/rv32ui__bne.elf` | `rv32ui / bne` | compliance | `results\compliance\rv32ui.json` 与 `results\sim\rv32ui__bne.json` | `flow\rt.py` |
| `build\elf/rv32ui__fence_i.elf` | `rv32ui / fence_i` | compliance | `results\compliance\rv32ui.json` 与 `results\sim\rv32ui__fence_i.json` | `flow\rt.py` |
| `build\elf/rv32ui__jal.elf` | `rv32ui / jal` | compliance | `results\compliance\rv32ui.json` 与 `results\sim\rv32ui__jal.json` | `flow\rt.py` |
| `build\elf/rv32ui__jalr.elf` | `rv32ui / jalr` | compliance | `results\compliance\rv32ui.json` 与 `results\sim\rv32ui__jalr.json` | `flow\rt.py` |
| `build\elf/rv32ui__lb.elf` | `rv32ui / lb` | compliance | `results\compliance\rv32ui.json` 与 `results\sim\rv32ui__lb.json` | `flow\rt.py` |
| `build\elf/rv32ui__lbu.elf` | `rv32ui / lbu` | compliance | `results\compliance\rv32ui.json` 与 `results\sim\rv32ui__lbu.json` | `flow\rt.py` |
| `build\elf/rv32ui__ld_st.elf` | `rv32ui / ld_st` | compliance | `results\compliance\rv32ui.json` 与 `results\sim\rv32ui__ld_st.json` | `flow\rt.py` |
| `build\elf/rv32ui__lh.elf` | `rv32ui / lh` | compliance | `results\compliance\rv32ui.json` 与 `results\sim\rv32ui__lh.json` | `flow\rt.py` |
| `build\elf/rv32ui__lhu.elf` | `rv32ui / lhu` | compliance | `results\compliance\rv32ui.json` 与 `results\sim\rv32ui__lhu.json` | `flow\rt.py` |
| `build\elf/rv32ui__lui.elf` | `rv32ui / lui` | compliance | `results\compliance\rv32ui.json` 与 `results\sim\rv32ui__lui.json` | `flow\rt.py` |
| `build\elf/rv32ui__lw.elf` | `rv32ui / lw` | compliance | `results\compliance\rv32ui.json` 与 `results\sim\rv32ui__lw.json` | `flow\rt.py` |
| `build\elf/rv32ui__ma_data.elf` | `rv32ui / ma_data` | compliance | `results\compliance\rv32ui.json` 与 `results\sim\rv32ui__ma_data.json` | `flow\rt.py` |
| `build\elf/rv32ui__or.elf` | `rv32ui / or` | compliance | `results\compliance\rv32ui.json` 与 `results\sim\rv32ui__or.json` | `flow\rt.py` |
| `build\elf/rv32ui__ori.elf` | `rv32ui / ori` | compliance | `results\compliance\rv32ui.json` 与 `results\sim\rv32ui__ori.json` | `flow\rt.py` |
| `build\elf/rv32ui__sb.elf` | `rv32ui / sb` | compliance | `results\compliance\rv32ui.json` 与 `results\sim\rv32ui__sb.json` | `flow\rt.py` |
| `build\elf/rv32ui__sh.elf` | `rv32ui / sh` | compliance | `results\compliance\rv32ui.json` 与 `results\sim\rv32ui__sh.json` | `flow\rt.py` |
| `build\elf/rv32ui__simple.elf` | `rv32ui / simple` | compliance | `results\compliance\rv32ui.json` 与 `results\sim\rv32ui__simple.json` | `flow\rt.py` |
| `build\elf/rv32ui__sll.elf` | `rv32ui / sll` | compliance | `results\compliance\rv32ui.json` 与 `results\sim\rv32ui__sll.json` | `flow\rt.py` |
| `build\elf/rv32ui__slli.elf` | `rv32ui / slli` | compliance | `results\compliance\rv32ui.json` 与 `results\sim\rv32ui__slli.json` | `flow\rt.py` |
| `build\elf/rv32ui__slt.elf` | `rv32ui / slt` | compliance | `results\compliance\rv32ui.json` 与 `results\sim\rv32ui__slt.json` | `flow\rt.py` |
| `build\elf/rv32ui__slti.elf` | `rv32ui / slti` | compliance | `results\compliance\rv32ui.json` 与 `results\sim\rv32ui__slti.json` | `flow\rt.py` |
| `build\elf/rv32ui__sltiu.elf` | `rv32ui / sltiu` | compliance | `results\compliance\rv32ui.json` 与 `results\sim\rv32ui__sltiu.json` | `flow\rt.py` |
| `build\elf/rv32ui__sltu.elf` | `rv32ui / sltu` | compliance | `results\compliance\rv32ui.json` 与 `results\sim\rv32ui__sltu.json` | `flow\rt.py` |
| `build\elf/rv32ui__sra.elf` | `rv32ui / sra` | compliance | `results\compliance\rv32ui.json` 与 `results\sim\rv32ui__sra.json` | `flow\rt.py` |
| `build\elf/rv32ui__srai.elf` | `rv32ui / srai` | compliance | `results\compliance\rv32ui.json` 与 `results\sim\rv32ui__srai.json` | `flow\rt.py` |
| `build\elf/rv32ui__srl.elf` | `rv32ui / srl` | compliance | `results\compliance\rv32ui.json` 与 `results\sim\rv32ui__srl.json` | `flow\rt.py` |
| `build\elf/rv32ui__srli.elf` | `rv32ui / srli` | compliance | `results\compliance\rv32ui.json` 与 `results\sim\rv32ui__srli.json` | `flow\rt.py` |
| `build\elf/rv32ui__st_ld.elf` | `rv32ui / st_ld` | compliance | `results\compliance\rv32ui.json` 与 `results\sim\rv32ui__st_ld.json` | `flow\rt.py` |
| `build\elf/rv32ui__sub.elf` | `rv32ui / sub` | compliance | `results\compliance\rv32ui.json` 与 `results\sim\rv32ui__sub.json` | `flow\rt.py` |
| `build\elf/rv32ui__sw.elf` | `rv32ui / sw` | compliance | `results\compliance\rv32ui.json` 与 `results\sim\rv32ui__sw.json` | `flow\rt.py` |
| `build\elf/rv32ui__xor.elf` | `rv32ui / xor` | compliance | `results\compliance\rv32ui.json` 与 `results\sim\rv32ui__xor.json` | `flow\rt.py` |
| `build\elf/rv32ui__xori.elf` | `rv32ui / xori` | compliance | `results\compliance\rv32ui.json` 与 `results\sim\rv32ui__xori.json` | `flow\rt.py` |
| `build\elf/rv32um__div.elf` | `rv32um / div` | compliance | `results\compliance\rv32um.json` 与 `results\sim\rv32um__div.json` | `flow\rt.py` |
| `build\elf/rv32um__divu.elf` | `rv32um / divu` | compliance | `results\compliance\rv32um.json` 与 `results\sim\rv32um__divu.json` | `flow\rt.py` |
| `build\elf/rv32um__mul.elf` | `rv32um / mul` | compliance | `results\compliance\rv32um.json` 与 `results\sim\rv32um__mul.json` | `flow\rt.py` |
| `build\elf/rv32um__mulh.elf` | `rv32um / mulh` | compliance | `results\compliance\rv32um.json` 与 `results\sim\rv32um__mulh.json` | `flow\rt.py` |
| `build\elf/rv32um__mulhsu.elf` | `rv32um / mulhsu` | compliance | `results\compliance\rv32um.json` 与 `results\sim\rv32um__mulhsu.json` | `flow\rt.py` |
| `build\elf/rv32um__mulhu.elf` | `rv32um / mulhu` | compliance | `results\compliance\rv32um.json` 与 `results\sim\rv32um__mulhu.json` | `flow\rt.py` |
| `build\elf/rv32um__rem.elf` | `rv32um / rem` | compliance | `results\compliance\rv32um.json` 与 `results\sim\rv32um__rem.json` | `flow\rt.py` |
| `build\elf/rv32um__remu.elf` | `rv32um / remu` | compliance | `results\compliance\rv32um.json` 与 `results\sim\rv32um__remu.json` | `flow\rt.py` |
| `build\elf/tmac_directed.elf` | `tmac_directed` | bench | `results\sim\tmac_directed_epvisco.json` | `flow\rt.py` |

合计：ELF `106`，映射 `106`，未映射 `0`，无现役生产者 `0`（逐条名单在 `results/elf_manifest.json` 的 `no_active_producer` 键里）。
