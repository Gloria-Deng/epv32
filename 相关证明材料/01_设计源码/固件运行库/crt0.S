/* crt0.S -- EPV32 裸机入口：设栈、清 .bss、UART 分频置 1、跳 main 并经 SYSC 提交返回码。 */
        .section .text.init
        .global _start
        .equ UART_STATUS, 0x90000004
        .equ UART_DIV,    0x90000008
        .equ SYSC_COMMIT, 0x90020000

_start:
        la      sp, __stack_top

        csrw    mscratch, x0

        la      t0, __bss_start
        la      t1, __bss_end
1:      bgeu    t0, t1, 2f
        sw      zero, 0(t0)
        addi    t0, t0, 4
        j       1b
2:

        li      t2, UART_DIV
        li      t3, 1
        sw      t3, 0(t2)

        call    main

        li      t4, SYSC_COMMIT
        sw      a0, 0(t4)
3:      j       3b
