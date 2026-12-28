// epv32_defs.vh -- EPV32 SoC 全局常量、操作码与 EPV 自定义指令编码的唯一真源。
// 改编码须同步 tb/golden/epv_iss.py 与 sw/inc/epv32_hw.h，并用 tools/check_encoding_consistency.py 三方核对。
`ifndef EPV32_DEFS_VH
`define EPV32_DEFS_VH

`define OP_LUI      7'h37
`define OP_AUIPC    7'h17
`define OP_JAL      7'h6F
`define OP_JALR     7'h67
`define OP_BRANCH   7'h63
`define OP_LOAD     7'h03
`define OP_STORE    7'h23
`define OP_OPIMM    7'h13
`define OP_OP       7'h33
`define OP_FENCE    7'h0F
`define OP_SYSTEM   7'h73
`define OP_CUSTOM0  7'h0B
`define OP_CUSTOM1  7'h2B

`define ALU_ADD  4'd0
`define ALU_SUB  4'd1
`define ALU_SLL  4'd2
`define ALU_SLT  4'd3
`define ALU_SLTU 4'd4
`define ALU_XOR  4'd5
`define ALU_SRL  4'd6
`define ALU_SRA  4'd7
`define ALU_OR   4'd8
`define ALU_AND  4'd9
`define ALU_MUL  4'd10
`define ALU_DIV  4'd11
`define ALU_PASS 4'd15

`define MD_MUL     2'd0
`define MD_MULH    2'd1
`define MD_MULHU   2'd2
`define MD_MULHSU  2'd3

`define EPV_F3_LVB   3'd0
`define EPV_F3_SVB   3'd1
`define EPV_F3_MVX   3'd2
`define EPV_F3_XMV   3'd3
`define EPV_F3_CFG   3'd4
`define EPV_F3_CFGR  3'd5
`define EPV_N_C0     6

`define EPV_F7_VDOT8  7'd1
`define EPV_F7_VMAC4  7'd2
`define EPV_F7_VADD8  7'd3
`define EPV_F7_VREQ4  7'd4
`define EPV_F7_VMAX8  7'd5
`define EPV_F7_VRELU8 7'd6
`define EPV_F7_VSRA4  7'd7
`define EPV_F7_VZERO  7'd8
`define EPV_F7_VPOOL2 7'd9
`define EPV_F7_VSUB8  7'd10
`define EPV_F7_VMIN8  7'd11
`define EPV_F7_VDOT2T 7'd12
`define EPV_F7_VMAC4S 7'd13
`define EPV_F7_VREQ4_RELU 7'd14
`define EPV_N_C1      14
`define EPV_N_INSTR   20
`define EPV_VRF_WORDS 20

`define CSR_VCFG      12'h7C0

`define ADDR_RAM_BASE   32'h8000_0000
`define ADDR_RAM_LAST   32'h8003_FFFF
`define ADDR_UART_BASE  32'h9000_0000
`define ADDR_UART_LAST  32'h9000_003F
`define ADDR_TIMER_BASE 32'h9001_0000
`define ADDR_TIMER_LAST 32'h9001_003F
`define ADDR_SYSC_BASE  32'h9002_0000
`define ADDR_SYSC_LAST  32'h9002_003F

`define UART_OF_DATA    6'h0
`define UART_OF_STATUS  6'h4
`define UART_OF_DIV     6'h8

`define TMR_OF_MTIME    6'h0
`define TMR_OF_MTIMEHI  6'h4
`define TMR_OF_CMP      6'h8
`define TMR_OF_CMPHI    6'hC

`define SYSC_OF_COMMIT  6'h0
`define SYSC_OF_SYSID   6'h8
`define SYSC_OF_CTRL    6'h4
`define SYSC_OF_GPIO    6'hC

`define EXC_IAF      5'd1
`define EXC_ILLEGAL  5'd2
`define EXC_IBREAK   5'd3
`define EXC_LAMF     5'd4
`define EXC_LAF      5'd5
`define EXC_SAMF     5'd6
`define EXC_SAF      5'd7
`define EXC_ECM      5'd11

`define IRQ_M_BIT    31
`define IRQ_M_TIMER  3'd7
`define IRQ_M_SOFT   3'd3
`define IRQ_M_EXT    3'd11
`define IRQ_M_EXT_NUM 5'd11

`endif
