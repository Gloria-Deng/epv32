// ============================================================================
//  epv32_core.v  --  EPV32-C5: 5 级流水 RV32IM + Zicsr + EPV 自定义扩展核
//
//  级: IF 取指 | ID 译码·读寄存器 | EX 执行·分支·陷入判定 | MEM 访存 | WB 写回
//
//  五条刻意的微架构决定 (对应 docs/01_设计规格.md 的条目号):
//   M1 所有精确陷入都在 EX 判定。EX 自带地址译码 addr_ok(), 在真正访存之前
//      就把「该地址不存在」判出来, 于是全核只有一个陷入源, 不需要在 MEM 级
//      做二次冲刷。代价: 译码逻辑复制一份, 面积换验证简易度。
//   M2 乘 1 拍 / 除 32 拍 / EPV 搬运多周期, 共用一条 ex_stall: 冻结 PC 与
//      IF/ID、ID/EX, 同时向 EX/MEM 注入气泡, 完成拍才放真结果。
//      由此向量寄存器无需前递网络 (EPV 只在 EX 读、只在完成拍写)。
//   M3 分支在 EX 裁决, 静态预测「不跳」, 误判冲刷 IF/ID 与 ID/EX 两级。
//   M4 陷入/中断/分支/跳转的重定向一律排除在 ex_stall 期内, 保证一条多周期
//      指令不会中途被丢掉 (trap_fire 显式与 !ex_stall 相与)。
//   M5 FENCE / FENCE.I / WFI 按 NOP; 只有机器模式; 中断响应点 = EX 那条指令
//      提交之前。这三条记入「已知边界」清单, 不当作已实现特性宣称。
//   M6 非对齐访存按「拆成两次对齐访问」实现 (SUPPORT_UNALIGNED=1): MEM 多占
//      一拍, 读侧用 64bit 窗口拼接、写侧用 64bit 字节通道掩码分两拍写。规范
//      允许硬件处理与陷入两种做法, 这里把另一种留成参数档 (=0 时按 cause
//      4/6 精确陷入, mtval 给原始地址)。跨字方向的合法性也在 EX 判: 只要
//      任一半落在校验范围外就整体陷入, 不许悄悄写坏邻字。
// ============================================================================
`include "epv32_defs.vh"

module epv32_core #(
  parameter EPV_ENABLE = 1,
`ifdef EPV_TMAC_FORCE_DISABLE
  parameter EPV_TMAC_ENABLE = 0,          // simulation/synthesis disable override
`else
  parameter EPV_TMAC_ENABLE = 1,          // 0 => CUSTOM1 funct7=12 illegal
`endif
  parameter SUPPORT_UNALIGNED = 1,
  parameter IMPID      = 32'h0000_0003,
  parameter RAM_WORDS  = 65536,                 // 异步认证档 256 KiB; 板级传 12288
  /* MEM_SYNC=1: 存储器为同步读 BRAM (rtl/board/epv32_bram.v), 取指与数据
   * 读都滞后地址一拍。默认 0 = 异步读 (epv32_ram.v), 认证链全部跑在这档,
   * 本参数为 0 时不进任何一条新逻辑。语义差异只有三处, 都是多花拍数:
   *   1) 冲刷后取指补两个气泡 (异步档一个);
   *   2) load 的 EX 拍若与 MEM 级写提交或跨字预取撞口, 多等一拍
   *      (读写顺序本来也要求 load 排在写提交之后);
   *   3) EPV LVB/SVB 每条多一拍 (数据滞后地址一拍, mrun 门控消费窗)。
   * 档位差异的读数全部来自带 tag 的新归档, 不回写认证档。 */
  parameter MEM_SYNC   = 0,
  /* DSE 微架构参数：只改变吞吐/实现，不进入 ISA、编码或 vcfg。 */
  parameter DOT_LANES  = 16,
  parameter REQ_LANES  = 4,
  parameter MUL_IMPL   = "dsp",
  parameter [31:0] WBUF0_BASE = 32'd0,
  parameter [31:0] WBUF0_END = 32'd0,
  parameter [31:0] WBUF1_BASE = 32'd0,
  parameter [31:0] WBUF1_END = 32'd0,
  parameter [31:0] WBUF2_BASE = 32'd0,
  parameter [31:0] WBUF2_END = 32'd0,
  parameter [31:0] WBUF3_BASE = 32'd0,
  parameter [31:0] WBUF3_END = 32'd0
)(
  input  wire        clk,
  input  wire        rst_n,
  output wire [31:0] o_imem_addr,
  input  wire [31:0] i_imem_rdata,
  output wire [31:0] o_dmem_addr,
  output wire [31:0] o_dmem_wdata,
  output wire [3:0]  o_dmem_be,
  output wire        o_dmem_we,
  output wire        o_dmem_en,
  input  wire [31:0] i_dmem_rdata,
  input  wire        i_irq_timer,
  input  wire        i_irq_soft,
  input  wire        i_irq_ext,
  output wire        o_tr_valid,
  output wire [31:0] o_tr_pc,
  output wire [4:0]  o_tr_rd,
  output wire [31:0] o_tr_wdata,
  output wire        o_tr_regwr,
  output wire        o_tr_memwr,
  output wire [31:0] o_tr_addr,
  output wire [31:0] o_tr_mdata,
  output wire [3:0]  o_tr_mbe,
  output wire [31:0] o_mcycle,
  output wire [31:0] o_minstret,
  output wire        o_mie,
  // ---- 陷入可见性: 测试台据此把「哪条指令为什么陷」写进归档, 不靠猜
  output reg  [31:0] o_dbg_mepc,
  output reg  [31:0] o_dbg_mtval,
  output reg  [31:0] o_dbg_mcause,
  output reg  [31:0] o_dbg_last_inst,
  output reg  [31:0] o_dbg_trap_cnt,
  /* ---- EPV 轨迹投影, 仿真台 E/B 行的数据源, 综合封装不接也不影响逻辑:
   *   VRF 有 `EPV_VRF_WORDS=20 项 (v0..v19), 下列向量号均为完整 [4:0];
   *   o_epv_vd      完成拍要写的向量号;
   *   o_epv_vres    完成拍写进该向量的 128bit 值;
   *   o_epv_vcfg    完成拍之后的 vcfg 与"本条写了 vcfg"脉冲;
   *   o_epv_baddr / o_epv_bwdata / o_epv_bwe
   *                 SVB 搬运期间每个总线写拍的地址/数据/写脉冲, B 投影共 4 拍;
   *   o_trap_target 陷入拍的目标地址即 mtvec, 与 o_dbg_mepc 同拍有效。 */
  output wire [4:0]   o_epv_vd,
  output wire [127:0] o_epv_vres,
  output wire [31:0]  o_epv_vcfg,
  output wire         o_epv_vcfg_wr,
  output wire [31:0]  o_epv_baddr,
  output wire [31:0]  o_epv_bwdata,
  output wire         o_epv_bwe,
  output wire         o_epv_vwr,
  output wire         o_epv_done,
  output wire [31:0]  o_epv_pc,
  output wire [31:0]  o_trap_target
);

  // ================================================================ 工具函数
  function addr_ok;
    input [31:0] a;
    reg [31:0] ram_bytes;
    begin
      /* 这里只回答「这个地址在不在地址图上」。
       * 之前还额外要求 a[1:0]==0, 那是「总线按字索引」的实现约束, 不是架构
       * 规则: 子字访存 (lb/lbu/lh/lhu/sb/sh) 的地址天然可以落在字内任意字节,
       * 由字节通道掩码(m_be64)与 ld_ext() 处理。混进来的后果是 rv32ui 的 8 个
       * 子字访存用例全部以 cause=5 (load access fault) 陷入, 而 lw/sw 反而能过。
       * 真正的对齐检查在 misaligned 那条独立判据里。 */
      /* 板级档 RAM 只有 48 KiB: 先比 16 位前缀, 再比低 16 位偏移, 避免把
       * 四段「32bit 大于等于 + 小于等于」串成一条长比较链。参数档仍保留
       * 原来的完整范围语义 (>16 KiB 时不能只截低 16 位)。 */
      ram_bytes = RAM_WORDS * 4;
      if (RAM_WORDS <= 16384)
        addr_ok = (((a & 32'hFFFF_0000) == `ADDR_RAM_BASE) &&
                   ({16'b0, a[15:0]} < ram_bytes)) ||
                  ((a & 32'hFFFF_FFC0) == `ADDR_UART_BASE)  ||
                  ((a & 32'hFFFF_FFC0) == `ADDR_TIMER_BASE) ||
                  ((a & 32'hFFFF_FFC0) == `ADDR_SYSC_BASE);
      else
        addr_ok = ( (a >= `ADDR_RAM_BASE   && a < (`ADDR_RAM_BASE + ram_bytes)) ||
            (a >= `ADDR_UART_BASE  && a <= `ADDR_UART_LAST)  ||
            (a >= `ADDR_TIMER_BASE && a <= `ADDR_TIMER_LAST) ||
            (a >= `ADDR_SYSC_BASE  && a <= `ADDR_SYSC_LAST) );
    end
  endfunction

  /* be_of() 已删除: M6 之后字节通道由 64bit 窗口掩码 m_be64 一处算出, 对齐与
   * 非对齐共用同一条式子。旧函数里那条教训搬到了 m_widen 的注释上 ——
   * SH 的地址低两位只能是 00 或 10, 决定选高半字的是 **bit1** 而不是 bit0;
   * 曾写成 off[0] (对合法 SH 恒为 0), 于是半字写永远落到低半, 实测
   * rv32ui/sh test_3 读回 0xbeef 而不是 0xaa00。 */

  function [31:0] ld_ext;
    input [2:0]  f3;
    input [1:0]  off;
    input [31:0] d;
    reg  [7:0]   b;
    reg  [15:0]  h;
    begin
      b = d[8*off +: 8];
      h = off[1] ? d[31:16] : d[15:0];
      case (f3)
        3'd0:    ld_ext = {{24{b[7]}},  b};
        3'd1:    ld_ext = {{16{h[15]}}, h};
        3'd4:    ld_ext = {24'b0, b};
        3'd5:    ld_ext = {16'b0, h};
        default: ld_ext = d;
      endcase
    end
  endfunction

  // ================================================================ 声明
  reg  [31:0] pc_q;
  wire [31:0] pc    = pc_q;
  wire [31:0] inst  = i_imem_rdata;

  reg         ifid_valid;
  reg  [31:0] ifid_pc, ifid_pc4, ifid_inst;

  wire [6:0]  opcode = ifid_inst[6:0];
  wire [2:0]  f3     = ifid_inst[14:12];
  wire [6:0]  f7     = ifid_inst[31:25];
  wire [4:0]  rd_f   = ifid_inst[11:7];
  wire [4:0]  rs1_f  = ifid_inst[19:15];
  wire [4:0]  rs2_f  = ifid_inst[24:20];
  wire [31:0] imm_i   = {{20{ifid_inst[31]}}, ifid_inst[31:20]};
  wire [31:0] imm_s   = {{20{ifid_inst[31]}}, ifid_inst[31:25], ifid_inst[11:7]};
  wire [31:0] imm_b   = {{19{ifid_inst[31]}}, ifid_inst[31], ifid_inst[7],
                         ifid_inst[30:25], ifid_inst[11:8], 1'b0};
  wire [31:0] imm_u   = {ifid_inst[31:12], 12'b0};
  wire [31:0] imm_j   = {{11{ifid_inst[31]}}, ifid_inst[31], ifid_inst[19:12],
                         ifid_inst[20], ifid_inst[30:21], 1'b0};
  wire [31:0] imm_csr = {27'b0, ifid_inst[19:15]};
  wire [11:0] sys_code  = ifid_inst[31:20];   // 位宽 = 该字段本身的 12 位 (原写 20 位 ⇒ 零扩展)

  /* 分支/JAL 的目标只依赖 IF/ID 的 PC 与立即数。把加法、地址图和 IALIGN
   * 检查提前到 ID, 连同目标值一起寄存到 EX: EX 的精确陷入仍只由 ex_exc
   * 这一个入口裁决, 但 trap_fire 不再等待 EX 里重做一遍 32bit 目标加法。
   * JALR 的目标依赖前递值, 保留在 EX 现算。 */
  wire [31:0] id_br_target = ifid_pc + imm_b;
  wire [31:0] id_jal_target = ifid_pc + imm_j;
  wire [31:0] id_fixed_target = (opcode == `OP_JAL) ? id_jal_target : id_br_target;
  wire        id_fixed_target_bad =
      ((opcode == `OP_BRANCH) || (opcode == `OP_JAL)) &&
      (!addr_ok(id_fixed_target) || id_fixed_target[1]);

  wire        uses_rs1, uses_rs2, illegal_id, op_custom;
  wire        rf_we;
  wire [4:0]  rf_waddr;
  wire [31:0] rf_wdata, rf_r1, rf_r2;

  // ID 级组合控制
  reg        d_reg_write, d_mem_read, d_mem_write, d_is_ldst, d_is_md, d_is_epv;
  reg        d_is_csr, d_is_jmp, d_is_br, d_wr_pc4, d_illegal, d_jal_is;
  reg        d_do_ebreak, d_do_ecall, d_do_mret, d_do_wfi;
  reg [3:0]  d_alu_op;
  reg        d_a_pc, d_a_immu, d_b_imm;
  reg [2:0]  d_md_op;
  reg [31:0] d_imm;

  // ID/EX 寄存器

  reg        idex_valid, idex_reg_write, idex_mem_read, idex_mem_write;
  reg        idex_is_ldst, idex_is_md, idex_is_epv, idex_is_csr, idex_is_jmp;
  reg        idex_is_br, idex_wr_pc4, idex_illegal, idex_do_ebreak;
  reg        idex_do_ecall, idex_do_mret, idex_jal_is;
  reg [3:0]  idex_alu_op;
  reg        idex_a_pc, idex_a_immu, idex_b_imm;
  reg [2:0]  idex_md_op, idex_f3;
  reg [6:0]  idex_f7, idex_opcode;
  reg [4:0]  idex_rd, idex_rs1, idex_rs2;
  reg [31:0] idex_pc, idex_pc4, idex_imm, idex_inst, idex_r1d, idex_r2d;
  reg        idex_fixed_target_bad;
  reg [31:0] idex_fixed_target;

  // EX/MEM 寄存器
  reg        exmem_valid, exmem_reg_write, exmem_mem_read, exmem_mem_write;
  reg [4:0]  exmem_rd;
  reg [2:0]  exmem_f3;
  reg [31:0] exmem_result, exmem_rs2, exmem_addr, exmem_pc;

  // MEM/WB 寄存器
  reg        memwb_valid, memwb_reg_write, memwb_mem_write;
  reg [4:0]  memwb_rd;
  reg [3:0]  memwb_be;
  reg [31:0] memwb_wdata, memwb_addr, memwb_raw, memwb_pc;

  // EX 级连线
  wire [31:0] fwd1, fwd2, alu_a, alu_b, alu_y, mem_addr, br_target, jr_target;
  wire [31:0] md_result, ex_result;
  wire        md_done, md_busy;
  wire [31:0] epv_xres, epv_maddr, epv_mwdata, epv_vcfg, csr_rdata, csr_mcycle;
  wire [31:0] csr_minstret, csr_irq_target, csr_mret_target, csr_mtvec_base;
  wire [127:0] epv_vres;
  wire [31:0] epv_vcfg_nxt;
  wire [4:0]  epv_vd;
  wire        epv_xwr, epv_done, epv_busy, epv_illegal, epv_vrf_wr, epv_vcfg_wr;
  wire        epv_mreq, epv_mwe, epv_grant, csr_wr_now, csr_irq_any, csr_mie;
  wire        epv_mem_start, epv_mem_fault, epv_mem_allow, epv_pre_hold;
  reg         epv_pre_valid_q, epv_pre_ma_q, epv_pre_bus_q;
  wire [127:0] epv_v0;
  wire [31:0] epv_prof_mem_words, epv_prof_dot_ops, epv_prof_mac_ops;
  wire [31:0] epv_prof_active_lanes, epv_prof_total_lanes;
  wire [31:0] epv_prof_stall_cycles, epv_prof_traps;
  wire        epv_prof_reset;

  wire        ex_stall;
  (* keep = "true" *) wire ex_stall_front;
  (* keep = "true" *) wire ex_stall_pipe;
  (* keep = "true" *) wire ex_stall_commit;
  wire        hazard, pc_stall, hold_ifid, flush_ifid, flush_idex;
  /* M6: 跨字访问的 MEM 相位。phase=0 那一拍读/写低字并冻结前端, phase=1 拍
   * 读/写高字并把合并结果交给 WB。声明放在这里是因为 ex_stall 的赋值在前。 */
  reg         mem_x_phase;
  reg  [31:0] mem_x_lo;
  wire        mem_hold, m_cross;
  wire        ex_exc, irq_now, trap_fire, mret_go, branch_take, jump_take;
  wire        redirect, ex_commit, memop_in_mem;
  wire [4:0]  exc_cause;
  wire [31:0] exc_tval;
  wire [31:0] trap_target;

  /* o_imem_addr 在两个取指分支里各自驱动: 异步档 = pc; 同步档 = 挂起拍切到
   * pc_d (在途取指对的地址), 让存储器每拍重读同一字、读出原地保持 ——
   * 门控读出寄存器会破坏 BRAM 推断 (实测), 冻结必须在地址侧做。 */
  assign o_mcycle    = csr_mcycle;
  assign o_minstret  = csr_minstret;
  assign o_mie       = csr_mie;
  wire [31:0] csr_dbg_mtval;
  wire [31:0] csr_dbg_mcause;
  wire [31:0] csr_mepc_w;
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      o_dbg_mepc <= 32'h0; o_dbg_mtval <= 32'h0; o_dbg_mcause <= 32'h0;
      o_dbg_last_inst <= 32'h0; o_dbg_trap_cnt <= 32'h0;
    end else if (trap_fire) begin
      o_dbg_mepc    <= idex_pc;
      o_dbg_mtval   <= exc_tval;   /* CSR 里那份同拍才更新, 读它会拿到旧值 */
      o_dbg_mcause  <= csr_dbg_mcause;
      o_dbg_last_inst <= idex_inst;
      o_dbg_trap_cnt  <= o_dbg_trap_cnt + 32'd1;
    end
  end

  // ================================================================ IF/ID
  /* 同一条精确停顿条件按消费者复制, 避免综合器把前端、ID/EX 与提交/CSR
   * 的寄存器使能全挂到一棵 fanout=150 的 ex_stall 树上。三份输入完全同源,
   * 不新增停顿来源; keep 仅约束综合保留这份物理复制。 */
  assign pc_stall   = hazard || ex_stall_front;
  assign hold_ifid  = ex_stall_front || hazard;
  assign flush_ifid = redirect;
  assign flush_idex = redirect || hazard;

  /* 取指挂起: 异步档 = pc_stall; 同步档再加「BRAM 读出还没轮到本条 pc」的
   * 气泡窗 (冲刷后第一个周期 dout 是旧取指流的残影)。 */
  wire        fetch_hold;
  reg         f1_valid_q;               // 同步档: 本拍 dout 属于 pc_d
  reg  [31:0] pc_d;                     // 同步档: 与本拍 dout 配对的那条 pc

  generate if (MEM_SYNC != 0) begin : G_IF_SYNC
    /* 同步读取指链 (单级): pc_q 呈现地址, BRAM 读出滞后一拍, IF/ID 整对
     * {pc_d, inst} 入级 (pc_d := pc_q 滞后一拍)。hold_ifid 时三样东西必须
     * 一起冻住: pc_q (经 pc_stall, 本来就停)、pc_d (本寄存器)、以及 BRAM
     * 的读出寄存器 (o_imem_hold 门控 epv32_bram 的 i_hold) —— 异步档靠
     * 「pc 停 = 同一对 {pc, inst} 持续在线」免费成立, 同步档在读出寄存器
     * 不冻结时, hold 的第一拍读出就会流到下一个地址, 把在途的一对冲掉
     * (实测: lui@0x74 执行成了 0x78 的 addi)。
     * f1_valid_q: 本拍读出属于当前控制流 —— 复位后与冲刷后一拍为 0 (气泡),
     * 冻结期间保持, 重定向清零。 */
    always @(posedge clk or negedge rst_n) begin
      if (!rst_n) begin
        f1_valid_q <= 1'b0; pc_d <= `ADDR_RAM_BASE;
      end else begin
        f1_valid_q <= hold_ifid ? f1_valid_q : !redirect;
        pc_d       <= hold_ifid ? pc_d       : pc_q;
      end
    end
    always @(posedge clk or negedge rst_n) begin
      if (!rst_n) begin
        ifid_valid <= 1'b0; ifid_pc <= `ADDR_RAM_BASE;
        ifid_pc4   <= `ADDR_RAM_BASE + 32'd4; ifid_inst <= 32'h00000013;
      end else if (flush_ifid) begin
        ifid_valid <= 1'b0; ifid_inst <= 32'h00000013;
        ifid_pc <= pc_q; ifid_pc4 <= pc_q + 32'd4;
      end else if (!hold_ifid) begin
        ifid_valid <= f1_valid_q;
        ifid_pc    <= pc_d;  ifid_pc4 <= pc_d + 32'd4;
        ifid_inst  <= inst;
      end
    end
    assign fetch_hold = pc_stall;
    assign o_imem_addr = hold_ifid ? pc_d : pc;
  end else begin : G_IF_ASYNC
    assign o_imem_addr = pc;
    always @(posedge clk or negedge rst_n) begin
      if (!rst_n) begin
        ifid_valid <= 1'b0; ifid_pc <= `ADDR_RAM_BASE;
        ifid_pc4   <= `ADDR_RAM_BASE + 32'd4; ifid_inst <= 32'h00000013;
      end else if (flush_ifid) begin
        ifid_valid <= 1'b0; ifid_inst <= 32'h00000013;
        ifid_pc <= pc_q; ifid_pc4 <= pc_q + 32'd4;
      end else if (!hold_ifid) begin
        ifid_valid <= 1'b1;
        ifid_pc    <= pc;  ifid_pc4 <= pc + 32'd4;
        ifid_inst  <= inst;
      end
    end
    assign fetch_hold = pc_stall;
  end endgenerate

  // ================================================================ ID 译码
  assign op_custom = (opcode == `OP_CUSTOM0) || (opcode == `OP_CUSTOM1);
  wire op_known = (opcode==`OP_LUI)|(opcode==`OP_AUIPC)|(opcode==`OP_JAL)
                |(opcode==`OP_JALR)|(opcode==`OP_BRANCH)|(opcode==`OP_LOAD)
                |(opcode==`OP_STORE)|(opcode==`OP_OPIMM)|(opcode==`OP_OP)
                |(opcode==`OP_FENCE)|(opcode==`OP_SYSTEM);
  /* M8: OP-IMM 的移位只有 5 位 shamt —— RV32 里 SLLI 要求 inst[31:25]==0,
   * SRLI/SRAI 要求 inst[31:25] ∈ {0, 0x20}（bit30 是算术/逻辑的选择位, bit25
   * 也就是 shamt[5] 必须为 0）。
   * 上一版只核 inst[31:26]（漏掉 bit25），且完全没管 SLLI：官方 rv32mi/shamt
   * 于是过不去 —— `slli a0,a0,32`（0x02051513, bit25=1）不陷入, tohost=7。
   * 这条缺口是**黄金模型先发现的**：同一份程序 ISS 在第 59 条退休处就与核分叉
   * （它按规范判非法指令），归档 results/isco/rv32mi.json。
   * 更早一版还把「f3==1 即非法」写死, 那会让每条 SLLI 都陷入 —— 判据本身错了
   * 的时候, 合规套件比人眼可靠。 */
  wire imm_op_bad = (opcode==`OP_OPIMM) &&
                    ((f3==3'd1 && f7 != 7'h00) ||
                     (f3==3'd5 && f7 != 7'h00 && f7 != 7'h20));
  wire reg_op_bad = (opcode==`OP_OP) && (f7!=7'h00) && (f7!=7'h20) && (f7!=7'h01);
  /* RV32M 的八个 funct3 全部合法 (MUL/MULH/MULHSU/MULHU/DIV/DIVU/REM/REMU)。
   * 早先漏了 4 和 5, rv32um/div 直接以 cause=2 非法指令陷入。 */
  wire m_f3_ok    = 1'b1;   /* f3 是 3bit, 天然 0..7 全覆盖 */
  wire muldiv_bad = (opcode==`OP_OP) && (f7==7'h01) && !m_f3_ok;
  wire sys_bad    = (opcode==`OP_SYSTEM) && (f3==3'd0) &&
                    (sys_code!=12'h000) && (sys_code!=12'h001) &&
                    (sys_code!=12'h302) && (sys_code!=12'h105);
  wire csr_f3_bad = (opcode==`OP_SYSTEM) && (f3!=3'd0) &&
                    (f3!=3'd1) && (f3!=3'd2) && (f3!=3'd3) &&
                    (f3!=3'd5) && (f3!=3'd6) && (f3!=3'd7);
  wire br_f3_bad  = (opcode==`OP_BRANCH) && (f3==3'd2 || f3==3'd3);
  wire ld_f3_bad  = (opcode==`OP_LOAD) && (f3==3'd3 || f3==3'd6);
  wire st_f3_bad  = (opcode==`OP_STORE) && (f3>3'd2);
  /* 只有 JALR 的 [14:12] 是真 funct3。LUI / AUIPC / JAL 那三位属于立即数:
   * 例: auipc t5,0x1000 = 0x00001f17, 其 [14:12] = 1 是 imm[14:12] 而不是
   * funct3 —— 按 JALR 的规矩校验会把任何 imm[14:12]!=0 的 LUI/AUIPC/JAL
   * 全判成非法指令 (实测 rv32ui 卡在 0x8000003c 的 auipc 上)。 */
  wire other_f3_bad = (opcode==`OP_JALR) && (f3 != 3'd0);
  assign illegal_id = (!op_known && !op_custom) || imm_op_bad || reg_op_bad ||
                      muldiv_bad || sys_bad || csr_f3_bad || br_f3_bad ||
                      ld_f3_bad || st_f3_bad || other_f3_bad;

  assign uses_rs1 = (opcode==`OP_OP)|(opcode==`OP_OPIMM)|(opcode==`OP_BRANCH)
                  |(opcode==`OP_LOAD)|(opcode==`OP_STORE)|(opcode==`OP_JALR)
                  |((opcode==`OP_SYSTEM) && f3!=3'd0 && !f3[2])
                  |op_custom;
  assign uses_rs2 = (opcode==`OP_OP)|(opcode==`OP_BRANCH)|(opcode==`OP_STORE)
                  |((opcode==`OP_SYSTEM) && f3!=3'd0 && !f3[2])
                  |op_custom;

  epv32_rf u_rf (.clk(clk), .we(rf_we), .waddr(rf_waddr),
    .wdata(rf_wdata), .raddr1(rs1_f), .rdata1(rf_r1),
    .raddr2(rs2_f), .rdata2(rf_r2));

  always @* begin
    d_reg_write=0; d_mem_read=0; d_mem_write=0; d_is_ldst=0; d_is_md=0; d_is_epv=0;
    d_is_csr=0; d_is_jmp=0; d_is_br=0; d_wr_pc4=0; d_illegal=0; d_jal_is=0;
    d_do_ebreak=0; d_do_ecall=0; d_do_mret=0; d_do_wfi=0;
    d_alu_op=`ALU_ADD; d_a_pc=0; d_a_immu=0; d_b_imm=0; d_md_op=3'd0; d_imm=imm_i;

    if (illegal_id || (!EPV_ENABLE && op_custom)) begin
      d_illegal = 1'b1; d_alu_op = `ALU_PASS;
    end else begin
      case (opcode)
        `OP_LUI:    begin d_reg_write=1; d_a_immu=1; d_imm=imm_u; d_alu_op=`ALU_PASS; end
        `OP_AUIPC:  begin d_reg_write=1; d_a_pc=1; d_b_imm=1; d_imm=imm_u; end
        `OP_JAL:    begin d_reg_write=1; d_is_jmp=1; d_jal_is=1; d_wr_pc4=1;
                            d_a_pc=1; d_b_imm=1; d_imm=imm_j; end
        `OP_JALR:   begin d_reg_write=1; d_is_jmp=1; d_wr_pc4=1; d_b_imm=1; d_imm=imm_i; end
        `OP_BRANCH: begin
          /* 关键: ALU 的两个操作数必须是 rs1 与 rs2 —— 分支比较的是寄存器。
           * 跳转目标走另一条 pc + imm_b 的加法 (br_target), 不借 ALU 的 b 端。
           * 早先这里写了 d_b_imm=1, 于是 BEQ 实际算的是 rs1 - imm_b:
           * 实测让 rv32ui 全部 42 个用例卡死在 reset_vector 的 beqz/jr t5 上
           * (dbg_mcause=0, dbg_mtval=0, mepc=0x80000028)。 */
          d_is_br=1; d_b_imm=0; d_imm=imm_b;
          d_alu_op = f3[2] ? (f3[1] ? `ALU_SLTU : `ALU_SLT) : `ALU_SUB;
        end
        `OP_LOAD:   begin d_reg_write=1; d_mem_read=1; d_is_ldst=1; d_b_imm=1; d_imm=imm_i; end
        `OP_STORE:  begin d_mem_write=1; d_is_ldst=1; d_b_imm=1; d_imm=imm_s; end
        `OP_OPIMM:  begin
          d_reg_write=1; d_b_imm=1; d_imm=imm_i;
          case (f3)
            3'd0: d_alu_op=`ALU_ADD;  3'd1: d_alu_op=`ALU_SLL;
            3'd2: d_alu_op=`ALU_SLT;  3'd3: d_alu_op=`ALU_SLTU;
            3'd4: d_alu_op=`ALU_XOR;  3'd5: d_alu_op=f7[5]?`ALU_SRA:`ALU_SRL;
            3'd6: d_alu_op=`ALU_OR;   3'd7: d_alu_op=`ALU_AND;
            default: d_alu_op=`ALU_ADD;
          endcase
        end
        `OP_OP:     begin
          d_reg_write=1;
          if (f7 == 7'h01) begin d_is_md=1; d_md_op={f3[2],f3[1:0]}; end
          else case (f3)
            3'd0: d_alu_op=f7[5]?`ALU_SUB:`ALU_ADD;
            3'd1: d_alu_op=`ALU_SLL;   3'd2: d_alu_op=`ALU_SLT;
            3'd3: d_alu_op=`ALU_SLTU;  3'd4: d_alu_op=`ALU_XOR;
            3'd5: d_alu_op=f7[5]?`ALU_SRA:`ALU_SRL;
            3'd6: d_alu_op=`ALU_OR;    3'd7: d_alu_op=`ALU_AND;
            default: d_alu_op=`ALU_ADD;
          endcase
        end
        `OP_FENCE:  d_alu_op = `ALU_PASS;
        `OP_SYSTEM: begin
          if (f3 == 3'd0) begin
            d_imm = imm_i;
            if      (sys_code == 12'h000) d_do_ecall  = 1'b1;
            else if (sys_code == 12'h001) d_do_ebreak = 1'b1;
            else if (sys_code == 12'h302) d_do_mret   = 1'b1;
            else                                  d_do_wfi    = 1'b1;
          end else begin
            d_is_csr=1; d_reg_write=1; d_alu_op=`ALU_PASS;
            d_imm = f3[2] ? imm_csr : imm_i;
          end
        end
        `OP_CUSTOM0, `OP_CUSTOM1: begin
          d_is_epv=1; d_b_imm=1; d_imm=imm_i;
          if (opcode == `OP_CUSTOM1)
          d_reg_write = (f7 == `EPV_F7_VDOT8);
          else
            d_reg_write = (f3 == `EPV_F3_XMV) || (f3 == `EPV_F3_CFGR);
        end
        default: d_alu_op = `ALU_PASS;
      endcase
    end
  end

  assign hazard = idex_valid && idex_mem_read && (idex_rd != 5'd0) &&
                  ((idex_rd == rs1_f && uses_rs1) || (idex_rd == rs2_f && uses_rs2));

  // ================================================================ ID/EX
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      idex_valid<=0; idex_reg_write<=0; idex_mem_read<=0; idex_mem_write<=0;
      idex_is_ldst<=0; idex_is_md<=0; idex_is_epv<=0; idex_is_csr<=0;
      idex_is_jmp<=0; idex_is_br<=0; idex_wr_pc4<=0; idex_illegal<=0;
      idex_do_ebreak<=0; idex_do_ecall<=0; idex_do_mret<=0; idex_jal_is<=0;
      idex_alu_op<=`ALU_ADD; idex_a_pc<=0; idex_a_immu<=0; idex_b_imm<=0;
      idex_md_op<=0; idex_f3<=0; idex_f7<=0; idex_opcode<=0;
      idex_rd<=0; idex_rs1<=0; idex_rs2<=0;
      idex_pc<=0; idex_pc4<=0; idex_imm<=0; idex_inst<=0;
      idex_r1d<=0; idex_r2d<=0;
      idex_fixed_target_bad<=0; idex_fixed_target<=0;
    end else if (ex_stall_pipe) begin
      idex_valid   <= idex_valid;              // M2: 冻结, 保持 EX 级指令
    end else if (flush_idex) begin
      idex_valid    <= 1'b0;
      idex_reg_write<= 1'b0; idex_mem_read <= 1'b0; idex_mem_write<= 1'b0;
      idex_is_ldst  <= 1'b0; idex_is_md    <= 1'b0; idex_is_epv   <= 1'b0;
      idex_is_csr   <= 1'b0; idex_is_jmp   <= 1'b0; idex_is_br    <= 1'b0;
      idex_wr_pc4   <= 1'b0; idex_illegal  <= 1'b0;
      idex_do_ebreak<= 1'b0; idex_do_ecall <= 1'b0; idex_do_mret  <= 1'b0;
      idex_jal_is   <= 1'b0;
      idex_pc <= ifid_pc; idex_pc4 <= ifid_pc4; idex_inst <= 32'h00000013;
      idex_fixed_target_bad <= 1'b0; idex_fixed_target <= 32'h0;
    end else begin
      idex_valid    <= ifid_valid;
      idex_reg_write<= d_reg_write; idex_mem_read <= d_mem_read;
      idex_mem_write<= d_mem_write; idex_is_ldst  <= d_is_ldst;
      idex_is_md    <= d_is_md;     idex_is_epv   <= d_is_epv;
      idex_is_csr   <= d_is_csr;    idex_is_jmp   <= d_is_jmp;
      idex_is_br    <= d_is_br;     idex_wr_pc4   <= d_wr_pc4;
      idex_illegal  <= d_illegal;   idex_do_ebreak<= d_do_ebreak;
      idex_do_ecall <= d_do_ecall;  idex_do_mret  <= d_do_mret;
      idex_jal_is   <= d_jal_is;
      idex_alu_op   <= d_alu_op;    idex_a_pc     <= d_a_pc;
      idex_a_immu   <= d_a_immu;    idex_b_imm    <= d_b_imm;
      idex_md_op    <= d_md_op;     idex_f3       <= f3;
      idex_f7       <= f7;          idex_opcode   <= opcode;
      idex_rd       <= rd_f;        idex_rs1      <= rs1_f;
      idex_rs2      <= rs2_f;
      idex_pc       <= ifid_pc;     idex_pc4      <= ifid_pc4;
      idex_imm      <= d_imm;       idex_inst     <= ifid_inst;
      idex_r1d      <= rf_r1;       idex_r2d      <= rf_r2;
      idex_fixed_target_bad <= id_fixed_target_bad;
      idex_fixed_target     <= id_fixed_target;
    end
  end

  // ================================================================ EX
  assign fwd1 = (exmem_valid && exmem_reg_write && exmem_rd != 5'd0 &&
                 exmem_rd == idex_rs1) ? exmem_result
            : (memwb_valid && memwb_reg_write && memwb_rd != 5'd0 &&
                 memwb_rd == idex_rs1) ? memwb_wdata
            : idex_r1d;
  assign fwd2 = (exmem_valid && exmem_reg_write && exmem_rd != 5'd0 &&
                 exmem_rd == idex_rs2) ? exmem_result
            : (memwb_valid && memwb_reg_write && memwb_rd != 5'd0 &&
                 memwb_rd == idex_rs2) ? memwb_wdata
            : idex_r2d;

  assign alu_a = idex_a_pc ? idex_pc : (idex_a_immu ? idex_imm : fwd1);
  assign alu_b = idex_b_imm ? idex_imm : fwd2;

  epv32_alu u_alu (.op(idex_alu_op), .a(alu_a), .b(alu_b), .y(alu_y));

  epv32_muldiv #(.MUL_IMPL(MUL_IMPL)) u_md (.clk(clk), .rst_n(rst_n),
    .i_valid(idex_valid && idex_is_md), .i_op(idex_md_op),
    .i_a(fwd1), .i_b(fwd2), .o_result(md_result), .o_done(md_done),
    .o_busy(md_busy));

  /* EPV_ENABLE=0 时**不例化**向量单元 (generate 门控): 基线面积档必须是
   * 「没有扩展」的那颗核。此前改成「恒例化 + i_valid 门控」, 结果是两档面积
   * 同构 (Yosys 2656 vs 2657 cells, 各 37 个 $mul) —— 扩展增量归零, 面积
   * 口径失效。非法 CUSTOM 指令由 ID 级 illegal 路径精确陷入, 不依赖本模块。
   * EPV_ENABLE=1 档的全部接线与行为不变。 */
  generate if (EPV_ENABLE != 0) begin : G_EPV
  epv32_epv #(.MEM_SYNC(MEM_SYNC), .DOT_LANES(DOT_LANES),
             .REQ_LANES(REQ_LANES), .MUL_IMPL(MUL_IMPL),
             .EPV_TMAC_ENABLE(EPV_TMAC_ENABLE),
             .WBUF0_BASE(WBUF0_BASE), .WBUF0_END(WBUF0_END),
             .WBUF1_BASE(WBUF1_BASE), .WBUF1_END(WBUF1_END),
             .WBUF2_BASE(WBUF2_BASE), .WBUF2_END(WBUF2_END),
              .WBUF3_BASE(WBUF3_BASE), .WBUF3_END(WBUF3_END)) u_epv (.clk(clk), .rst_n(rst_n),
    .i_valid(idex_valid && idex_is_epv),
    .i_is_c0(idex_opcode == `OP_CUSTOM0),
    .i_f3(idex_f3), .i_f7(idex_f7), .i_rd(idex_rd), .i_rs1f(idex_rs1),
    .i_rs2f(idex_rs2), .i_gpr1(fwd1), .i_gpr2(fwd2), .i_imm(idex_imm[11:0]),
      .i_trap_block(epv_mem_fault), .i_mem_allow(epv_mem_allow),
      .i_prof_reset(epv_prof_reset),
      .o_mem_req(epv_mreq), .o_mem_start(epv_mem_start),
      .o_mem_addr(epv_maddr), .o_mem_we(epv_mwe),
      .o_mem_wdata(epv_mwdata), .i_mem_rdata(i_dmem_rdata),
      .i_mem_grant(epv_grant), .o_xres(epv_xres), .o_xwr(epv_xwr),
      .o_done(epv_done), .o_busy(epv_busy), .o_illegal(epv_illegal),
      .o_vcfg(epv_vcfg), .o_v0(epv_v0), .o_vrf_wr(epv_vrf_wr),
      .o_vcfg_wr(epv_vcfg_wr),
      .o_vd(epv_vd), .o_vres(epv_vres), .o_vcfg_nxt(epv_vcfg_nxt),
      .o_prof_mem_words(epv_prof_mem_words), .o_prof_dot_ops(epv_prof_dot_ops),
      .o_prof_mac_ops(epv_prof_mac_ops),
      .o_prof_active_lanes(epv_prof_active_lanes),
      .o_prof_total_lanes(epv_prof_total_lanes),
      .o_prof_stall_cycles(epv_prof_stall_cycles), .o_prof_traps(epv_prof_traps));
  end else begin : G_NOEPV
    assign epv_xres = 32'h0;   assign epv_xwr = 1'b0;   assign epv_done = 1'b0;
    assign epv_busy = 1'b0;    assign epv_illegal = 1'b0;
    assign epv_mreq = 1'b0;    assign epv_mem_start = 1'b0;
    assign epv_maddr = 32'h0;  assign epv_mwe = 1'b0;   assign epv_mwdata = 32'h0;
    assign epv_vcfg = 32'h0;   assign epv_v0 = 128'h0;  assign epv_vrf_wr = 1'b0;
    assign epv_vcfg_wr = 1'b0;
    assign epv_vd = 5'h0;      assign epv_vres = 128'h0;
    assign epv_vcfg_nxt = 32'h0;
    assign epv_prof_mem_words = 32'h0;   assign epv_prof_dot_ops = 32'h0;
    assign epv_prof_mac_ops = 32'h0;     assign epv_prof_active_lanes = 32'h0;
    assign epv_prof_total_lanes = 32'h0; assign epv_prof_stall_cycles = 32'h0;
    assign epv_prof_traps = 32'h0;
  end endgenerate

  // ---- 地址与条件
  /* MEM_SYNC 档的撞口信号 (EX load 撞上 MEM 级写/读或跨字读高字预取，
   * 同一条数据口地址线只能服务一个消费者); sync_ls_wait 在 ex_stall 里使用。 */
  wire sync_wires_store = (MEM_SYNC != 0) && memop_in_mem && exmem_mem_write;
  wire sync_wires_read  = (MEM_SYNC != 0) && memop_in_mem && exmem_mem_read;
  wire sync_wires_xload = (MEM_SYNC != 0) && memop_in_mem && m_cross && !mem_x_phase;
  wire sync_ls_wait     = (MEM_SYNC != 0) && idex_valid && idex_mem_read
                          && (sync_wires_store || sync_wires_read || sync_wires_xload);

  /* MEM_SYNC 档: load 因撞口在 EX 多等的几拍里, 它的 EX 级前递源
   * (memwb/exmem) 会被更年轻的指令流走, alu_y 漂回旧寄存器值
   * (实测 rv32ui/sb: lb 的地址漂成上一用例写下的 a2)。load 进 EX 的第一拍
   * 把地址快照下来 (那时前递仍新鲜), 之后只要它还在 EX 就呈现快照。
   * mem_addr 定义成这份有效地址, 陷入判定 / PMP / 跨字 / 总线呈现自动一致;
   * store 不经过这条等待路径, 走原路径不受影响。 */
  /* 快照只服务「被撞口拉长过 EX 的那条 load」: 单拍 load 与背靠背的下一条
   * load 必须继续用组合 alu_y —— 旧写法把上一条 load 的快照带给了下一条,
   * 第二个 lbu 呈现第一个的地址, 读回同一条数据 (实测 epv_selftest 的
   * ref_dot16 从第 3 对起 va/vb 读成同一个值)。 */
  reg  [31:0] ls_addr_q;
  reg         ls_held_q;
  wire        ls_in_ex = idex_valid && idex_mem_read;
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      ls_addr_q <= 32'h0; ls_held_q <= 1'b0;
    end else begin
      if (ls_in_ex) begin
        if (sync_ls_wait && !ls_held_q) begin
          ls_addr_q <= alu_y;          /* 等待第一拍: 前递仍新鲜 */
          ls_held_q <= 1'b1;
        end else if (!sync_ls_wait) begin
          ls_held_q <= 1'b0;           /* 本条离开 EX, 下一条不得沿用快照 */
        end
      end else begin
        ls_held_q <= 1'b0;             /* 离开 EX 即作废 */
      end
    end
  end
  assign mem_addr  = (MEM_SYNC != 0) ? ((ls_in_ex && ls_held_q) ? ls_addr_q : alu_y)
                                     : alu_y;
  assign br_target = idex_fixed_target;
  assign jr_target = (idex_jal_is ? idex_fixed_target : (fwd1 + idex_imm))
                     & 32'hFFFF_FFFE;
  /* 分支条件走专用并行比较器, 不再经过通用 ALU 的运算选择与 32bit
   * 结果复用。ALU 仍为非分支指令保留; 这样不改变任何分支语义, 只把
   * 「条件 -> trap/redirect」从最长的算术路径上摘下来。 */
  wire br_eq_fast = (fwd1 == fwd2);
  wire br_lt_s_fast = ($signed(fwd1) < $signed(fwd2));
  wire br_lt_u_fast = (fwd1 < fwd2);
  wire br_lt_fast = ((idex_f3 == 3'd4) || (idex_f3 == 3'd5))
                    ? br_lt_s_fast : br_lt_u_fast;
  wire cond_take = (idex_f3==3'd0) ?  br_eq_fast :
                   (idex_f3==3'd1) ? ~br_eq_fast :
                   (idex_f3==3'd2) ?  br_eq_fast :
                   (idex_f3==3'd3) ? ~br_eq_fast :
                   (idex_f3==3'd4) ?  br_lt_fast :
                   (idex_f3==3'd5) ? ~br_lt_fast :
                   (idex_f3==3'd6) ?  br_lt_fast :
                                     ~br_lt_fast;
  wire c_ld = idex_valid && idex_mem_read;
  wire c_st = idex_valid && idex_mem_write;

  /* M2 + M6: 前端冻结与「不许中途重定向」这一条线共用。mem_hold 只在跨字访问
   * 的第一拍为 1 —— 那一拍既不提交新指令, 也不让 EX/MEM 里的访问被顶掉。 */
  /* MEM_SYNC 档的 sync_ls_wait (声明在「地址与条件」段): EX 级 load 的地址
   * 呈现拍撞上 MEM 级写提交或跨字读高字预取时多等一拍 —— 这不是纯资源等待,
   * 写提交拍采到的会是写后新值或错地址, 语义上 load 本来就必须排在更老的
   * 写提交之后, 挡一拍同时解决两个问题。等待期间的地址漂移由 ls_addr_q
   * 快照兜住。 */
  assign ex_stall_front  = (idex_is_md && md_busy) ||
                          (idex_is_epv && epv_busy && !epv_mem_fault) ||
                          epv_pre_hold || mem_hold || sync_ls_wait;
  assign ex_stall_pipe   = (idex_is_md && md_busy) ||
                          (idex_is_epv && epv_busy && !epv_mem_fault) ||
                          epv_pre_hold || mem_hold || sync_ls_wait;
  assign ex_stall_commit = (idex_is_md && md_busy) ||
                          (idex_is_epv && epv_busy && !epv_mem_fault) ||
                          epv_pre_hold || mem_hold || sync_ls_wait;
  assign ex_stall        = ex_stall_commit;

  /* 对齐要求按访问宽度分三档, funct3 分组不能凭位序:
   *   1 字节: LB=0, LBU=4, SB=0      -> 无对齐要求
   *   2 字节: LH=1, LHU=5, SH=1      -> 只需 2 字节对齐 (看 addr[0])
   *   4 字节: LW=2, SW=2             -> 需 4 字节对齐 (看 addr[1:0])
   *     (SW 与 LW 共用 funct3=2, 由读/写区分; 本文件早期注释写成 SW=6,
   *      那个编码不存在 —— 它曾让 m_widen 选错支, 见 MEM 级同一段注释)
   * 之前把 LHU(5) 和 LW(2) 划进了同一档, rv32ui/lhu 的
   * 「lhu a4,2(sp)」直接以 cause=4 陷入; ld_st / st_ld 里也各撞一次。 */
  wire ma_half = (idex_f3==3'd1) && mem_addr[0];
  wire ma_word = (idex_f3==3'd2) && (mem_addr[1:0] != 2'b00);
  wire misaligned = (c_ld || c_st) && (ma_half || ma_word);
  /* M6: 要不要「陷入」由参数决定; 检测本身两档都要算, 因为 =0 档仍要精确报
   * cause 4/6。=1 档下这条线不再进异常或mux, 改由 MEM 拆两拍处理。 */
  wire        epv_ma_fault;
  wire ma_trap = (SUPPORT_UNALIGNED == 0) && misaligned;
  /* 跨越判断只看「访问对象是否出得了一个字」: 起始字节 + 宽度 > 4。
   * 宽度按 funct3 分档, 不许按位序猜 (见上面 LHU 的教训)。 */
  wire [2:0] x_wb = (idex_f3==3'd2)                   ? 3'd4
                  : (idex_f3==3'd1 || idex_f3==3'd5) ? 3'd2 : 3'd1;
  wire       x_cross = (c_ld || c_st) && (SUPPORT_UNALIGNED != 0) &&
                       (({2'b00, mem_addr[1:0]} + {1'b0, x_wb}) > 4'd4);
  wire [31:0] x_hi_addr = {mem_addr[31:2] + 30'd1, 2'b00};
  /* 两半都必须存在, 否则整条访问按「访问错误」陷入, mtval 仍是原始地址 ——
   * 规范里这是「本次访问做不到」, 不是「做到一半」。 */
  wire x_bound  = x_cross && !addr_ok(x_hi_addr);
  /* M9: PMP 违例折进**同一条** bus_err, 不新增陷入源 (3.2 节那条「全核只有
   * 一个陷入源」是已经过穷举验证的结构)。规范里 PMP 违例的原因码本来就是
   * load access fault(5) / store access fault(7), 与「地址不存在」同一个出口、
   * 同一个 mtval=访存地址, 所以这里不需要在 cause mux 里加新的分支。 */
  wire pmp_rd_deny, pmp_wr_deny;
  /* 同步板级档的 LVB/SVB 四字预检: 对齐、地址图、PMP 任一失败都在首笔
   * 总线访问前陷入; 异步认证档保持原行为。 */
  wire [31:0] epv_base = fwd1;
  wire        epv_mem_rd = epv_mem_start && (idex_f3 == `EPV_F3_LVB);
  wire        epv_mem_wr = epv_mem_start && (idex_f3 == `EPV_F3_SVB);
  wire        epv_ma_pre = epv_mem_start && (epv_base[1:0] != 2'b00);
  wire        epv_bus_pre = epv_mem_start &&
                    ((!addr_ok(epv_base) || !addr_ok(epv_base + 32'd4) ||
                      !addr_ok(epv_base + 32'd8) || !addr_ok(epv_base + 32'd12)) ||
                     pmp_rd_deny || pmp_wr_deny);
  wire        epv_ma_trap = epv_pre_valid_q && epv_pre_ma_q;
  wire        epv_bus_err = epv_pre_valid_q && epv_pre_bus_q;
  assign epv_ma_fault = (MEM_SYNC == 0) ? epv_ma_pre : epv_ma_trap;
  assign epv_mem_fault = (MEM_SYNC == 0) ? (epv_ma_pre || epv_bus_pre)
                                         : (epv_ma_trap || epv_bus_err);
  assign epv_pre_hold = (MEM_SYNC != 0) && epv_mem_start && !epv_pre_valid_q;
  assign epv_mem_allow = (MEM_SYNC == 0) || epv_pre_valid_q;
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      epv_pre_valid_q <= 1'b0; epv_pre_ma_q <= 1'b0; epv_pre_bus_q <= 1'b0;
    end else if (epv_pre_hold) begin
      epv_pre_valid_q <= 1'b1;
      epv_pre_ma_q <= epv_ma_pre;
      epv_pre_bus_q <= epv_bus_pre;
    end else if (!epv_mem_start) begin
      epv_pre_valid_q <= 1'b0;
    end
  end
  wire bus_err    = ((c_ld || c_st) &&
                    (!addr_ok(mem_addr) || x_bound || pmp_rd_deny || pmp_wr_deny))
                    || epv_bus_err || epv_ma_fault || ((MEM_SYNC == 0) && epv_bus_pre);
  wire fetch_err  = idex_valid && !addr_ok(idex_pc);
  /* 只有分支真的会跳时目标地址才进入控制流; 不跳的分支不该因为目标恰好
   * 落在非法地址而陷入 (此前无条件判, 与规范不符)。 */
  /* M7: IALIGN=32 的指令地址非对齐检查。jalr 已经把 bit0 按规范清掉了, 所以
   * 剩下唯一可能越界的位是 bit1 —— 实测(改前)核只判地址图范围, 于是
   * 「跳到 mis_fn+2」不陷入, 而是按字取回对齐那条指令、同时把 +2 这个地址
   * 当 PC 参与 auipc 计算, 结果 la a0,mis_flag 算偏 2 字节, 把值写进了
   * mis_flag+2 (归档 results/sim/misalign_bisect_pre_m7.json 的 uart 行
   * "C2 flag=11ce0000")。规范要的是 cause 0, 现在就是。
   * 分支只在真的跳时判 (见上一行注释); JAL 的目标走 jr_err 同一条式子。 */
  wire br_err     = idex_valid && idex_is_br && cond_take &&
                    idex_fixed_target_bad;
  wire jr_err     = idex_valid && idex_is_jmp &&
                    (idex_jal_is ? idex_fixed_target_bad
                                 : (!addr_ok(jr_target) || jr_target[1]));
  wire epv_bad    = idex_valid && idex_is_epv && epv_illegal;
  wire sys_exc    = idex_valid && (idex_do_ebreak || idex_do_ecall);
  wire ill_exc    = idex_valid && (idex_illegal || epv_bad);

  reg [4:0]  c_cause;
  reg [31:0] c_tval;
  always @* begin
    if (ill_exc)            begin c_cause=`EXC_ILLEGAL; c_tval=idex_inst; end
    else if (fetch_err)     begin c_cause=`EXC_IAF;     c_tval=idex_pc;   end
    else if (br_err)        begin c_cause=5'd0;         c_tval=br_target; end
    else if (jr_err)        begin c_cause=5'd0;         c_tval=jr_target; end
    else if (idex_do_ebreak)begin c_cause=`EXC_IBREAK;  c_tval=idex_pc;   end
    else if (idex_do_ecall) begin c_cause=`EXC_ECM;     c_tval=32'h0;     end
    else if (ma_trap)       begin c_cause=(c_ld || epv_mem_rd)?`EXC_LAMF:`EXC_SAMF;
                                  c_tval=epv_ma_fault ? epv_base : mem_addr; end
    else                    begin c_cause=(c_ld || epv_mem_rd)?`EXC_LAF:`EXC_SAF;
                                  c_tval=epv_mem_start ? epv_base : mem_addr; end
  end
  assign exc_cause = c_cause;
  assign exc_tval  = c_tval;

  assign ex_exc   = idex_valid && (ill_exc || fetch_err || br_err || jr_err ||
                                   sys_exc || ma_trap || bus_err) && !ex_stall_commit;
  assign irq_now  = csr_irq_any && idex_valid && !ex_stall_commit && !ex_exc;
  assign trap_fire= ex_exc || irq_now;
  assign mret_go  = idex_valid && idex_do_mret && !ex_exc && !irq_now && !ex_stall_commit;
  /* 异常入口取屏蔽过低两位的 mtvec_base: mtvec[1:0] 是模式域, 原值直接当
   * 地址用会把模式位漏进向量地址 (黄金 ISS 独立指出)。 */
  assign trap_target = irq_now ? csr_irq_target : csr_mtvec_base;

  assign branch_take = idex_valid && idex_is_br  && cond_take && !trap_fire && !ex_stall_commit;
  assign jump_take   = idex_valid && idex_is_jmp && !trap_fire && !ex_stall_commit;
  assign redirect    = trap_fire || mret_go || branch_take || jump_take;

  assign ex_result = idex_is_md  ? md_result
                   : idex_is_epv ? epv_xres
                   : idex_is_csr ? csr_rdata
                   : idex_wr_pc4 ? idex_pc4
                   : idex_a_immu ? idex_imm
                   : alu_y;

  assign ex_commit = idex_valid && !ex_stall_commit && !trap_fire && !mret_go;

  wire [31:0] csr_mtvec_mux;
  wire [4:0]  irq_cause = i_irq_ext ? `IRQ_M_EXT_NUM
                          : (i_irq_timer ? 5'd7 : 5'd3);

  // M9: 「这一拍 EX 里的 CSR 指令是不是在写 mcycle/minstret (含高位别名)」
  //      —— 只有这四个地址需要抑制自增; cycle/instret (0xC00/0xC02) 是只读镜像,
  //      写被 CSR 模块忽略, 因此也不该抑制任何自增。
  //
  //      为什么把 minstret 的自增点从 WB 挪到**提交点 (EX)**: 实测
  //      (results/sim/micro_bisect.json 的 C4, commit=106) 抓到一条真顺序 bug ——
  //      写入在 EX、自增在 WB, 于是 `csrw minstret,-1` 与 `csrw minstreth,-1`
  //      之间退休的那条 `li` 会把已经写成 0xFFFF_FFFF 的**低位**先翻成 0
  //      并把这个进位丢掉 (同一拍里 `minstret[63:32] <= nxt` 覆盖了进位)。
  //      读到的就是 lo=0(看着像对) 而 hi=0xFFFF_FFFF。改成在提交点计数之后,
  //      同一条指令的「写」与「自增」在同一拍、且互斥, 两条计数器写之间
  //      不再可能插进别人的自增。
  //      口径变化要写进正文: 本核 minstret 数的是「已提交的指令数」,
  //      读它的那条指令自己不计、它后面更年轻的指令也还没计。
  wire [11:0] csr_addr_ex = idex_inst[31:20];
  wire        csr_cnt_wr  = csr_wr_now &&
      (csr_addr_ex == 12'hB00 || csr_addr_ex == 12'hB80 ||
       csr_addr_ex == 12'hB02 || csr_addr_ex == 12'hB82);
  wire        csr_prof_rst = csr_wr_now && (csr_addr_ex == 12'h7C8);
  assign epv_prof_reset = csr_prof_rst &&
                          (idex_f3[2] ? idex_rs1[0] : fwd1[0]);

  // M9: PMP 判定结果的线在上面 bus_err 旁边声明 (两处真源必然各自演化)。

  epv32_csr #(.IMPID(IMPID), .PMP_N(4)) u_csr (
    .clk(clk), .rst_n(rst_n),
    .i_csr_en(idex_valid && idex_is_csr && !ex_stall_commit),
    .i_csr_op(idex_f3[1:0]), .i_csr_imm(idex_f3[2]),
    .i_addr(idex_inst[31:20]),
    .i_wdata(idex_f3[2] ? {27'b0, idex_rs1} : fwd1),
    .o_rdata(csr_rdata), .o_wr(csr_wr_now),
    .o_mtvec(csr_mtvec_mux), .o_mtvec_base(csr_mtvec_base),
    .o_mepc(csr_mepc_w), .o_mie(csr_mie),
    .o_dbg_mtval(csr_dbg_mtval), .o_dbg_mcause(csr_dbg_mcause),
    .i_trap(trap_fire), .i_cause(irq_now ? irq_cause : exc_cause),
    .i_is_irq(irq_now),
    .i_trap_pc(idex_pc), .i_tval(irq_now ? 32'h0 : exc_tval), .i_mret(mret_go),
    .i_irq_timer(i_irq_timer), .i_irq_soft(i_irq_soft), .i_irq_ext(i_irq_ext),
    .o_irq_any(csr_irq_any), .o_irq_target(csr_irq_target),
    .o_mret_target(csr_mret_target),
    .i_inst_retired(ex_commit && !csr_cnt_wr), .i_clk_tick(1'b1),
    .i_vcfg(epv_vcfg), .o_mcycle(csr_mcycle), .o_minstret(csr_minstret),
    .i_vrf_wr(epv_vrf_wr), .i_vcfg_wr(epv_vcfg_wr),
    .i_epv_prof_mem_words(epv_prof_mem_words),
    .i_epv_prof_dot_ops(epv_prof_dot_ops), .i_epv_prof_mac_ops(epv_prof_mac_ops),
    .i_epv_prof_active_lanes(epv_prof_active_lanes),
    .i_epv_prof_total_lanes(epv_prof_total_lanes),
    .i_epv_prof_stall_cycles(epv_prof_stall_cycles), .i_epv_prof_traps(epv_prof_traps),
    .i_pmp_a0(epv_mem_start ? epv_base : mem_addr),
    .i_pmp_a1(epv_mem_start ? epv_base + 32'd4 : x_hi_addr),
    .i_pmp_a2(epv_base + 32'd8), .i_pmp_a3(epv_base + 32'd12),
    .i_pmp_a1_en(x_cross || epv_mem_start),
    .i_pmp_a2_en(epv_mem_start), .i_pmp_a3_en(epv_mem_start),
    .i_pmp_rd_en(c_ld || epv_mem_rd), .i_pmp_wr_en(c_st || epv_mem_wr),
    .o_pmp_rd_deny(pmp_rd_deny), .o_pmp_wr_deny(pmp_wr_deny));

  // ---- PC 更新
  wire [31:0] pc_next = redirect   ? (trap_fire ? trap_target
                                    : mret_go  ? csr_mret_target
                                    : jump_take ? jr_target : br_target)
                : fetch_hold ? pc : pc + 32'd4;

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) pc_q <= `ADDR_RAM_BASE;
    else        pc_q <= pc_next;
  end

  // ================================================================ EX/MEM
  assign memop_in_mem = exmem_valid && (exmem_mem_read || exmem_mem_write);
  assign epv_grant    = epv_mreq && !memop_in_mem;

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      exmem_valid<=0; exmem_reg_write<=0; exmem_mem_read<=0;
      exmem_mem_write<=0; exmem_rd<=0; exmem_f3<=0; exmem_result<=0;
      exmem_rs2<=0; exmem_addr<=0; exmem_pc<=0;
    end else if (mem_hold) begin
      /* 跨字访问的第一拍: EX/MEM 必须原地不动, 否则访存指令会被 EX 里那条
       * 冻结住的指令顶掉 (ex_commit 此时已被 ex_stall 压成 0)。 */
      exmem_valid     <= exmem_valid;
      exmem_reg_write <= exmem_reg_write;
      exmem_mem_read  <= exmem_mem_read;
      exmem_mem_write <= exmem_mem_write;
      exmem_rd        <= exmem_rd;
      exmem_f3        <= exmem_f3;
      exmem_result    <= exmem_result;
      exmem_rs2       <= exmem_rs2;
      exmem_addr      <= exmem_addr;
      exmem_pc        <= exmem_pc;
    end else begin
      exmem_valid     <= ex_commit;
      exmem_reg_write <= ex_commit && idex_reg_write;
      exmem_mem_read  <= ex_commit && idex_mem_read;
      exmem_mem_write <= ex_commit && idex_mem_write;
      exmem_rd        <= idex_rd;
      exmem_f3        <= idex_f3;
      exmem_result    <= ex_result;
      exmem_rs2       <= fwd2;
      exmem_addr      <= mem_addr;
      exmem_pc        <= idex_pc;
    end
  end

  // ================================================================ MEM
  /* ---- M6: 非对齐访问拆成两次对齐访问 ------------------------------------ */
  wire [1:0]  m_off   = exmem_addr[1:0];
  /* 宽度只看 funct3 的低两位与 LHU 那一档: SW 与 LW 共用 funct3=2, 靠
   * 读/写信号区分, **没有 funct3=6 这种访存编码** (第一版把 SW 记成 6,
   * 于是 m_widen 落进「只搬 rs2[7:0]」那一支, sw 非对齐时只写出一个字节,
   * 实测 ma_data test_48 tohost=97)。 */
  wire [2:0]  m_wb    = (exmem_f3==3'd2)            ? 3'd4
                      : (exmem_f3==3'd1 || exmem_f3==3'd5) ? 3'd2 : 3'd1;
  wire        m_active = exmem_valid && (exmem_mem_read || exmem_mem_write);
  assign m_cross  = m_active && (SUPPORT_UNALIGNED != 0) &&
                    (({2'b00, m_off} + {1'b0, m_wb}) > 4'd4);
  assign mem_hold = m_cross && !mem_x_phase;

  wire [31:0] m_word0 = {exmem_addr[31:2], 2'b00};
  wire [31:0] m_word1 = m_word0 + 32'd4;
  wire [6:0]  m_sh    = {2'b00, m_off, 3'b000};           // 8*off, 0..24
  wire [6:0]  m_wb8   = {1'b0, m_wb, 3'b000};             // 8*宽度: 8/16/32
  /* 写侧: 把操作数按字节通道摆进一个 64bit 窗口, 低字/高字各取一半。
   * 这条式子对**对齐**访问退化得与旧写法逐项相同 (SB off=2 -> wdata=rs2<<16,
   * be=0100; SH off=2 -> be=1100; SW -> be=1111 且不移位), 所以两档共用一条
   * 数据通路, 不存在"对齐走老路、非对齐走新路"这种两套真源。 */
  wire [63:0] m_widen = (exmem_mem_read) ? 64'd0            /* 读侧不用它 */
                      : (exmem_f3==3'd2) ? {32'b0, exmem_rs2}
                      : (exmem_f3==3'd1) ? {48'b0, exmem_rs2[15:0]}
                      :                    {56'b0, exmem_rs2[7:0]};
  wire [63:0] m_val64 = m_widen << m_sh;
  wire [63:0] m_lmask = {64{1'b1}} >> (7'd64 - m_wb8);
  wire [63:0] m_be64  = m_lmask << m_sh;
  /* m_be64 的「1」站在**位**通道上, 而 o_dmem_be 一位代表一个字节通道 ——
   * 直接把 m_be64[3:0] 接出去只有 off=0 的访问侥幸正确 (SB@+1 会得到 be=0,
   * 实测 rv32ui/ma_data test_46 的 sh 写空)。必须按字节归约。 */
  wire [3:0]  m_be0   = { |m_be64[31:24], |m_be64[23:16],
                          |m_be64[15:8],  |m_be64[7:0]  };
  wire [3:0]  m_be1   = { |m_be64[63:56], |m_be64[55:48],
                          |m_be64[47:40], |m_be64[39:32] };
  /* 读侧: 一律「把被取对象挪到窗口最低字节, 再按 off=0 扩展」。
   * 不跨字时高、低两半填同一个字, 于是 SB/LB 在 off=1/3、LH 在 off=1 这些
   * 「字内非对齐但不跨界」的情形也走同一条式子 —— 旧的 ld_ext(off) 只认
   * off[1], 半字取的是 d[15:0]/d[31:16], 对 lh @ +1 会读成 0x0100 而不是
   * 0x0201 (rv32ui/ma_data test_1 实测 tohost=3)。 */
  wire [63:0] m_win     = m_cross ? {i_dmem_rdata, mem_x_lo}
                                  : {i_dmem_rdata, i_dmem_rdata};
  wire [63:0] m_shift64 = m_win >> m_sh;
  wire [31:0] m_rdata   = m_shift64[31:0];

  /* 数据口地址呈现 (MEM_SYNC 档): BRAM 在每拍末尾采样地址线, 「下一拍要谁的
   * 数据」谁的地址就必须本拍挂线。优先级:
   *   1) MEM 级写提交拍 —— 地址必须是写地址 (本拍末写进 BRAM);
   *   2) MEM 级跨字读第一拍 —— 下一拍要用高字, 本拍预挂 m_word1;
   *   3) MEM 级普通读 —— 保持 exmem_addr，不能被下一条 EX 指令覆盖；
   *   4) 其余拍挂 EX 级地址: load 首拍滞后一拍、EPV 搬运字走 epv_maddr。
   * 异步档保持原样: 地址挂 MEM 级、数据当拍组合读。 */
  wire        sync_ex_rd = (MEM_SYNC != 0) && idex_valid && idex_mem_read;
  wire [31:0] sync_daddr = sync_wires_store ? (mem_x_phase ? m_word1 : m_word0)
                         : sync_wires_xload ? m_word1
                         : (epv_mreq && epv_grant) ? epv_maddr
                         : (memop_in_mem && exmem_mem_read) ? (mem_x_phase ? m_word1 : exmem_addr)
                         : mem_addr;
  assign o_dmem_en    = (MEM_SYNC != 0)
                          ? (memop_in_mem || (epv_mreq && epv_grant) || sync_ex_rd)
                          : (memop_in_mem || (epv_mreq && epv_grant));
  assign o_dmem_addr  = (MEM_SYNC != 0) ? sync_daddr
                          : (memop_in_mem ? (mem_x_phase ? m_word1 : m_word0) : epv_maddr);
  assign o_dmem_we    = (memop_in_mem && exmem_mem_write) || (epv_mwe && epv_grant);
  assign o_dmem_wdata = memop_in_mem ? (mem_x_phase ? m_val64[63:32] : m_val64[31:0])
                                     : epv_mwdata;
  assign o_dmem_be    = memop_in_mem ? (mem_x_phase ? m_be1 : m_be0)
                                     : 4'b1111;

  wire [31:0] mem_load = exmem_mem_read
                       ? ld_ext(exmem_f3[2:0], 2'b00, m_rdata)
                       : exmem_result;

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      mem_x_phase <= 1'b0; mem_x_lo <= 32'd0;
    end else if (m_cross && !mem_x_phase) begin
      mem_x_phase <= 1'b1;
      mem_x_lo    <= i_dmem_rdata;          // 低字留到下一拍拼接用
    end else if (mem_x_phase) begin
      mem_x_phase <= 1'b0;
    end
  end

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      memwb_valid<=0; memwb_reg_write<=0; memwb_rd<=0; memwb_wdata<=0;
      memwb_mem_write<=0; memwb_be<=0; memwb_addr<=0; memwb_raw<=0; memwb_pc<=0;
    end else if (mem_hold) begin
      /* 第一拍向下游注入气泡: 否则 WB 会把同一条指令退休两次
       * (退休轨迹与 minstret 都会翻倍, tohost 回读也会看到重复写)。 */
      memwb_valid<=0; memwb_reg_write<=0; memwb_rd<=0; memwb_wdata<=0;
      memwb_mem_write<=0; memwb_be<=0; memwb_addr<=0; memwb_raw<=0; memwb_pc<=0;
    end else begin
      memwb_valid     <= exmem_valid;
      memwb_reg_write <= exmem_reg_write;
      memwb_rd        <= exmem_rd;
      memwb_wdata     <= mem_load;
      memwb_mem_write <= exmem_mem_write;
      /* 退休轨迹记的是「这条指令按语义写了哪几个字节通道」—— 两半的并集,
       * 地址仍是原始(可能非对齐)地址。总线上当拍看到的是分开的两次写。 */
      memwb_be        <= (m_be0 | m_be1) & {4{exmem_mem_write}};
      memwb_addr      <= exmem_addr;
      memwb_raw       <= exmem_rs2;
      memwb_pc        <= exmem_pc;
    end
  end

  // ================================================================ WB
  assign rf_we    = memwb_valid && memwb_reg_write && (memwb_rd != 5'd0);
  assign rf_waddr = memwb_rd;
  assign rf_wdata = memwb_wdata;

  assign o_tr_valid = memwb_valid;
  assign o_tr_pc    = memwb_pc;
  assign o_tr_rd    = memwb_rd;
  assign o_tr_wdata = memwb_wdata;
  assign o_tr_regwr = rf_we;
  assign o_tr_memwr = memwb_mem_write;
  assign o_tr_addr  = memwb_addr;
  assign o_tr_mdata = memwb_raw;
  assign o_tr_mbe   = memwb_be;

  // ---- EPV 轨迹投影: 全是组合直通, 不进时序路径, 综合封装不接。
  // E 行 = EPV 完成拍 (o_done) 的向量号/写值/vcfg; B 行 = SVB 总线写拍;
  // 陷入目标与 o_dbg_* 同拍 (trap_fire 时刻的 trap_target)。
  assign o_epv_vd      = epv_vd;
  assign o_epv_vres    = epv_vres;
  assign o_epv_vcfg    = epv_vcfg_nxt;   /* 完成拍的"指令后 vcfg" */
  assign o_epv_vcfg_wr = epv_vcfg_wr;
  assign o_epv_baddr   = epv_maddr;
  assign o_epv_bwdata  = epv_mwdata;
  assign o_epv_bwe     = epv_mwe && epv_mreq && epv_grant;
  assign o_epv_vwr     = epv_vrf_wr;
  assign o_epv_done    = epv_done && idex_valid && idex_is_epv;
  assign o_epv_pc      = idex_pc;
  assign o_trap_target = trap_target;

  // ================================================================ 结构不变式
  /* 只在仿真那一臂 (`DEFV_ASSERTIONS) 下装载; 综合与两档 lint 看不到这一行,
   * 所以面积/周期读数与本节无关 —— 这一句是可核的: 不带该宏重跑 lint, 判据
   * 逐位不变 (flow/assert_selfcheck.py 的 LINT_UNAFFECTED 臂)。 */
`ifdef EPV_ASSERTIONS
  `include "epv32_assert_core.vh"
`endif

  wire _unused = &{1'b0, md_done, epv_xwr, epv_done, epv_vrf_wr, epv_v0,
                   csr_wr_now, d_do_wfi, uses_rs2, 1'b0};

endmodule
