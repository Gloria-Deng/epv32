OUTPUT_ARCH( "riscv" )
ENTRY(_start)

/* PYNQ-Z2 使用片上 48 KiB RAM，由 32 KiB 和 16 KiB 两个存储区组成。 */
MEMORY
{
  RAM (rwx) : ORIGIN = 0x80000000, LENGTH = 48K - (DEFINED(__host_feature_bytes) ? __host_feature_bytes : 0)
}

SECTIONS
{
  .text.init : { *(.text.init) } > RAM
  .text      : { *(.text .text.*) } > RAM
  .rodata    : { *(.rodata .rodata.*) } > RAM
  .data      : { *(.sdata .sdata.* .data .data.*) } > RAM
  . = ALIGN(4);
  __bss_start = .;
  .bss (NOLOAD) : { *(.bss .bss.* COMMON) } > RAM
  . = ALIGN(4);
  __bss_end = .;
  _end = .;
  PROVIDE(end = .);
}
__stack_top = ORIGIN(RAM) + LENGTH(RAM);
PROVIDE(stack_top = __stack_top);
