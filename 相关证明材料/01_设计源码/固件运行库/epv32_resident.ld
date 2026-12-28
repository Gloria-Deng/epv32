/* Resident image models share one 48 KiB RAM; the 2,304-byte conv2 arrays are kept in two explicitly selected input sections.
 * Weight buffer addresses only accept a low nibble of C: align to 16 and reserve the 12-byte prefix so base ends in C. */
OUTPUT_ARCH( "riscv" )
ENTRY(_start)

MEMORY
{
  RAM (rwx) : ORIGIN = 0x80000000, LENGTH = 48K - (DEFINED(__host_feature_bytes) ? __host_feature_bytes : 0)
}

SECTIONS
{
  .text.init : { *(.text.init) } > RAM
  .text      : { *(.text .text.*) } > RAM

  .rodata.image10_conv2_weights : ALIGN(16) {
    __image10_conv2_prefix = .;
    . += 12;
    *image10.o(.rodata.epv32_conv2_weights)
  } > RAM
  .rodata.image8_conv2_weights : ALIGN(16) {
    __image8_conv2_prefix = .;
    . += 12;
    *image8.o(.rodata.epv32_conv2_weights)
  } > RAM
  ASSERT(((ADDR(.rodata.image10_conv2_weights) + 12) & 0xf) == 0xc, "image10 conv2 LVB addresses must end in C")
  ASSERT(((ADDR(.rodata.image8_conv2_weights) + 12) & 0xf) == 0xc, "image8 conv2 LVB addresses must end in C")
  ASSERT(SIZEOF(.rodata.image10_conv2_weights) == 12 + 0x900, "image10 conv2 weight range changed")
  ASSERT(SIZEOF(.rodata.image8_conv2_weights) == 12 + 0x900, "image8 conv2 weight range changed")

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
