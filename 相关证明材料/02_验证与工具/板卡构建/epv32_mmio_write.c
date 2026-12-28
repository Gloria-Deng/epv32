/* epv32_mmio_write.c -- 把字节流按 32 位小端字写入 PYNQ MMIO 的辅助函数。 */
#include <stddef.h>
#include <stdint.h>
#include <string.h>

void epv32_write_words(volatile uint32_t *target, const unsigned char *source, size_t count)
{
    for (size_t i = 0; i < count; ++i) {
        uint32_t word;
        memcpy(&word, source + i * sizeof(word), sizeof(word));
        target[i] = word;
    }
}
