/* resident_inference.c -- 常驻推理固件：按 SYSC 请求寄存器选择图像或关键词模型并写回结果。 */
#include "epv32_hw.h"

#define INFERENCE_REQUEST  (*(const volatile uint32_t *)0x90020018u)
#define INFERENCE_COMPLETE (*(volatile uint32_t *)0x9002001cu)
#define INFERENCE_MIRROR   (1u << 31)
#ifndef EPV32_IMAGE8_MARGIN
#define EPV32_IMAGE8_MARGIN 2
#endif
#ifndef EPV32_IMAGE10_BALANCED_MARGIN
#define EPV32_IMAGE10_BALANCED_MARGIN 5
#endif

enum { IMAGE_FAST = 31, IMAGE_BALANCED = 29, IMAGE_ACCURATE = 27,
       IMAGE_ACCURATE_BALANCED = 26, KEYWORD = 17 };

const char epv32_resident_protocol[] = "EPV32_RESIDENT_V1";

void epv32_image8_request(int mirror_margin);
void epv32_image10_request(int mirror_margin);
void epv32_keyword_request(void);

int main(void)
{
  uint32_t completed = 0;
  for (;;) {
    const uint32_t request = INFERENCE_REQUEST;
    if (request == completed) continue;
    const int adaptive = (request & INFERENCE_MIRROR) != 0;
    switch (*EPV_SYSC_GPIO) {
      case IMAGE_FAST:
        epv32_image8_request(adaptive ? EPV32_IMAGE8_MARGIN : -1);
        break;
      case IMAGE_BALANCED:
        epv32_image8_request(adaptive ? 8 : -1);
        break;
      case IMAGE_ACCURATE:
        epv32_image10_request(adaptive ? 3 : -1);
        break;
      case IMAGE_ACCURATE_BALANCED:
        epv32_image10_request(adaptive ? EPV32_IMAGE10_BALANCED_MARGIN : -1);
        break;
      case KEYWORD:
        epv32_keyword_request();
        break;
      default:
        continue;
    }
    INFERENCE_COMPLETE = request;
    completed = request;
  }
}
