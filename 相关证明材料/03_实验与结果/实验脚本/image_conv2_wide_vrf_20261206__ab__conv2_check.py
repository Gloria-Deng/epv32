#!/usr/bin/env python3
"""Build two conv2-only benches (old 3x2 kernel vs new 4x3 kernel) and diff them
against a naive integer reference inside the Verilator sim."""
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[4]
OUT = Path(r"E:\codexproject\day8_ab")
OLD = ROOT / "03_实验与结果/results/bench/image_conv2_weight_trace_20261205/firmware/current_bundle/image10/src/autotile_cifar10_int8.c"
NEW = Path(r"E:\codexproject\epv32_day8_wide_auto\image10\src\autotile_cifar10_int8.c")

TEMPLATE = r"""#include "epv32_hw.h"
#include "KERNEL_C"
#include "conv2_input.h"

static int8_t kernel_in[8 * 8 * 16];
static int8_t kernel_out[6 * 6 * 16];
static int8_t reference_out[6 * 6 * 16];

static int64_t requant(int64_t acc, int32_t m) {
  int64_t t = ((int64_t)acc * (int64_t)m + ((int64_t)1 << 30)) >> 31;
  t += ((int64_t)1 << 5);              /* shift = 6 */
  int64_t sh = t >> 6;
  sh += 0;                             /* rb = 0 */
  if (sh > 127) sh = 127;
  if (sh < -128) sh = -128;
  return sh < 0 ? 0 : sh;              /* fused ReLU */
}

int main(void) {
  for (int i = 0; i < (int)sizeof(kernel_in); ++i) kernel_in[i] = conv2_probe_input[i];
  at_cifar10_int8_op_conv2(kernel_in, kernel_out);
  /* Naive integer reference over the packed vmac16 weight layout:
   * logical (oc, tap, ic) = packed[((oc/4)*9 + tap)*4 + ic/4]*16 + (oc%4)*4 + ic%4 */
  int mismatches = 0, first = -1;
  for (int oy = 0; oy < 6; ++oy) for (int ox = 0; ox < 6; ++ox) for (int oc = 0; oc < 16; ++oc) {
    int64_t acc = at_cifar10_int8_b_conv2[oc];
    for (int tap = 0; tap < 9; ++tap) {
      int ky = tap / 3, kx = tap % 3;
      for (int ic = 0; ic < 16; ++ic) {
        int w = at_cifar10_int8_w_conv2[((oc / 4) * 9 + tap) * 4 + ic / 4][0 * 16 + (oc % 4) * 4 + ic % 4]
              + 0 * at_cifar10_int8_w_conv2[0][0];
        acc += (int64_t)kernel_in[((oy + ky) * 8 + ox + kx) * 16 + ic] * w;
      }
    }
    int8_t want = (int8_t)requant(acc, at_cifar10_int8_m_conv2[oc]);
    int index = ((oy * 6 + ox) * 16) + oc;
    reference_out[index] = want;
    if (kernel_out[index] != want) {
      if (first < 0) first = index;
      ++mismatches;
    }
  }
  epv_puts("CONV2CHECK mismatches=");
  epv_putu(mismatches);
  epv_puts(" first=");
  epv_putu(first < 0 ? 0u : (unsigned)first);
  epv_putc('\r'); epv_putc('\n');
  int shown = 0;
  for (int index = 0; index < (int)sizeof(kernel_out); ++index) {
    if (kernel_out[index] != reference_out[index] && shown < 10) {
      epv_puts("MM ");
      epv_putu(index);
      epv_putc(':');
      epv_putx((unsigned char)kernel_out[index]);
      epv_putc('/');
      epv_putx((unsigned char)reference_out[index]);
      epv_putc(' ');
      ++shown;
    }
  }
  epv_puts("\r\n");
  epv_puts("K");
  for (int i = 0; i < 24; ++i) { epv_putc(' '); epv_putx((unsigned char)kernel_out[i]); }
  epv_puts("\r\nR");
  for (int i = 0; i < 24; ++i) { epv_putc(' '); epv_putx((unsigned char)reference_out[i]); }
  epv_puts("\r\n");
  epv_exit(mismatches ? 1 : 0);
}
"""

# The packed weight header is `static const int8_t name[...]` 2-D style? It is 1-D flat;
# adjust the reference read to the flat layout instead of 2-D indexing.
TEMPLATE = TEMPLATE.replace(
    "at_cifar10_int8_w_conv2[((oc / 4) * 9 + tap) * 4 + ic / 4][0 * 16 + (oc % 4) * 4 + ic % 4]\n"
    "              + 0 * at_cifar10_int8_w_conv2[0][0]",
    "at_cifar10_int8_w_conv2[(((oc / 4) * 9 + tap) * 4 + ic / 4) * 16 + (oc % 4) * 4 + ic % 4]")

weights_header = (ROOT / "03_实验与结果/results/bench/image_conv2_weight_trace_20261205/firmware/current_bundle/image10/src/autotile_cifar10_int8_weights.h").read_text(encoding="utf-8")
is_flat = "int8_t at_cifar10_int8_w_conv2[" in weights_header and "];" in weights_header
print("flat weight array:", is_flat)

# Deterministic probe input (same bytes for both benches).
values = []
for i in range(8 * 8 * 16):
    values.append(((i * 37 + 13) % 251) - 125)
lines = ["static const int8_t conv2_probe_input[] = {"]
for s in range(0, len(values), 16):
    lines.append("  " + ", ".join(str(v) for v in values[s:s + 16]) + ",")
lines.append("};")
(OUT / "conv2_input.h").write_text("\n".join(lines) + "\n", encoding="ascii")

for tag, kernel in (("old", OLD), ("new", NEW)):
    folder = OUT / f"kernel_{tag}"
    folder.mkdir(exist_ok=True)
    shutil.copyfile(kernel, folder / "autotile_cifar10_int8.c")
    shutil.copyfile(kernel.parent / "autotile_cifar10_int8_weights.h", folder / "autotile_cifar10_int8_weights.h")
    bench = TEMPLATE.replace("KERNEL_C", rf"E:/codexproject/day8_ab/kernel_{tag}/autotile_cifar10_int8.c")
    bench_path = OUT / f"conv2_check_{tag}.c"
    bench_path.write_text(bench, encoding="utf-8")
    done = subprocess.run([sys.executable, "-B", "-X", "utf8", "02_验证与工具/flow/rt.py", "bench", str(bench_path)],
                          cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace",
                          timeout=900)
    tail = [l for l in done.stdout.splitlines() if ("VERDICT" in l or "CONV2CHECK" in l or "FAIL" in l or "Error" in l)]
    print(tag, "->", tail[-3:] if tail else done.stdout[-300:], done.stderr[-200:])
