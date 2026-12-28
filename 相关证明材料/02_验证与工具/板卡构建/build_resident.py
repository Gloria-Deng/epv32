"""Link the prepared shared PYNQ-Z2 models into a single resident firmware."""

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
import json
from pathlib import Path
import re
import subprocess

from build import RAM_BYTES, RISCV_TARGET, ROOT, add_compiler_argument, toolchain_environment


INPUT_BYTES = 512
CONV2_WEIGHT_BYTES = 144 * 16
WEIGHT_SECTION = ".rodata.epv32_conv2_weights"


def prepare_resident_weights(source: Path, destination: Path, prefix: str) -> None:
    name = "autotile_cifar10_int8_weights.h"
    text = (source / name).read_text(encoding="utf-8").replace("at_cifar10_int8", prefix)
    pattern = rf"(static const int8_t {prefix}_w_conv2\[2304\]\s+__attribute__\(\(aligned\(4\)\)\))"
    text, count = re.subn(pattern, rf'\1 __attribute__((section("{WEIGHT_SECTION}")))', text)
    if count != 1:
        raise RuntimeError(f"Expected one 2304-byte conv2 weight array in {source / name}")
    destination.mkdir(parents=True, exist_ok=True)
    (destination / name).write_text(text, encoding="utf-8")


def image_unit(name: str, source: Path):
    includes = source.parent.parent / "resident_objects" / f"{name}_weights"
    prefix = f"epv32_{name}_cifar10_int8"
    prepare_resident_weights(source, includes, prefix)


    for filename in ("board_demo.c", "autotile_cifar10_int8.c"):
        text = (source / filename).read_text(encoding="utf-8").replace("at_cifar10_int8", prefix)
        (includes / filename).write_text(text, encoding="utf-8")
    return f"-I{includes}", "-DEPV32_PYNQ", includes


def build_resident(work, gcc_bin, image10_balanced_margin=5, match_overlay=None, image8_margin=2, image8_flip=0):
    shared = work / "shared"
    image8 = shared / "src"
    image10 = work / "image10/src"
    speech = work / "speech/src"
    objects_dir = shared / "resident_objects"
    objects_dir.mkdir(parents=True, exist_ok=True)
    compiler = gcc_bin / "riscv64-unknown-elf-gcc.exe"
    env = toolchain_environment(gcc_bin)
    image8_defines = (image8 / "firmware.defines").read_text(encoding="ascii").splitlines()
    if image8_flip:
        image8_defines.append(f"-DEPV32_IMAGE8_FLIP_WORDS={image8_flip}")
    image10_defines = (image10 / "firmware.defines").read_text(encoding="ascii").splitlines()
    kws_defines = (speech / "firmware.defines").read_text(encoding="ascii").splitlines()
    link_options = []
    if any(define.startswith("-DEPV32_IMAGE10_SECONDARY_Q16=") for define in image10_defines):
        link_options.append("-Wl,--undefined=epv32_image10_secondary_protocol")
        image10_balanced_margin = 10
    units = (
        ("crt0", image8 / "crt0.S", image8, ("-DEPV32_PYNQ",)),
        ("platform", image8 / "platform.c", image8, ("-DEPV32_PYNQ",)),
        ("resident", ROOT / "01_设计源码/基准程序/resident_inference.c", image8,
         ("-DEPV32_PYNQ", f"-DEPV32_IMAGE10_BALANCED_MARGIN={image10_balanced_margin}",
          f"-DEPV32_IMAGE8_MARGIN={image8_margin}")),
        ("image8", image8 / "board_demo.c", image8,
         (*image8_defines, "-DEPV32_RESIDENT_IMAGE=epv32_image8_request")),
        ("image10", image10 / "board_demo.c", image10,
         (*image10_defines, "-DEPV32_RESIDENT_IMAGE=epv32_image10_request")),
        ("kws_bench", speech / "kws_bench.c", speech, (*kws_defines, "-DEPV32_RESIDENT_KWS")),
        ("kws_runtime", speech / "kws_runtime.c", speech, kws_defines),
        ("kws_int8", speech / "kws_int8.c", speech, kws_defines),
    )
    objects = []
    for name, source, includes, defines in units:
        target = objects_dir / f"{name}.o"
        include_options = ["-I", str(includes)]
        if name in ("image8", "image10"):
            image_source = image8 if name == "image8" else image10
            weight_include, resident_define, resident_source = image_unit(name, image_source)
            source = resident_source / "board_demo.c"
            defines = (*defines, resident_define)
            include_options.insert(0, weight_include)
        subprocess.run([str(compiler), *RISCV_TARGET, "-O2", "-ffunction-sections",
                        "-fdata-sections", "-fstack-usage", *defines, *include_options,
                        "-c", str(source), "-o", str(target)], env=env, check=True)
        objects.append(str(target))

    elf = shared / "resident.elf"
    binary = shared / "resident.bin"
    link_map = shared / "resident.map"
    linker = ROOT / "01_设计源码/固件运行库/epv32_resident.ld"
    if match_overlay:
        ranges = json.loads((match_overlay / "weight_buffer.json").read_text(encoding="utf8"))["ranges"]
        text = linker.read_text().replace("*(.text .text.*)", "EXCLUDE_FILE (*image8.o) *(.text .text.*)")
        for model, region in zip(("image10", "image8"), ranges, strict=True):
            section = f".rodata.{model}_conv2_weights"
            text = text.replace(section+" : ALIGN(16)", f"{section} {int(region['base'], 16)-12:#x} :")
        text = text.replace("  .rodata    :", "  .text.image8 : { *image8.o(.text .text.*) } > RAM\n  .rodata    :")
        linker = shared / "fixed_weights.ld"
        linker.write_text(text, encoding="ascii")
    subprocess.run([str(compiler), *RISCV_TARGET, "-static", "-nostdlib", "-nostartfiles",
                    "-Wl,--gc-sections,--undefined=epv32_resident_protocol",
                    *link_options,
                    f"-Wl,--defsym=__host_feature_bytes={INPUT_BYTES}", f"-Wl,-Map={link_map}",
                    "-T", str(linker), *objects, "-lgcc", "-o", str(elf)],
                   env=env, check=True)
    nm = gcc_bin / "riscv64-unknown-elf-nm.exe"
    sized_listing = subprocess.check_output([str(nm), "-S", str(elf)], env=env, text=True)
    sized_symbols = {parts[3]: (int(parts[0], 16), int(parts[1], 16))
                     for line in sized_listing.splitlines() if len(parts := line.split()) == 4}
    listing = subprocess.check_output([str(nm), str(elf)], env=env, text=True)
    symbols = {parts[2]: int(parts[0], 16) for line in listing.splitlines()
               if len(parts := line.split()) == 3}
    stack_bytes = symbols["__stack_top"] - symbols["__bss_end"]
    addresses = {}
    for name in ("image8", "image10"):
        symbol = f"epv32_{name}_cifar10_int8_w_conv2"
        start, size = sized_symbols[symbol]
        addresses[name] = {"symbol": symbol, "address": start, "bytes": size,
                           "low_nibble": f"{start & 0xf:x}",
                           "qualifying_addresses": sum((start + index * 16) & 0xf == 0xc
                                                   for index in range(size // 16))}
        if size != CONV2_WEIGHT_BYTES or addresses[name]["qualifying_addresses"] != size // 16:
            raise RuntimeError(f"{name} conv2 weights contain invalid vector addresses: {addresses[name]}")
    layout = {"conv2_weight_bytes": CONV2_WEIGHT_BYTES,
              "layout_rule": "16-byte LVB addresses ending in C; dedicated read-only sections",
              "images": addresses, "all_passed": True}
    objcopy = gcc_bin / "riscv64-unknown-elf-objcopy.exe"
    subprocess.run([str(objcopy), "-O", "binary", "--gap-fill=0", str(elf), str(binary)], env=env, check=True)
    report = (
        f"RAM: {RAM_BYTES:,} bytes\n"
        f"Firmware image: {binary.stat().st_size:,} bytes\n"
        f"Static memory including zero-initialized data and alignment: {RAM_BYTES - INPUT_BYTES - stack_bytes:,} bytes\n"
        f"Host input area: {INPUT_BYTES:,} bytes\n"
        f"Available stack: {stack_bytes:,} bytes\n"
    )
    (shared / "resident_weight_layout.json").write_text(
        json.dumps(layout, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for item in addresses.values():
        report += (f"{item['symbol']}: 0x{item['address']:08X}, {item['qualifying_addresses']}/{item['bytes'] // 16} distinct addresses end in C\n")
    (shared / "resident_memory.txt").write_text(report, encoding="ascii")
    print(report, end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path, help="prepared shared, image10 and speech build directories")
    parser.add_argument("--image10-balanced-margin", type=int, default=5)
    parser.add_argument("--image8-margin", type=int, default=2)
    parser.add_argument("--image8-flip", type=int, choices=(0, 1, 2, 4), default=0)
    parser.add_argument("--match-overlay", type=Path)
    add_compiler_argument(parser)
    args = parser.parse_args()
    build_resident(args.work.resolve(), args.gcc_bin.resolve(), args.image10_balanced_margin, args.match_overlay,
                   args.image8_margin, args.image8_flip)


if __name__ == "__main__":
    main()
