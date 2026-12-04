"""Build a PYNQ-Z2 overlay with the EPV32 demo firmware in block RAM."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
from dataclasses import replace


FLOW = Path(__file__).resolve().parent
ROOT = FLOW.parents[1]
RAM_BYTES = 48 * 1024
OUTPUT_ROOT = Path(os.environ.get("EPV32_PYNQ_WORKSPACE") or (ROOT.parent / "04_本机运行" / "PYNQ-Z2"))


def generate_autotile(src, padded_input, compare_fusion, prepack_rgb, cifar_weights,
                      rowwise_conv2, unroll_conv2, quadrant_head, paired_conv2, paired_conv1,
                      sliding_window=False, convolution=None, selections=None):
    sys.path.insert(0, str(ROOT))
    from tools.autotile.codegen import c_array, generate_broadcast_relu_c, generate_weights_header, weight_arrays
    from tools.autotile.ir import validate_graph
    from tools.autotile.parser import load_model
    from tools.autotile.search import TileConfig, search

    model = load_model(str(cifar_weights or ROOT / 'results/bench/cifar10_int8.json'), str(ROOT))
    graph = model.graph
    if quadrant_head:
        import numpy as np
        from tools.cifar_quadrants import int8_parameters, load_head, scores_from_features
        from tools.train_cifar_int8 import forward_int8

        if graph.input_shape != (8, 8, 16):
            raise ValueError('The four-quadrant classifier requires 8 × 8 CIFAR weights')
        head = load_head(quadrant_head)
        weights, bias, multiplier, shift = head
        images = np.asarray(model.test_inputs, dtype=np.int8).reshape(-1, 8, 8, 16)
        _, layers = forward_int8(images[:, :, :, :3].transpose(0, 3, 1, 2) / 127,
                                 int8_parameters(graph), want_layers=True)
        expected = scores_from_features(layers['l2'], head)
        (src / 'cifar_quadrants.h').write_text('\n'.join([
            f'#define CIF_QUAD_FEATURES {weights.shape[1]}',
            f'#define CIF_QUAD_SF {shift}',
            c_array('cif_quad_wf', 'int8_t', weights.ravel().tolist()),
            c_array('cif_quad_bf', 'int32_t', bias.tolist()),
            c_array('cif_quad_mf', 'int32_t', multiplier.tolist()),
            c_array('cif_quad_expect_logits', 'int8_t', expected.ravel().tolist()),
        ]) + '\n', encoding='ascii')
    height, width, channels = graph.input_shape
    first, *rest = graph.layers

    def rgb(values):
        return [value for start in range(0, len(values), channels)
                for value in values[start:start + 3]]

    # All variants store the same compact samples. Only the convolution's layout varies.
    if any(first.weights[i] for i in range(len(first.weights)) if i % channels >= 3):
        raise ValueError('CIFAR first layer has weights outside its RGB input')
    if not padded_input:
        shape = (height, width, 3)
        graph = validate_graph(replace(graph, input_shape=shape, layers=[
            replace(first, input_shape=shape, weights=rgb(first.weights)), *rest]))
    plan = {name: TileConfig(**cfg) for name, cfg in search(graph)['selected'].items()}
    arrays = weight_arrays(graph, plan)
    weights_name = 'autotile_cifar10_int8_weights.h'
    code = generate_broadcast_relu_c(graph, plan, arrays, weights_name,
                                     compare_fusion=compare_fusion, prepack_rgb=prepack_rgb,
                                     rowwise_conv2=rowwise_conv2, unroll_conv2=unroll_conv2,
                                     paired_conv2=paired_conv2, paired_conv1=paired_conv1,
                                     sliding_window=sliding_window, convolution=convolution,
                                     selections=selections)
    (src / 'autotile_cifar10_int8.c').write_text(code, encoding='utf-8')
    (src / weights_name).write_text(generate_weights_header(graph, plan, arrays), encoding='utf-8')
    images = rgb([value for sample in model.test_inputs for value in sample])
    (src / 'autotile_cifar10_int8_inputs.h').write_text(c_array('board_rgb', 'int8_t', images) + '\n',
                                                     encoding='utf-8')
    print('AutoTile: ' + ', '.join(f'{name}={cfg.lane_pack}+ReLU' for name, cfg in plan.items()
                                  if cfg.lane_pack == 'vmac16'), flush=True)
    return height, len(model.test_inputs)


def prepare(work, gcc_bin, autotile=False, padded_input=False, compare_fusion=False,
            kws_source=None, prepack_rgb=False, fallback=None, fallback_selftest=False,
            live_image=False, cifar_weights=None, rowwise_conv2=False, unroll_conv2=False,
            quadrant_head=None, paired_conv2=False, paired_conv1=False, sliding_window=False,
            kws_generated_depthwise=False, convolution=None, profile_convolution=False,
            continuous_image=False):
    src = work / "src"
    src.mkdir(parents=True, exist_ok=True)
    rtl = ROOT / "rtl"
    for name in ("alu", "core", "csr", "epv", "muldiv", "rf", "soc"):
        shutil.copy2(rtl / f"epv32_{name}.v", src)
    for name in (rtl / "epv32_defs.vh", rtl / "board/epv32_pynq_top.v"):
        shutil.copy2(name, src)
    for name in ("inc/epv32_hw.h", "lib/platform.c", "mem/crt0.S", "mem/epv32_board.ld"):
        shutil.copy2(ROOT / "sw" / name, src)
    for name in ("build_overlay.tcl", "epv32_pynq.xdc", "run_epv32.py"):
        shutil.copy2(FLOW / name, work)
    defines = ["-DEPV32_PYNQ"]
    link_options = []
    sources = ["crt0.S", "platform.c"]
    if fallback:
        shutil.copy2(ROOT / "sw/bench/epv_fallback.c", src)
        if fallback_selftest:
            for name in ("epv_selftest.c", "tmac_directed.c"):
                shutil.copy2(ROOT / "sw/bench" / name, src)
                sources.append(name)
            defines.append("-DEPV32_FALLBACK_SELFTEST")
        sources.append("epv_fallback.c")
    elif kws_source is None:
        for name in ("board_demo.c", "epv_selftest.c"):
            shutil.copy2(ROOT / "sw/bench" / name, src)
        shutil.copy2(cifar_weights or ROOT / "sw/bench/cifar_int8.h", src / "cifar_int8.h")
        sources += ["epv_selftest.c", "board_demo.c"]
    else:
        for name in ("kws_bench.c", "kws_runtime.c", "kws_runtime.h", "kws_autotile.h"):
            shutil.copy2(ROOT / "sw/kws" / name, src)
        for name in ("kws_int8.c", "kws_int8.h"):
            shutil.copy2(kws_source / name, src)
        defines.append("-DEPV32_PYNQ_KWS")
        if kws_generated_depthwise:
            sys.path.insert(0, str(ROOT))
            from tools.autotile.kws import generate_depthwise

            generate_depthwise(kws_source, src)
            defines.append("-DEPV32_KWS_GENERATED_DEPTHWISE")
        sources += ["kws_runtime.c", "kws_int8.c", "kws_bench.c"]
    if kws_source is not None or live_image:
        link_options.append("-Wl,--defsym=__host_feature_bytes=512")
    if live_image:
        defines.append("-DEPV32_PYNQ_LIVE_IMAGE")
    if profile_convolution:
        defines.append("-DEPV32_PYNQ_PROFILE_CONVOLUTION")
    if continuous_image:
        defines.append("-DEPV32_PYNQ_CONTINUOUS_IMAGE")
    selections = {}
    if autotile:
        size, samples = generate_autotile(src, padded_input, compare_fusion, prepack_rgb, cifar_weights,
                                         rowwise_conv2, unroll_conv2, quadrant_head, paired_conv2, paired_conv1,
                                         sliding_window, convolution, selections)
        print("Convolution: " + ", ".join(f"{name}={path}" for name, path in selections.items()), flush=True)
        if live_image:
            if size * size * 3 > 512:
                raise ValueError(f"{size} × {size} RGB input does not fit in the 512-byte upload area")
            (work / "cifar_input.txt").write_text(f"{size} {samples}\n", encoding="ascii")
        defines.append("-DEPV32_PYNQ_AUTOTILE")
    if any(path != "single" for path in selections.values()):
        defines.append("-DEPV32_PYNQ_PAIRED_CONV")
    if quadrant_head:
        defines.append("-DEPV32_PYNQ_CIFAR_QUADRANTS")
    if padded_input:
        defines.append("-DEPV32_PYNQ_PADDED_AUTOTILE")
    if compare_fusion:
        defines.append("-DEPV32_PYNQ_COMPARE_FUSION")

    gcc = gcc_bin / "riscv64-unknown-elf-gcc.exe"
    objcopy = gcc_bin / "riscv64-unknown-elf-objcopy.exe"
    compiler_env = os.environ.copy()
    compiler_env["PATH"] = str(gcc_bin) + os.pathsep + compiler_env["PATH"]
    subprocess.run([str(gcc), "-march=rv32im_zicsr_zifencei", "-mabi=ilp32", "-O2",
                    "-msmall-data-limit=0", "-static", "-nostdlib", "-nostartfiles",
                    *defines, "-I.", *link_options, "-Tepv32_board.ld", "-Wl,-Map=firmware.map",
                    *sources, "-lgcc",
                    "-o", "firmware.elf"], cwd=src, env=compiler_env, check=True)
    subprocess.run([str(objcopy), "-O", "binary", "--gap-fill=0", "firmware.elf", "firmware.bin"],
                   cwd=src, env=compiler_env, check=True)
    image = (src / "firmware.bin").read_bytes()
    if len(image) > RAM_BYTES:
        raise ValueError(f"Firmware requires {len(image)} bytes. Board RAM holds {RAM_BYTES} bytes.")
    padded = image.ljust(RAM_BYTES, b"\0")
    for name, begin, end in (("lo", 0, 32 * 1024), ("hi", 32 * 1024, RAM_BYTES)):
        words = (f"{int.from_bytes(padded[i:i + 4], 'little'):08x}\n" for i in range(begin, end, 4))
        (src / f"firmware_{name}.mem").write_text("".join(words), encoding="ascii")
    print(f"Firmware loaded into BRAM image: {len(image)} bytes", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    default_board_files = OUTPUT_ROOT / "wired_led" / "board_files"
    parser.add_argument("--board-files", type=Path, default=os.environ.get("EPV32_PYNQ_BOARD_FILES", default_board_files))
    compiler = shutil.which("riscv64-unknown-elf-gcc.exe")
    default_compiler_dir = Path(compiler).parent if compiler else Path("E:/msys64/ucrt64/bin")
    parser.add_argument("--gcc-bin", type=Path, default=os.environ.get("EPV32_PYNQ_GCC_BIN", default_compiler_dir))
    default_vivado = shutil.which("vivado.bat") or "E:/AMDDesignTools/2026.1/Vivado/bin/vivado.bat"
    parser.add_argument("--vivado", type=Path, default=os.environ.get("EPV32_PYNQ_VIVADO", default_vivado))
    parser.add_argument("--jobs", type=int, default=4, help="number of concurrent Vivado jobs")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--clock-mhz", type=float, default=12.5, help="requested PS-to-PL clock in MHz")
    parser.add_argument("--autotile", action="store_true", help="add a generated CIFAR path for comparison")
    parser.add_argument("--padded-input", action="store_true",
                        help="feed the generated convolution the original padded RGB layout")
    parser.add_argument("--prepack-rgb", action="store_true",
                        help="prepare one aligned word per RGB pixel before the first convolution")
    parser.add_argument("--live-image", action="store_true",
                        help="accept compact RGB images from the ARM host")
    parser.add_argument("--axi-word-input", action="store_true",
                        help="add a 32-bit AXI path to the live image input buffer")
    parser.add_argument("--rowwise-conv2", action="store_true",
                        help="reuse the input window address across the second convolution's taps")
    parser.add_argument("--unroll-conv2", action="store_true",
                        help="unroll the input-channel groups in the rowwise second convolution")
    parser.add_argument("--paired-conv2", action="store_true",
                        help="reuse second-layer weights across two adjacent pixels")
    parser.add_argument("--paired-conv1", action="store_true",
                        help="reuse first-layer weights across two adjacent pixels with packed RGB")
    parser.add_argument("--sliding-window", action="store_true",
                        help="reuse overlapping input columns in the selected paired convolutions")
    parser.add_argument("--conv-kernel", choices=("auto", "single", "paired", "sliding"),
                        help="choose or compare generated convolution loops (default: auto for live images)")
    parser.add_argument("--profile-convolution", action="store_true",
                        help="return per-layer EPV memory, MAC and stall counts for live images")
    parser.add_argument("--continuous-image", action="store_true",
                        help="keep the RISC-V core running between successive uploaded images")
    parser.add_argument("--cifar-weights", type=Path, metavar="HEADER",
                        help="use a compatible alternate CIFAR INT8 weight header")
    parser.add_argument("--quadrant-head", type=Path,
                        help="build with a four-quadrant INT8 classifier instead of global pooling")
    parser.add_argument("--compare-fusion", action="store_true",
                        help="compare fused and separate ReLU on the same compact RGB input")
    parser.add_argument("--kws", type=Path, nargs="?", const=ROOT / "sw/kws",
                        metavar="WEIGHTS_DIR", help="build WAV-to-board keyword inference using exported weights")
    parser.add_argument("--kws-generated-depthwise", action=argparse.BooleanOptionalAction,
                        help="generate both fused depthwise operators (default for --kws)")
    parser.add_argument("--fallback", choices=("native", "software"),
                        help="run the same convolution firmware with hardware EPV or trap emulation")
    parser.add_argument("--fallback-selftest", action="store_true",
                        help="run the instruction and ternary-dot checks before the fallback convolution")
    args = parser.parse_args()
    if args.padded_input and not args.autotile:
        parser.error("--padded-input requires --autotile")
    if args.compare_fusion and (not args.autotile or args.padded_input):
        parser.error("--compare-fusion requires --autotile and compact RGB input")
    if args.prepack_rgb and (not args.autotile or args.padded_input):
        parser.error("--prepack-rgb requires --autotile and compact RGB input")
    if args.rowwise_conv2 and not args.autotile:
        parser.error("--rowwise-conv2 requires --autotile")
    if args.unroll_conv2 and not args.rowwise_conv2:
        parser.error("--unroll-conv2 requires --rowwise-conv2")
    if args.live_image and (not args.autotile or args.padded_input):
        parser.error("--live-image requires --autotile and compact RGB input")
    if args.axi_word_input and not args.live_image:
        parser.error("--axi-word-input requires --live-image")
    if args.continuous_image and not args.axi_word_input:
        parser.error("--continuous-image requires --axi-word-input")
    if args.profile_convolution and (not args.live_image or args.continuous_image):
        parser.error("--profile-convolution requires reset-per-image live inference")
    if args.kws and args.autotile:
        parser.error("--kws and --autotile select different firmware")
    if args.kws_generated_depthwise is not None and not args.kws:
        parser.error("--kws-generated-depthwise requires --kws")
    kws_generated_depthwise = bool(args.kws and args.kws_generated_depthwise is not False)
    if args.fallback and (args.kws or args.autotile):
        parser.error("--fallback selects its own convolution firmware")
    if args.fallback_selftest and not args.fallback:
        parser.error("--fallback-selftest requires --fallback")
    if args.cifar_weights and (args.kws or args.fallback):
        parser.error("--cifar-weights needs a CIFAR firmware")
    if args.quadrant_head and not (args.autotile and args.cifar_weights):
        parser.error("--quadrant-head requires --autotile and --cifar-weights")
    if args.paired_conv2 and not args.rowwise_conv2:
        parser.error("--paired-conv2 requires --rowwise-conv2")
    if args.paired_conv1 and not args.prepack_rgb:
        parser.error("--paired-conv1 requires --prepack-rgb")
    if args.sliding_window and not (args.paired_conv1 or args.paired_conv2):
        parser.error("--sliding-window needs --paired-conv1 or --paired-conv2")
    legacy_pair = args.paired_conv1 or args.paired_conv2
    if args.conv_kernel and (not args.autotile or legacy_pair):
        parser.error("--conv-kernel requires --autotile and replaces the paired and sliding flags")
    convolution = args.conv_kernel or ("auto" if args.live_image and not legacy_pair else None)
    if not args.prepare_only and not args.board_files.is_dir():
        parser.error(f"PYNQ-Z2 board files directory not found: {args.board_files}. Set --board-files.")
    default_folder = "epv32_bram"
    if args.autotile:
        default_folder = "epv32_autotile_padded" if args.padded_input else "epv32_autotile_compare"
    if args.compare_fusion:
        default_folder = "epv32_autotile_fusion"
    if args.prepack_rgb:
        default_folder += "_prepack"
    if args.live_image:
        default_folder = "epv32_cifar_live"
    if args.rowwise_conv2:
        default_folder += "_rowwise"
    if args.unroll_conv2:
        default_folder += "_unroll"
    if args.quadrant_head:
        default_folder += "_quadrants"
    if args.paired_conv2:
        default_folder += "_paired2"
    if args.paired_conv1:
        default_folder += "_paired1"
    if args.sliding_window:
        default_folder += "_sliding"
    if args.axi_word_input:
        default_folder += "_axi32"
    if args.continuous_image:
        default_folder += "_continuous"
    if args.profile_convolution:
        default_folder += "_profile"
    if args.kws:
        default_folder = "epv32_kws"
        if not kws_generated_depthwise:
            default_folder += "_handwritten"
    if args.fallback:
        default_folder = f"epv32_fallback_{args.fallback}"
        if args.fallback_selftest:
            default_folder += "_selftest"
    if args.clock_mhz != 12.5:
        default_folder += f"_{args.clock_mhz:g}mhz"
    work = (args.out or OUTPUT_ROOT / default_folder).resolve()
    prepare(work, args.gcc_bin.resolve(), args.autotile, args.padded_input,
            args.compare_fusion, args.kws, prepack_rgb=args.prepack_rgb,
            fallback=args.fallback, fallback_selftest=args.fallback_selftest,
            live_image=args.live_image, cifar_weights=args.cifar_weights, rowwise_conv2=args.rowwise_conv2,
            unroll_conv2=args.unroll_conv2, quadrant_head=args.quadrant_head,
            paired_conv2=args.paired_conv2, paired_conv1=args.paired_conv1, sliding_window=args.sliding_window,
            kws_generated_depthwise=kws_generated_depthwise, convolution=convolution,
            profile_convolution=args.profile_convolution, continuous_image=args.continuous_image)
    if not args.prepare_only:
        design = "kws" if args.kws else "cifar-live" if args.live_image else "cifar"
        if args.axi_word_input:
            design = "cifar-continuous" if args.continuous_image else "cifar-axi32"
        if args.fallback:
            design = f"fallback-{args.fallback}"
        command = [str(args.vivado.resolve()), "-mode", "batch", "-nolog", "-nojournal",
                   "-source", "build_overlay.tcl", "-tclargs", str(args.board_files.resolve()),
                   design, f"{args.clock_mhz:g}", str(args.jobs)]
        with (work / "vivado-build.txt").open("wb") as output:
            subprocess.run(command, cwd=work, stdout=output, stderr=subprocess.STDOUT, check=True)
        print(f"Overlay ready: {work / 'epv32_pynq.bit'}")


if __name__ == "__main__":
    main()
