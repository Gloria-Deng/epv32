"""Build a PYNQ-Z2 overlay with the EPV32 demo firmware in block RAM."""

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from dataclasses import replace


FLOW = Path(__file__).resolve().parent
ROOT = FLOW.parents[1]
sys.path.insert(0, str(ROOT))
RAM_BYTES = 48 * 1024
OUTPUT_ROOT = Path(os.environ.get("EPV32_PYNQ_WORKSPACE") or (ROOT / "03_实验与结果" / "比特流与硬件描述"))
RISCV_TARGET = ("-march=rv32im_zicsr_zifencei", "-mabi=ilp32", "-msmall-data-limit=0")


def add_compiler_argument(parser):
    sys.path.insert(0, str(FLOW.parent))
    import toolchain_env as tc_env
    compiler = tc_env.find_tool("riscv64-unknown-elf-gcc")
    default = compiler.parent if compiler else (tc_env.find_toolchain_dir() or Path("gcc_bin_not_found"))
    parser.add_argument("--gcc-bin", type=Path, default=os.environ.get("EPV32_PYNQ_GCC_BIN", default))


def toolchain_environment(gcc_bin):
    env = os.environ.copy()
    env["PATH"] = str(gcc_bin) + os.pathsep + env["PATH"]
    return env


def image_replay_scale(bundle, calibration):
    if calibration is None:
        calibration = bundle / 'fusion_scale.csv'
    with calibration.open(encoding='utf-8', newline='') as stream:
        row, = csv.DictReader(stream)
    numerator, denominator = int(row['numerator']), int(row['denominator'])
    if denominator != 65536 or not 0 < numerator <= 255 * denominator:
        raise ValueError('The replay scale must use denominator 65536 and fit signed 16-bit combined scores')
    return numerator


def generate_kws_trigger(profile_path, src):
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    trigger = profile.get("trigger", {})
    parameters = {
        "weak_margin": (-32768, 32767),
        "strong_margin": (-32768, 32767),
        "confirm_windows": (1, 255),
        "rearm_windows": (1, 255),
        "holdoff_windows": (0, 255),
    }

    def fits(value, low, high):
        return type(value) is int and low <= value <= high

    if trigger.get("confirmation_span") == 3 and trigger.get("confirm_windows") == 2:
        parameters["confirmation_span"] = (3, 3)
    if not all(fits(trigger.get(name), *bounds) for name, bounds in parameters.items()):
        return False

    encoded = json.dumps(profile, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    lines = [f"#define KWS_TRIGGER_{name.upper()} {trigger[name]}" for name in parameters]
    lines.extend((
        'static const char kws_trigger_profile[] __attribute__((used)) =',
        r'    "EPV32_KWS_TRIGGER_V1\0"',
        f"    {json.dumps(encoded)};",
    ))
    if trigger.keys() == parameters.keys():
        (src / "kws_trigger_model.h").write_text("\n".join(lines) + "\n", encoding="ascii")
        return True
    if trigger.keys() != parameters.keys() | {"score_network"} or trigger["score_network"] is None:
        return False
    model = trigger["score_network"]
    classes, history, hidden = 12, 3, 16
    features = (classes + 2) * history

    def vector(values, size, low, high):
        return len(values) == size and all(fits(value, low, high) for value in values)

    weights = model["weights"]
    if not (
        model["history"] == history
        and len(weights) == features
        and all(vector(row, hidden, -128, 127) for row in weights)
        and vector(model["bias"], hidden, -32768, 32767)
        and vector(model["output"], hidden, -128, 127)
        and fits(model["output_bias"], -32768, 32767)
    ):
        return False

    from tools.autotile.codegen import c_array

    constants = dict(classes=classes, history=history, hidden=hidden, output_bias=model["output_bias"])
    lines.extend(f"#define KWS_TRIGGER_{name.upper()} {value}" for name, value in constants.items())
    score_weights, gap_weights = [], []
    for column in zip(*weights):
        for start in range(0, features, classes + 2):
            score_weights.extend(column[start:start + classes])
            score_weights.extend([0] * (16 - classes))
            gap_weights.extend(column[start + classes:start + classes + 2])
    lines += [
        c_array("kws_trigger_score_weights", "int8_t", score_weights),
        c_array("kws_trigger_gap_weights", "int8_t", gap_weights),
        c_array("kws_trigger_bias", "int16_t", model["bias"]),
        c_array("kws_trigger_output", "int8_t", model["output"]),
    ]
    (src / "kws_trigger_model.h").write_text("\n".join(lines) + "\n", encoding="ascii")
    return True


def generate_autotile(src, padded_input, compare_fusion, prepack_rgb, cifar_weights,
                      rowwise_conv2, unroll_conv2, quadrant_head, paired_conv2, paired_conv1,
                      sliding_window=False, convolution=None, selections=None, unroll_wide_conv2=False,
                      image_replay_bundle=None, wide_conv2_tile="row", fuse_conv2_requant_relu=False,
                      conv1_wide_tile="auto", reuse_wide_conv2_bias="auto", image8_first_mode="plain"):
    from tools.autotile.codegen import c_array, generate_broadcast_relu_c, generate_weights_header, weight_arrays
    from tools.autotile.ir import validate_graph
    from tools.autotile.parser import load_model
    from tools.autotile.search import TileConfig, search

    model = load_model(str(cifar_weights or ROOT / '03_实验与结果/结构化记录/cifar10_int8.json'), str(ROOT))
    graph = model.graph
    if quadrant_head:
        import numpy as np
        from tools.cifar_quadrants import (int8_parameters, load_head, load_pair_refiners,
                                          load_pet_amendment, scores_from_features)
        from tools.train_cifar_int8 import forward_int8

        if graph.input_shape not in ((8, 8, 16), (10, 10, 16), (12, 12, 16)):
            raise ValueError('The four-quadrant classifier requires 8 × 8, 10 × 10, or 12 × 12 CIFAR weights')
        head = load_head(quadrant_head)
        pet_amendment = load_pet_amendment(quadrant_head)
        pair_refiners = load_pair_refiners(quadrant_head)
        weights, bias, multiplier, shift = head
        images = np.asarray(model.test_inputs, dtype=np.int8).reshape(-1, *graph.input_shape)
        _, layers = forward_int8(images[:, :, :, :3].transpose(0, 3, 1, 2) / 127,
                                 int8_parameters(graph), want_layers=True)
        expected = scores_from_features(layers['l2'], head, pet_amendment, pair_refiners)
        lines = [
            f'#define CIF_QUAD_FEATURES {weights.shape[1]}',
            f'#define CIF_QUAD_SF {shift}',
            c_array('cif_quad_wf', 'int8_t', weights.ravel().tolist()),
            c_array('cif_quad_bf', 'int32_t', bias.tolist()),
            c_array('cif_quad_mf', 'int32_t', multiplier.tolist()),
            c_array('cif_quad_expect_logits', 'int8_t', expected.ravel().tolist()),
        ]
        if pet_amendment is not None:
            lines.extend((f'#define CIF_PET_SOURCES {pet_amendment.sources}',
                          f'#define CIF_PET_DISTANCE {pet_amendment.distance}',
                          f'#define CIF_PET_LEAD {pet_amendment.lead}',
                          f'#define CIF_PET_SEPARATION {pet_amendment.separation}',
                          f'#define CIF_PET_SHIFT {pet_amendment.shift}',
                          c_array('cif_pet_weights', 'int8_t', pet_amendment.weights.ravel().tolist()),
                          c_array('cif_pet_bias', 'int32_t', pet_amendment.bias.tolist()),
                          c_array('cif_pet_multiplier', 'int32_t', pet_amendment.multiplier.tolist())))
        if pair_refiners is not None:
            labels = sorted(set(pair_refiners.classes.ravel().tolist()))
            lookup = np.zeros((weights.shape[0], weights.shape[0]), dtype=np.uint8)
            for row, (a, b) in enumerate(pair_refiners.classes, 1):
                lookup[a, b] = lookup[b, a] = row
            lines.extend((f'#define CIF_PAIR_CLASSES {len(labels)}',
                          f'#define CIF_PAIR_CLASS_MASK {sum(1 << label for label in labels)}',
                          c_array('cif_pair_classes', 'uint8_t', labels),
                          c_array('cif_pair_lookup', 'uint8_t', lookup.ravel().tolist()),
                          c_array('cif_pair_weights', 'int8_t', pair_refiners.weights.ravel().tolist()),
                          c_array('cif_pair_bias', 'int32_t', pair_refiners.bias.tolist()),
                          c_array('cif_pair_margin', 'uint8_t', pair_refiners.margin.tolist()),
                          c_array('cif_pair_lower', 'int32_t', pair_refiners.lower.tolist()),
                          c_array('cif_pair_upper', 'int32_t', pair_refiners.upper.tolist())))
        (src / 'cifar_quadrants.h').write_text('\n'.join(lines) + '\n', encoding='ascii')
    height, width, channels = graph.input_shape

    def rgb(values):
        return [value for start in range(0, len(values), channels)
                for value in values[start:start + 3]]


    def prepare_input(graph):
        first, *rest = graph.layers
        if any(value for i, value in enumerate(first.weights) if i % channels >= 3):
            raise ValueError('CIFAR first layer has weights outside its RGB input')
        if padded_input:
            return graph
        shape = (height, width, 3)
        return validate_graph(replace(graph, input_shape=shape, layers=[
            replace(first, input_shape=shape, weights=rgb(first.weights)), *rest]))

    graph = prepare_input(graph)
    if wide_conv2_tile == "auto":
        wide_conv2_tile = "4x4" if graph.input_shape[:2] == (12, 12) else (
            "6x3" if graph.input_shape[:2] == (10, 10) else "four-rows")
    if conv1_wide_tile == "auto":
        conv1_tile = ((4, 4) if graph.input_shape == (10, 10, 3) else
                      (5, 3) if graph.input_shape == (12, 12, 3) else None)
    else:
        conv1_tile = None if conv1_wide_tile == "off" else tuple(map(int, conv1_wide_tile.split("x")))
    reuse_bias = reuse_wide_conv2_bias == "on" or (
        reuse_wide_conv2_bias == "auto" and graph.input_shape[:2] == (12, 12)
        and conv1_tile == (5, 3))
    if wide_conv2_tile == "6x3":
        reuse_bias = False
    plan = {name: TileConfig(**cfg) for name, cfg in search(graph)['selected'].items()}
    arrays = weight_arrays(graph, plan)
    if image_replay_bundle is not None:
        secondary = load_model(str(image_replay_bundle / 'cifar_int8.h'), str(ROOT)).graph
        if graph.input_shape != (10, 10, 3) or secondary.input_shape != (10, 10, channels):
            raise ValueError('The replay model requires two compact 10 × 10 image models')
        secondary = prepare_input(secondary)
        quantization = dict(weights=[], bias=[], multiplier=[])
        if [replace(layer, **quantization) for layer in graph.layers[:4]] != [
                replace(layer, **quantization) for layer in secondary.layers[:4]]:
            raise ValueError('Both image passes require matching convolution shapes and quantization shifts')
        replay_head = load_head(image_replay_bundle / 'cifar_quadrants.npz')
        if weights.shape != (10, 128) or replay_head[0].shape != weights.shape:
            raise ValueError('Both image passes require the same 128-feature classifier shape')
        secondary_arrays = weight_arrays(secondary, plan)
        lines = []
        for name in ('conv1', 'conv2'):
            item = secondary_arrays[name]
            lines.extend((c_array(f'image_replay_{name}_weights', 'int8_t', item['weights']),
                          c_array(f'image_replay_{name}_bias', 'int32_t', item['bias']),
                          c_array(f'image_replay_{name}_mult', 'int32_t', item['multiplier'])))
        replay_weights, replay_bias, replay_mult, replay_shift = replay_head
        lines.extend((f'#define IMAGE_REPLAY_FC_SHIFT {replay_shift}',
                      c_array('image_replay_fc_weights', 'int8_t', replay_weights.ravel().tolist()),
                      c_array('image_replay_fc_bias', 'int32_t', replay_bias.tolist()),
                      c_array('image_replay_fc_mult', 'int32_t', replay_mult.tolist())))
        (src / 'image_replay_weights.h').write_text('\n'.join(lines) + '\n', encoding='ascii')
    weights_name = 'autotile_cifar10_int8_weights.h'
    code = generate_broadcast_relu_c(graph, plan, arrays, weights_name,
                                     compare_fusion=compare_fusion, prepack_rgb=prepack_rgb,
                                     rowwise_conv2=rowwise_conv2, unroll_conv2=unroll_conv2,
                                     paired_conv2=paired_conv2, paired_conv1=paired_conv1,
                                     sliding_window=sliding_window, convolution=convolution,
                                     selections=selections, unroll_wide_conv2=unroll_wide_conv2,
                                     shared_weights=image_replay_bundle is not None, wide_conv2_tile=wide_conv2_tile,
                                     fuse_conv2_requant_relu=fuse_conv2_requant_relu,
                                     conv1_wide_tile=conv1_tile, reuse_wide_conv2_bias=reuse_bias,
                                     image8_first_mode=image8_first_mode)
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
            continuous_image=False, adaptive_image=False, kws_sliding_first=False, mirror_margin=2,
            kws_trigger_profile=None, wide_scalar_mac=False, image10_balanced_margin=5,
            unroll_wide_conv2=False, image_replay_bundle=None, image_replay_calibration=None,
            wide_conv2_tile="row", reuse_classifier_input=False, fuse_conv2_requant_relu=False,
            pair_conv2_chunks=False, kws_reply_weights=None, conv1_wide_tile="auto",
            reuse_wide_conv2_bias="auto", weight_buffer="none", image8_first_mode="plain"):
    src = work / "src"
    src.mkdir(parents=True, exist_ok=True)
    rtl = ROOT / "01_设计源码/处理器RTL"
    if weight_buffer != "none" and not (rtl / "epv32_wbuf36.v").is_file():
        raise RuntimeError("Weight buffer requested but rtl/epv32_wbuf36.v is missing")
    for name in ("alu", "core", "csr", "epv", "muldiv", "rf", "soc"):
        shutil.copy2(rtl / f"epv32_{name}.v", src)
    shutil.copy2(rtl / "epv32_defs.vh", src)
    shutil.copy2(ROOT / "01_设计源码/板级设计/epv32_pynq_top.v", src)
    weight_buffer_rtl = rtl / "epv32_wbuf36.v"
    if weight_buffer_rtl.is_file():
        shutil.copy2(weight_buffer_rtl, src)
    enabled_definitions = []
    if fuse_conv2_requant_relu or image8_first_mode not in ("plain", "packed"):
        enabled_definitions.append("EPV_ENABLE_VREQ4_RELU")
    if weight_buffer_rtl.is_file() and weight_buffer != "none":
        enabled_definitions.append("EPV_WBUF36_ENABLE")
    if enabled_definitions:
        definitions = src / "epv32_defs.vh"
        original = definitions.read_text(encoding="utf-8")
        definitions.write_text("".join(f"`define {name}\n" for name in enabled_definitions) + original,
                               encoding="utf-8")
    for name in ("epv32_hw.h", "platform.c", "crt0.S", "epv32_board.ld"):
        shutil.copy2(ROOT / "01_设计源码/固件运行库" / name, src)
    for name in ("build_overlay.tcl", "epv32_pynq.xdc", "run_epv32.py"):
        shutil.copy2(FLOW / name, work)
    defines = ["-DEPV32_PYNQ"]
    if wide_scalar_mac:
        defines.append("-DEPV32_WIDE_SCALAR_MAC")
    if reuse_classifier_input:
        defines.append("-DEPV32_REUSE_CLASSIFIER_INPUT")
    if pair_conv2_chunks:
        defines.append("-DEPV32_PAIR_CONV2_CHUNKS")
    link_options = []
    sources = ["crt0.S", "platform.c"]
    if fallback:
        shutil.copy2(ROOT / "01_设计源码/基准程序/epv_fallback.c", src)
        if fallback_selftest:
            for name in ("epv_selftest.c", "tmac_directed.c"):
                shutil.copy2(ROOT / "01_设计源码/基准程序" / name, src)
                sources.append(name)
            defines.append("-DEPV32_FALLBACK_SELFTEST")
        sources.append("epv_fallback.c")
    elif kws_source is None:
        for name in ("board_demo.c", "epv_selftest.c"):
            shutil.copy2(ROOT / "01_设计源码/基准程序" / name, src)
        shutil.copy2(cifar_weights or ROOT / "01_设计源码/基准程序/cifar_int8.h", src / "cifar_int8.h")
        sources += ["epv_selftest.c", "board_demo.c"]
    else:
        for name in ("kws_bench.c", "kws_runtime.c", "kws_runtime.h", "kws_autotile.h"):
            shutil.copy2(ROOT / "01_设计源码/语音程序" / name, src)
        for name in ("kws_int8.c", "kws_int8.h"):
            shutil.copy2(kws_source / name, src)
        defines.append("-DEPV32_PYNQ_KWS")
        temporal_model = kws_source / "kws_temporal_model.h"
        if temporal_model.is_file():
            shutil.copy2(temporal_model, src)
            shutil.copy2(ROOT / "01_设计源码/语音程序/kws_temporal.h", src)
            defines.append("-DEPV32_KWS_TEMPORAL")
        suffix_model = kws_source / "kws_suffix_model.h"
        if suffix_model.is_file():
            shutil.copy2(suffix_model, src)
            shutil.copy2(ROOT / "01_设计源码/语音程序/kws_suffix.h", src)
            defines.append("-DEPV32_KWS_SUFFIX")
        if kws_sliding_first:
            defines.append("-DEPV32_KWS_SLIDING_FIRST")
        if kws_generated_depthwise:
            from tools.autotile.kws import generate_depthwise

            generate_depthwise(kws_source, src)
            defines.append("-DEPV32_KWS_GENERATED_DEPTHWISE")
        sources += ["kws_runtime.c", "kws_int8.c", "kws_bench.c"]
        if kws_reply_weights is not None:
            reply = ROOT / "03_实验与结果/源码快照/reply_endpoints_20261205__reply_endpoint.c"
            shutil.copy2(reply, src)
            shutil.copy2(kws_reply_weights, src / "reply_weights.h")
            defines.extend(("-DEPV32_KWS_REPLY", "-DEPV32_REPLY_VECTOR"))
            sources.append(reply.name)
        if kws_trigger_profile and generate_kws_trigger(kws_trigger_profile, src):
            for name in ("kws_trigger.c", "kws_trigger.h"):
                shutil.copy2(ROOT / "01_设计源码/语音程序" / name, src)
            sources.append("kws_trigger.c")
            defines.append("-DEPV32_KWS_TRIGGER")
    if kws_source is not None or live_image:
        link_options.append("-Wl,--defsym=__host_feature_bytes=512")
    if live_image:
        defines.append("-DEPV32_PYNQ_LIVE_IMAGE")
    if profile_convolution:
        defines.append("-DEPV32_PYNQ_PROFILE_CONVOLUTION")
    if continuous_image:
        defines.append("-DEPV32_PYNQ_CONTINUOUS_IMAGE")
    if adaptive_image:
        defines.extend(("-DEPV32_PYNQ_ADAPTIVE_IMAGE", f"-DIMAGE_MIRROR_MARGIN={mirror_margin}"))
        defines.append(f"-DEPV32_IMAGE10_BALANCED_MARGIN={image10_balanced_margin}")
    if image_replay_bundle is not None:
        defines.append(f"-DEPV32_IMAGE10_SECONDARY_Q16={image_replay_scale(image_replay_bundle, image_replay_calibration)}")
    selections = {}
    if autotile:
        size, samples = generate_autotile(src, padded_input, compare_fusion, prepack_rgb, cifar_weights,
                                         rowwise_conv2, unroll_conv2, quadrant_head, paired_conv2, paired_conv1,
                                         sliding_window, convolution, selections, unroll_wide_conv2,
                                         image_replay_bundle, wide_conv2_tile, fuse_conv2_requant_relu,
                                         conv1_wide_tile, reuse_wide_conv2_bias, image8_first_mode)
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
    compiler_env = toolchain_environment(gcc_bin)
    subprocess.run([str(gcc), *RISCV_TARGET, "-O2", "-static", "-nostdlib", "-nostartfiles",
                    *defines, "-I.", *link_options, "-Tepv32_board.ld", "-Wl,-Map=firmware.map",
                    *sources, "-lgcc",
                    "-o", "firmware.elf"], cwd=src, env=compiler_env, check=True)
    subprocess.run([str(objcopy), "-O", "binary", "--gap-fill=0", "firmware.elf", "firmware.bin"],
                   cwd=src, env=compiler_env, check=True)
    (src / "firmware.defines").write_text("\n".join(defines) + "\n", encoding="ascii")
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
    if not default_board_files.is_dir():
        default_board_files = FLOW / "板卡文件"
    parser.add_argument("--board-files", type=Path, default=os.environ.get("EPV32_PYNQ_BOARD_FILES", default_board_files))
    add_compiler_argument(parser)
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
    parser.add_argument("--wide-scalar-mac", action="store_true", help="use VMAC4S in the wide image convolution")
    parser.add_argument("--image10-balanced-margin", type=int, default=5)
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
    parser.add_argument("--conv-kernel", choices=("auto", "single", "paired", "sliding", "wide"),
                        help="choose a generated convolution loop (live-image auto uses six outputs on compatible layers)")
    parser.add_argument("--profile-convolution", action="store_true",
                        help="return per-layer EPV memory, MAC and stall counts for live images")
    parser.add_argument("--continuous-image", action="store_true",
                        help="keep the RISC-V core running between successive uploaded images")
    parser.add_argument("--adaptive-image", action="store_true",
                        help="let the RISC-V core optionally mirror and reclassify an ambiguous image")
    parser.add_argument("--mirror-margin", type=int, default=2,
                        help="first-pass score gap that triggers a mirror pass (default: 2)")
    parser.add_argument("--suffix-input", action="store_true", help="enable the upper-band keyword input on the shared overlay")
    parser.add_argument("--shared-overlay", action="store_true",
                        help="allow ARM to replace RISC-V firmware in the same FPGA configuration")
    parser.add_argument("--weight-buffer", choices=("resident", "independent", "none"), default="none",
                        help="select the conv2 weight ranges compiled into this bitstream")
    parser.add_argument("--unroll-wide-conv2", action="store_true", help="unroll the channel loop of wide conv2")
    parser.add_argument("--pair-conv2-chunks", action="store_true",
                        help="process two 4-channel chunks per iteration in the tiled second convolution")
    parser.add_argument("--wide-conv2-tile", choices=("auto", "row", "persistent", "two-rows", "three-rows", "four-rows", "4x2", "4x4", "6x3"), default="row",
                        help="choose the scalar vector-MAC schedule for the 6 x 6 second convolution; auto uses 6x3 for 10x10 and 4x4 for 12x12")
    parser.add_argument("--fuse-conv2-requant-relu", action="store_true",
                        help="enable the combined requantization and ReLU instruction for tiled conv2")
    parser.add_argument("--image8-first-mode", default="plain",
                        choices=("plain", "fuse", "packed", "packf", "pack2", "pack4", "pack16"))
    parser.add_argument("--conv1-wide-tile", choices=("auto", "off", "3x3", "6x2", "2x6", "6x3", "3x6",
                                                       "4x3", "4x4", "5x2", "5x3"), default="auto",
                        help="use an explicit wide conv1 kernel; auto uses 4x4 for 10x10 and adopted 5x3 for 12x12; off restores the legacy 12x12 2x3 path")
    parser.add_argument("--reuse-wide-conv2-bias", choices=("auto", "off", "on"), default="auto",
                        help="keep conv2 bias in v12 across spatial tiles (auto enables for compact 12x12)")
    parser.add_argument("--cifar-weights", type=Path, metavar="HEADER",
                        help="use a compatible alternate CIFAR INT8 weight header")
    parser.add_argument("--quadrant-head", type=Path,
                        help="build with a four-quadrant INT8 classifier instead of global pooling")
    parser.add_argument("--reuse-classifier-input", action="store_true",
                        help="load each pooled vector once in the 128-feature classifier")
    parser.add_argument("--image-replay-bundle", type=Path,
                        help="build the experimental second model for 10 × 10 balanced replay")
    parser.add_argument("--image-replay-calibration", type=Path,
                        help="read the ratio calibrated for the chosen pair of image models")
    parser.add_argument("--compare-fusion", action="store_true",
                        help="compare fused and separate ReLU on the same compact RGB input")
    parser.add_argument("--kws", type=Path, nargs="?", const=ROOT / "01_设计源码/语音程序",
                        metavar="WEIGHTS_DIR", help="build WAV-to-board keyword inference using exported weights")
    parser.add_argument("--kws-generated-depthwise", action=argparse.BooleanOptionalAction,
                        help="generate both fused depthwise operators (default for --kws)")
    parser.add_argument("--kws-sliding-first", action=argparse.BooleanOptionalAction,
                        help="reuse first-layer filters and overlapping frames (default for --kws)")
    parser.add_argument("--kws-trigger-profile", type=Path,
                        help="embed a supported keyword score network for continuous requests")
    parser.add_argument("--kws-reply-weights", type=Path,
                        help="embed the experimental reply endpoint head in the keyword program")
    parser.add_argument("--fallback", choices=("native", "software"),
                        help="run the same convolution firmware with hardware EPV or trap emulation")
    parser.add_argument("--fallback-selftest", action="store_true",
                        help="run the instruction and ternary-dot checks before the fallback convolution")
    args = parser.parse_args()
    if args.wide_conv2_tile != "row" and not args.wide_scalar_mac:
        parser.error("--wide-conv2-tile requires --wide-scalar-mac")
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
    if args.adaptive_image and not args.continuous_image:
        parser.error("--adaptive-image requires --continuous-image")
    if not 0 <= args.mirror_margin <= 255:
        parser.error("--mirror-margin must be between 0 and 255")
    if args.shared_overlay and not args.adaptive_image:
        parser.error("--shared-overlay requires --adaptive-image")
    if args.profile_convolution and (not args.live_image or args.continuous_image):
        parser.error("--profile-convolution requires reset-per-image live inference")
    if args.kws and args.autotile:
        parser.error("--kws and --autotile select different firmware")
    if args.kws_generated_depthwise is not None and not args.kws:
        parser.error("--kws-generated-depthwise requires --kws")
    if args.kws_sliding_first is not None and not args.kws:
        parser.error("--kws-sliding-first requires --kws")
    if args.kws_trigger_profile and not args.kws:
        parser.error("--kws-trigger-profile requires --kws")
    kws_generated_depthwise = bool(args.kws and args.kws_generated_depthwise is not False)
    kws_sliding_first = bool(args.kws and args.kws_sliding_first is not False)
    if args.image8_first_mode != "plain" and not (
            args.live_image and args.conv1_wide_tile in ("3x3", "6x2", "2x6", "6x3", "3x6")):
        parser.error("--image8-first-mode requires a live 8x8 RGB tile with aligned inputs")
    if args.conv1_wide_tile != "auto" and not (args.autotile and args.prepack_rgb and not args.padded_input):
        parser.error("--conv1-wide-tile requires --autotile --prepack-rgb and compact RGB input")
    if args.conv1_wide_tile not in ("auto", "off") and args.cifar_weights:
        from tools.autotile.parser import load_model
        shape = load_model(str(args.cifar_weights), str(ROOT)).graph.input_shape[:2]
        edge = {"4x3": 10, "4x4": 10, "5x2": 12, "5x3": 12}.get(args.conv1_wide_tile, 8)
        required = (edge, edge)
        if shape != required:
            parser.error(f"--conv1-wide-tile {args.conv1_wide_tile} requires {required[0]}x{required[1]} CIFAR weights")
    if args.reuse_wide_conv2_bias != "auto" and not args.autotile:
        parser.error("--reuse-wide-conv2-bias requires --autotile")
    if args.fallback and (args.kws or args.autotile):
        parser.error("--fallback selects its own convolution firmware")
    if args.fallback_selftest and not args.fallback:
        parser.error("--fallback-selftest requires --fallback")
    if args.cifar_weights and (args.kws or args.fallback):
        parser.error("--cifar-weights needs a CIFAR firmware")
    if args.quadrant_head and not (args.autotile and args.cifar_weights):
        parser.error("--quadrant-head requires --autotile and --cifar-weights")
    if args.image_replay_bundle is not None and not (
            args.adaptive_image and args.quadrant_head and args.image10_balanced_margin == 10
            and args.mirror_margin != 10):
        parser.error("--image-replay-bundle requires adaptive four-quadrant images with balanced margin 10")
    if args.image_replay_calibration is not None and args.image_replay_bundle is None:
        parser.error("--image-replay-calibration requires --image-replay-bundle")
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
    if args.adaptive_image:
        default_folder += "_adaptive"
    if args.image_replay_bundle is not None:
        default_folder += "_replay"
    if args.shared_overlay:
        default_folder += "_shared"
    if args.profile_convolution:
        default_folder += "_profile"
    if args.conv1_wide_tile in ("4x3", "4x4"):
        default_folder += "_conv1wide" if args.conv1_wide_tile == "4x3" else "_conv1wide4x4"
    elif args.conv1_wide_tile in ("5x2", "5x3"):
        default_folder += f"_conv1wide{args.conv1_wide_tile}"
    if args.kws:
        default_folder = "epv32_kws"
        if not kws_generated_depthwise:
            default_folder += "_handwritten"
        if not kws_sliding_first:
            default_folder += "_original_first"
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
            profile_convolution=args.profile_convolution, continuous_image=args.continuous_image,
            adaptive_image=args.adaptive_image, kws_sliding_first=kws_sliding_first,
            mirror_margin=args.mirror_margin, kws_trigger_profile=args.kws_trigger_profile,
            wide_scalar_mac=args.wide_scalar_mac, unroll_wide_conv2=args.unroll_wide_conv2,
            image10_balanced_margin=args.image10_balanced_margin, image_replay_bundle=args.image_replay_bundle,
            image_replay_calibration=args.image_replay_calibration, wide_conv2_tile=args.wide_conv2_tile,
            reuse_classifier_input=args.reuse_classifier_input, fuse_conv2_requant_relu=args.fuse_conv2_requant_relu,
            pair_conv2_chunks=args.pair_conv2_chunks, kws_reply_weights=args.kws_reply_weights, conv1_wide_tile=args.conv1_wide_tile, reuse_wide_conv2_bias=args.reuse_wide_conv2_bias,
            image8_first_mode=args.image8_first_mode,
            weight_buffer=args.weight_buffer)
    if args.shared_overlay:
        shutil.copy2(work / "src/firmware.bin", work / "image.bin")
    if not args.prepare_only:
        weight_ranges = []
        if args.shared_overlay:
            from build_resident import build_resident
            image10_margin = args.image10_balanced_margin
            image10_defines = (work / "image10/src/firmware.defines").read_text(encoding="ascii").splitlines()
            for define in image10_defines:
                if define.startswith("-DEPV32_IMAGE10_BALANCED_MARGIN="):
                    image10_margin = int(define.rsplit("=", 1)[1])
            build_resident(work.parent, args.gcc_bin.resolve(), image10_margin)
            if args.weight_buffer == "resident":
                layout = json.loads((work / "resident_weight_layout.json").read_text(encoding="utf-8"))
                for index, name in enumerate(("image10", "image8")):
                    item = layout["images"][name]
                    weight_ranges.append((item["address"], item["address"] + item["bytes"], index))
            elif args.weight_buffer == "independent":
                nm = args.gcc_bin / "riscv64-unknown-elf-nm.exe"
                listing = subprocess.check_output([str(nm), "-S", str(work / "image10/src/firmware.elf")],
                                                  env=toolchain_environment(args.gcc_bin), text=True)
                for line in listing.splitlines():
                    fields = line.split()
                    if len(fields) == 4 and fields[3] == "at_cifar10_int8_w_conv2":
                        start = int(fields[0], 16)
                        weight_ranges.append((start, start + int(fields[1], 16), 0))
                        break
                if not weight_ranges:
                    raise RuntimeError("AutoTile conv2 weight symbol not found")
        elif args.autotile and args.weight_buffer == "independent":
            nm = args.gcc_bin / "riscv64-unknown-elf-nm.exe"
            listing = subprocess.check_output([str(nm), "-S", str(work / "src/firmware.elf")],
                                              env=toolchain_environment(args.gcc_bin), text=True)
            for line in listing.splitlines():
                fields = line.split()
                if len(fields) == 4 and fields[3] == "at_cifar10_int8_w_conv2":
                    start = int(fields[0], 16)
                    weight_ranges.append((start, start + int(fields[1], 16), 0))
                    break
            if not weight_ranges:
                raise RuntimeError("AutoTile conv2 weight symbol not found")
        elif args.weight_buffer != "none":
            parser.error("--weight-buffer requires --shared-overlay or --autotile")
        if weight_ranges:
            top = work / "src/epv32_pynq_top.v"
            text = top.read_text(encoding="utf-8")
            for start, end, index in weight_ranges:
                for suffix, value in (("BASE", start), ("END", end)):
                    old = f"parameter [31:0] WBUF{index}_{suffix} = 32'd0"
                    if text.count(old) != 1:
                        raise RuntimeError(f"Weight-buffer parameter anchor changed: {old}")
                    text = text.replace(old, f"parameter [31:0] WBUF{index}_{suffix} = 32'd{value}")
            top.write_text(text, encoding="utf-8")
        design = "kws" if args.kws else "cifar-live" if args.live_image else "cifar"
        if args.axi_word_input:
            design = "cifar-continuous" if args.continuous_image else "cifar-axi32"
        if args.adaptive_image:
            design = "cifar-adaptive"
        if args.shared_overlay:
            design = "shared-suffix" if args.suffix_input else "shared"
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
