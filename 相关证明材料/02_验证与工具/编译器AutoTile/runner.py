"""One-command parse -> search -> generate -> compile -> Verilator -> atomic archive."""
from __future__ import annotations

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.path.insert(0, str(ROOT / "02_验证与工具/流程脚本"))
from atomic_json import write_json_atomic
import toolchain_env as tc_env

from .bench import generate_cifar_bench, generate_kws_bench
from .codegen import (generate_api_header, generate_expected_header, generate_model_c,
                      generate_weights_header, ident, weight_arrays)
from .gate import validate_archive
from .parser import load_model, write_model, sha256_file
from .reference import validate_model_reference
from .search import TileConfig, search

TC = tc_env.find_toolchain_dir() or Path("")
try:
    BASH = tc_env.find_bash()
except FileNotFoundError:
    BASH = Path("bash")
PY = sys.executable


def atomic(path, obj):
    return write_json_atomic(os.fspath(path), obj)


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def onnx_adapter_status() -> dict:
    return {"format": "ONNX", "status": "UNSUPPORTED",
            "reason": "DEPENDENCY_MISSING" if importlib.util.find_spec("onnx") is None
                      else "BACKEND_NOT_IMPLEMENTED"}


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def run_command(cmd: list[str], log_path: Path, env_extra: dict | None = None,
                timeout: int = 2400) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["PATH"] = str(TC) + os.pathsep + env.get("PATH", "")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if env_extra:
        env.update(env_extra)
    proc = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, timeout=timeout)
    output = proc.stdout.decode("utf-8", "replace") + proc.stderr.decode("utf-8", "replace")
    write_text(log_path, "$ " + " ".join(str(v) for v in cmd) + "\n" + output)
    return proc


def ensure_simulator(force: bool, logs: Path) -> dict:
    import sim_fingerprint
    plan = sim_fingerprint.plan("cert")
    was_stale = bool(force or plan["stale"])
    if was_stale:
        proc = run_command([str(BASH), "02_验证与工具/流程脚本/build_sim.sh"], logs / "build_sim.log",
                           {"FORCE": "1" if force or plan["stale"] else "0"}, timeout=1800)
        if proc.returncode or "BUILD_SIM_OK" not in proc.stdout.decode("utf-8", "replace"):
            raise RuntimeError(f"Verilator build failed rc={proc.returncode}; see {logs / 'build_sim.log'}")
        sim_fingerprint.write_sidecar("cert")
    plan = sim_fingerprint.plan("cert")
    if plan["stale"]:
        raise RuntimeError(f"simulator fingerprint stale after build: {plan['reasons']}")
    return {"fingerprint": plan["fingerprint"], "n_sources": plan["n_sources"],
            "exe_sha256": plan["exe_sha256"], "rebuilt": was_stale}


def parse_uart(text: str, keys: tuple[str, ...]) -> dict[str, int]:
    result = {}
    for key in keys:
        match = re.search(rf"(?m)^{re.escape(key)} (\d+)$", text.replace("\r\n", "\n"))
        if not match:
            raise RuntimeError(f"UART missing {key}; output={text[:500]!r}")
        result[key] = int(match.group(1))
    return result


def simulate(bench_rel: str, tag: str, max_cyc: int, logs: Path) -> tuple[dict, dict]:
    name = Path(bench_rel).stem
    result_rel = Path("03_实验与结果/results/sim") / f"{name}_{tag}.json"
    cmd = [PY, "02_验证与工具/流程脚本/rt.py", "bench", bench_rel, "--max-cyc", str(max_cyc),
           "--no-trace", "--tag", tag]
    proc = run_command(cmd, logs / f"{name}.log", timeout=2400)
    if not (ROOT / result_rel).is_file():
        raise RuntimeError(f"simulation produced no archive {result_rel}; rc={proc.returncode}")
    with open(ROOT / result_rel, encoding="utf-8") as handle:
        sim = json.load(handle)
    if proc.returncode or sim.get("verdict") != "PASS":
        raise RuntimeError(f"simulation failed rc={proc.returncode} verdict={sim.get('verdict')} "
                           f"code={sim.get('commit_val')} uart={sim.get('uart','')[:500]!r}")
    return sim, {"result": result_rel.as_posix(), "command": " ".join(cmd)}


def compile_generated_model(model, out: Path, generated: Path, search_doc: dict,
                            logs: Path, is_cifar: bool) -> dict:
    prefix = ident(model.graph.name)
    plan = {name: TileConfig(**cfg) for name, cfg in search_doc["selected"].items()}
    arrays = weight_arrays(model.graph, plan)
    weights_name = f"autotile_{prefix}_weights.h"
    api_name = f"autotile_{prefix}.h"
    model_name = f"autotile_{prefix}.c"
    expected_name = f"autotile_{prefix}_expected.h"
    model_c, allocation = generate_model_c(model.graph, plan, arrays, weights_name)
    reference = validate_model_reference(model)
    write_text(generated / weights_name, generate_weights_header(model.graph, plan, arrays))
    write_text(generated / api_name, generate_api_header(model.graph))
    write_text(generated / model_name, model_c)
    write_text(generated / expected_name, generate_expected_header(model.graph, reference, model.test_inputs))
    model_json = out / "models" / f"{prefix}.json"
    write_model(str(model_json), model)
    if is_cifar:
        bench_name = "autotile_cifar_compare.c"
        bench = generate_cifar_bench(model, ROOT / "01_设计源码/基准程序/nn_cifar.c", generated)
    else:
        bench_name = "autotile_kws_bench.c"
        bench = generate_kws_bench(model)
    write_text(generated / bench_name, bench)
    files = [weights_name, api_name, model_name, expected_name, bench_name]
    records = [{"path": "generated/" + name, "sha256": sha256_file(generated / name),
                "bytes": (generated / name).stat().st_size} for name in files]
    return {"prefix": prefix, "plan": plan, "arrays": arrays, "allocation": allocation,
            "reference": reference, "files": records, "bench": (generated / bench_name).relative_to(ROOT).as_posix(),
            "model_json": model_json.relative_to(ROOT).as_posix(),
            "model_sha256": sha256_file(model_json)}


def make_report(data: dict) -> str:
    perf = data.get("performance", {})
    cifar = perf.get("cifar", {})
    kws = perf.get("kws", {})
    corr = data.get("correctness", {})
    lines = [
        "# EPV-AutoTile 实施报告", "",
        "## 交付文件", "",
        "- `02_验证与工具/编译器AutoTile/`：IR、项目 JSON/头文件适配、严格校验、tiling/Pareto、v0–v7 静态分配、intrinsics C/权重头生成、参考模型、仿真归档与独立门。",
        "- `03_实验与结果/results/opt/autotile/generated/`：CIFAR-10 与 KWS 的可调用 C、API/权重/参考头及逐字节比对台。",
        "- `03_实验与结果/结构化记录/opt__autotile__run.json`、`search.json`、`config.json`、`models/*.json`：同代归档；JSON 均经 `02_验证与工具/流程脚本/atomic_json.py`。", "",
        "## 复跑命令", "",
        "```bash", "python tools/autotile/run.py --input results/bench/cifar10_int8.json --out results/opt/autotile --sim --build-sim",
        "python tools/autotile/gate.py results/opt/autotile/run.json --pytest", "```", "",
        "## 前后指标（Verilator 实测；搜索成本不是周期）", "",
        "| CIFAR-10，24 张真实测试图 | 周期 | 生成/手写 EPV |",
        "|---|---:|---:|",
    ]
    if cifar:
        lines += [f"| 手写标量 C | {cifar.get('hand_scalar_cycles')} | {cifar.get('scalar_vs_hand_epv')}× |",
                  f"| 手写 EPV | {cifar.get('hand_epv_cycles')} | 1.000× |",
                  f"| AutoTile 选中配置 | {cifar.get('generated_cycles')} | {cifar.get('generated_vs_hand_epv')}× |"]
    else:
        lines.append("| 未仿真 | — | — |")
    lines += ["", f"搜索覆盖 {data.get('search',{}).get('candidate_count',0)} 个候选；Pareto 目标为静态流量/操作估计，`measured=false`，未冒充实测调优。",
              f"KWS 1D 可调用接口：{kws.get('generated_cycles','未仿真')} 周期（3 条确定性向量，不是训练模型精度）。", "",
              "## 正确性", "",
              f"- CIFAR：标量 C ↔ 手写 EPV ↔ AutoTile ↔ Python 参考，逐层逐字节比较；不一致数 {corr.get('cifar',{}).get('mismatches','未运行')}。",
              f"- KWS：Conv1D/ReLU/MaxPool/FC 每层与输出逐字节比较；不一致数 {corr.get('kws',{}).get('mismatches','未运行')}。", "",
              "## 未关闭项", "",
              "- 未烧写、未上板、未做 FPGA 实测；Verilator 存储为单周期理想模型。",
              "- tiling 选择基于静态成本模型；未把候选逐个编译成周期真值。",
              "- KWS 交付的是可调用 1D 编译接口与数值夹具，不是训练后的关键词识别精度。",
              f"- 不支持 ONNX（{data.get('adapters', {}).get('onnx', {}).get('reason', 'BACKEND_NOT_IMPLEMENTED')}）；项目模型优先由现有导出 JSON 加真实权重头解析，缺件直接定位失败。", ""]
    return "\n".join(lines)


def run(args) -> dict:
    started = utc()
    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    generated = out / "generated"
    logs = out / "logs"
    for directory in (out, generated, logs, out / "models"):
        directory.mkdir(parents=True, exist_ok=True)
    input_path = Path(args.input)
    if not input_path.is_absolute():
        input_path = ROOT / input_path
    kws_path = Path(args.kws)
    if not kws_path.is_absolute():
        kws_path = ROOT / kws_path
    manifest = {
        "schema": "epv-autotile-run-v1", "started_utc": started,
        "command": " ".join(sys.argv), "archive_dir": out.relative_to(ROOT).as_posix()
                  if out.is_relative_to(ROOT) else out.as_posix(),
        "input": {"path": input_path.relative_to(ROOT).as_posix() if input_path.is_relative_to(ROOT) else input_path.as_posix(),
                  "sha256": sha256_file(input_path)},
        "gate": "PENDING", "gate_problems": [], "open_items": [
            "No board burn or FPGA timing; Verilator uses the project's single-cycle ideal memory.",
            "Tile selection is a static cost-model search, not measured autotuning.",
            "KWS is a callable 1D compiler interface with deterministic vectors, not trained accuracy.",
            "ONNX is intentionally unsupported; project JSON+header is the prioritized adapter.",
        ],
        "adapters": {"onnx": onnx_adapter_status()},
    }
    try:
        cifar = load_model(str(input_path), str(ROOT))
        kws = load_model(str(kws_path), str(ROOT))
        if cifar.graph.name != "cifar10_int8":
            raise RuntimeError("CIFAR comparison requires the project cifar10_int8 model")
        manifest["kws_input"] = {"path": kws_path.relative_to(ROOT).as_posix()
                                 if kws_path.is_relative_to(ROOT) else kws_path.as_posix(),
                                 "sha256": sha256_file(kws_path)}
        cifar_search = search(cifar.graph)
        kws_search = search(kws.graph)
        combined = {"cost_model": "static traffic/operation units; NOT measured cycles",
                    "measured": False, "candidate_count": cifar_search["candidate_count"] + kws_search["candidate_count"],
                    "pareto_objectives": cifar_search["pareto_objectives"],
                    "models": {"cifar10_int8": cifar_search, "kws_smoke": kws_search}}

        combined["layers"] = cifar_search["layers"] + kws_search["layers"]
        combined["selected"] = {**cifar_search["selected"], **{f"kws:{k}": v for k, v in kws_search["selected"].items()}}
        atomic(out / "search.json", combined)
        atomic(out / "config.json", {"selected": combined["selected"], "measured": False,
                                                "selection_basis": combined["cost_model"]})
        manifest["search"] = {"cost_model": combined["cost_model"], "measured": False,
                              "candidate_count": combined["candidate_count"],
                              "pareto_objectives": combined["pareto_objectives"],
                              "selected": combined["selected"], "archive": "search.json",
                              "sha256": sha256_file(out / "search.json")}
        cifar_gen = compile_generated_model(cifar, out, generated, cifar_search, logs, True)
        kws_gen = compile_generated_model(kws, out, generated, kws_search, logs, False)
        manifest["normalized_model"] = {"path": "models/cifar10_int8.json",
                                        "sha256": cifar_gen["model_sha256"]}
        manifest["normalized_models"] = [
            {"path": cifar_gen["model_json"], "sha256": cifar_gen["model_sha256"]},
            {"path": kws_gen["model_json"], "sha256": kws_gen["model_sha256"]},
        ]
        manifest["generated_files"] = cifar_gen["files"] + kws_gen["files"]
        manifest["register_allocation"] = {"cifar10_int8": cifar_gen["allocation"],
                                            "kws_smoke": kws_gen["allocation"]}
        manifest["reference"] = {
            "cifar10_int8": {k: v for k, v in cifar_gen["reference"].items() if k != "per_layer"},
            "kws_smoke": {k: v for k, v in kws_gen["reference"].items() if k != "per_layer"},
        }
        manifest["source_files"] = [
            {"path": "01_设计源码/基准程序/nn_cifar.c", "sha256": sha256_file(ROOT / "01_设计源码/基准程序/nn_cifar.c")},
            {"path": "01_设计源码/基准程序/cifar_int8.h", "sha256": sha256_file(ROOT / "01_设计源码/基准程序/cifar_int8.h")},
            {"path": kws_path.relative_to(ROOT).as_posix() if kws_path.is_relative_to(ROOT) else kws_path.as_posix(),
             "sha256": sha256_file(kws_path)},
        ]
        manifest["correctness"] = {"cifar": {"status": "NOT_RUN"}, "kws": {"status": "NOT_RUN"}}
        manifest["performance"] = {"basis": "NOT_MEASURED"}
        manifest["tests"] = {"pytest_returncode": None}
        if args.sim:
            sim_info = ensure_simulator(args.build_sim, logs)
            manifest["simulator"] = sim_info
            csim, cmeta = simulate(cifar_gen["bench"], "autotile", args.max_cyc, logs)
            kv = parse_uart(csim["uart"], ("NSAMP", "REF_CYC", "EPV_CYC", "AUTO_CYC", "REF_INST",
                                           "EPV_INST", "AUTO_INST", "MISMATCH_SCALAR_EPV",
                                           "MISMATCH_AUTO_SCALAR", "MISMATCH_AUTO_EPV",
                                           "MISMATCH_PY_SCALAR", "MISMATCH_PY_AUTO", "MISMATCH_PY_EPV"))
            if "AUTOTILE_CIFAR_DONE" not in csim["uart"]:
                raise RuntimeError("CIFAR simulation has no done marker")
            atomic(out / "cifar_sim.json", csim)
            mismatches = sum(v for k, v in kv.items() if k.startswith("MISMATCH_"))
            manifest["correctness"]["cifar"] = {
                "status": "PASS" if mismatches == 0 else "FAIL", "samples": kv["NSAMP"],
                "verdict": csim["verdict"], "commit_val": csim["commit_val"],
                "mismatches": mismatches, **kv,
                "total_cycles": csim["cycles"], "total_retired": csim["retired"],
                "auto_cycles": kv["AUTO_CYC"], "auto_instret": kv["AUTO_INST"],
                "sim_archive": "cifar_sim.json", "sim_source_archive": cmeta["result"],
            }
            ksim, kmeta = simulate(kws_gen["bench"], "autotile", min(args.max_cyc, 2_000_000), logs)
            kkv = parse_uart(ksim["uart"], ("NSAMP", "AUTO_CYC", "AUTO_INST", "MISMATCH",
                                           "MISMATCH_SCALAR_AUTO", "MISMATCH_PY_SCALAR", "MISMATCH_PY_AUTO"))
            if "AUTOTILE_KWS_DONE" not in ksim["uart"]:
                raise RuntimeError("KWS simulation has no done marker")
            atomic(out / "kws_sim.json", ksim)
            manifest["correctness"]["kws"] = {
                "status": "PASS" if all(kkv[key] == 0 for key in
                                          ("MISMATCH", "MISMATCH_SCALAR_AUTO", "MISMATCH_PY_SCALAR", "MISMATCH_PY_AUTO")) else "FAIL",
                "samples": kkv["NSAMP"],
                "verdict": ksim["verdict"], "commit_val": ksim["commit_val"],
                "mismatches": sum(kkv[key] for key in
                                  ("MISMATCH_SCALAR_AUTO", "MISMATCH_PY_SCALAR", "MISMATCH_PY_AUTO")), **kkv,
                "total_cycles": ksim["cycles"], "total_retired": ksim["retired"],
                "auto_cycles": kkv["AUTO_CYC"], "auto_instret": kkv["AUTO_INST"],
                "sim_archive": "kws_sim.json", "sim_source_archive": kmeta["result"],
            }
            c = manifest["correctness"]["cifar"]
            manifest["performance"] = {
                "basis": "VERILATOR_CYCLE_MEASURED", "measured": True,
                "cifar": {
                    "hand_scalar_cycles": c["REF_CYC"], "hand_epv_cycles": c["EPV_CYC"],
                    "generated_cycles": c["AUTO_CYC"],
                    "scalar_vs_hand_epv": round(c["REF_CYC"] / c["EPV_CYC"], 3),
                    "scalar_vs_generated": round(c["REF_CYC"] / c["AUTO_CYC"], 3),
                    "hand_epv_vs_generated": round(c["EPV_CYC"] / c["AUTO_CYC"], 3),
                    "generated_vs_hand_epv": round(c["AUTO_CYC"] / c["EPV_CYC"], 3),
                    "hand_scalar_instret": c["REF_INST"], "hand_epv_instret": c["EPV_INST"],
                    "generated_instret": c["AUTO_INST"],
                },
                "kws": {"generated_cycles": kkv["AUTO_CYC"], "generated_instret": kkv["AUTO_INST"]},
            }
        if not args.skip_tests:
            proc = run_command([PY, "-m", "pytest", "02_验证与工具/测试与自检", "-q"], logs / "pytest.log", timeout=600)
            manifest["tests"] = {"pytest_returncode": proc.returncode,
                                 "command": f"{PY} -m pytest tools/autotile/tests -q"}
        else:
            manifest["tests"] = {"pytest_returncode": None, "skipped": True}
        manifest["gate"] = "PASS"
        problems = validate_archive(manifest, str(ROOT), require_sim=args.sim)
        manifest["gate_problems"] = problems
        manifest["gate"] = "PASS" if not problems else "FAIL"
    except Exception as exc:
        manifest["gate"] = "FAIL"
        manifest["gate_problems"] = [f"{type(exc).__name__}: {exc}"]
    manifest["finished_utc"] = utc()
    atomic(out / "run.json", manifest)
    write_text(out.parent / "autotile_report.md", make_report(manifest))
    print("AUTOTILE_%s candidates=%s cifar=%s kws=%s problems=%d" % (
        manifest["gate"], manifest.get("search", {}).get("candidate_count"),
        manifest.get("correctness", {}).get("cifar", {}).get("mismatches"),
        manifest.get("correctness", {}).get("kws", {}).get("mismatches"),
        len(manifest["gate_problems"])))
    for problem in manifest["gate_problems"]:
        print("  PROBLEM:", problem)
    print("ARCHIVE", (out / "run.json").as_posix())
    return manifest


def build_arg_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="03_实验与结果/结构化记录/cifar10_int8.json")
    parser.add_argument("--kws", default="02_验证与工具/编译器AutoTile/kws.json")
    parser.add_argument("--out", default="03_实验与结果/results/opt/autotile")
    parser.add_argument("--sim", dest="sim", action="store_true", default=True,
                        help="compile and run both generated benches in Verilator (default)")
    parser.add_argument("--no-sim", dest="sim", action="store_false",
                        help="only parse/search/generate; archive remains partial")
    parser.add_argument("--build-sim", action="store_true", help="force a clean Verilator rebuild")
    parser.add_argument("--skip-tests", action="store_true")
    parser.add_argument("--max-cyc", type=int, default=90_000_000)
    return parser
