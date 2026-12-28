#!/usr/bin/env python3
"""Rebuild the three packaged weight-buffer overlays without legacy E: inputs."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import string
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
DAY14 = REPO / "03_实验与结果/results/bench/night_road_next10/day14_resident_weight_buffer"
FLOW = REPO / "02_验证与工具/flow/pynq_z2"
TARGETS = {
    "resident": {
        "release": "image_night12_wbuf36_resident_30mhz",
        "firmware": "current12",
        "label": "current12 resident",
    },
    "independent": {
        "release": "image_night12_wbuf36_independent_30mhz",
        "firmware": "current12",
        "label": "current12 independent",
    },
    "current10_resident": {
        "release": "image10_wbuf36_resident_30mhz",
        "firmware": "current10",
        "label": "current10 resident",
    },
}
RTL_NAMES = ("epv32_core.v", "epv32_alu.v", "epv32_rf.v", "epv32_csr.v",
             "epv32_muldiv.v", "epv32_epv.v", "epv32_soc.v", "epv32_defs.vh",
             "epv32_wbuf36.v", "board/epv32_pynq_top.v")
BASE_NAMES = ("build_overlay.tcl", "epv32_pynq.xdc", "run_epv32.py")
CREATED_MAPPING = None
PACKAGE_NAMES = ("epv32_pynq.bit", "epv32_pynq.hwh", "resident.bin",
                 "resident_weight_layout.json", "weight_buffer.json",
                 "utilization_placed.rpt", "timing_summary_routed.rpt",
                 "image.bin", "image10.bin", "kws.bin", "kws_events.bin",
                 "cifar_input.txt", "cifar_input10.txt")


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def record(path):
    path = path.resolve()
    return {"absolute_path": str(path), "bytes": path.stat().st_size, "sha256": sha(path)}


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def prepare_base(base):
    src = base / "src"
    src.mkdir(parents=True, exist_ok=True)
    for name in BASE_NAMES:
        shutil.copy2(FLOW / name, base / name)
    marker = base / "source_base.json"
    write_json(marker, {
        "description": "Minimal source-only base; production RTL is copied by build_candidate.py.",
        "files": [record(FLOW / name) for name in BASE_NAMES],
        "created_utc": datetime.now(timezone.utc).isoformat(),
    })


def source_records(base, firmware12, firmware10, board_files):
    records = []
    for name in BASE_NAMES:
        records.append({"role": "base", **record(base / name)})
    for name in RTL_NAMES:
        records.append({"role": "production_rtl", **record(REPO / "rtl" / name)})
    for path in sorted(board_files.rglob("*")):
        if path.is_file():
            records.append({"role": "board_files", **record(path)})
    for tier in (firmware12, firmware10):
        for path in sorted(tier.rglob("*")):
            if path.is_file():
                records.append({"role": "firmware", **record(path)})
    return records


def validate(firmware12, firmware10, packages):
    problems = []
    for tier in (firmware12, firmware10):
        resident = tier / "resident.bin"
        layout = tier / "resident_weight_layout.json"
        if not resident.is_file() or not layout.is_file():
            problems.append(f"Missing packaged resident firmware or layout: {tier}")
            continue
        if resident.stat().st_size > 48 * 1024:
            problems.append(f"Resident firmware exceeds 48 KiB: {resident}")
        parsed = json.loads(layout.read_text(encoding="utf-8"))
        for name in ("image10", "image8"):
            if name not in parsed.get("images", {}):
                problems.append(f"Missing {name} in {layout}")
    for target, spec in TARGETS.items():
        path = packages[target] / "weight_buffer.json"
        if not path.is_file():
            problems.append(f"Missing packaged weight-buffer metadata: {path}")
            continue
        expected = json.loads(path.read_text(encoding="utf-8"))
        if not 1 <= len(expected["ranges"]) <= 2:
            problems.append(f"Unexpected weight-buffer ranges in {path}")
        if expected.get("bit_sha256") != sha(packages[target] / "epv32_pynq.bit"):
            problems.append(f"Packaged bitstream hash mismatch: {packages[target]}")
        if expected.get("resident_sha256") != sha(packages[target] / "resident.bin"):
            problems.append(f"Packaged firmware hash mismatch: {packages[target]}")
    return problems


def copy_tree_record(source, destination, records, role):
    if destination.exists():
        shutil.rmtree(destination)
    shutil.copytree(source, destination)
    for path in sorted(source.rglob("*")):
        if path.is_file():
            item = {"role": role, "original": record(path), "prepared": record(destination / path.relative_to(source))}
            item["hash_matches"] = item["original"]["sha256"] == item["prepared"]["sha256"]
            records.append(item)


def prepare(args, base, firmware12, firmware10, packages, output_root):
    prepared = output_root / "prepared"
    if prepared.exists():
        shutil.rmtree(prepared)
    prepared.mkdir(parents=True)
    copy_records = []
    copy_tree_record(base, prepared / "source_base", copy_records, "base")
    originals = source_records(base, firmware12, firmware10, args.board_files)
    (prepared / "rtl").mkdir()
    for name in RTL_NAMES:
        source = REPO / "rtl" / name
        destination = prepared / "rtl" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        copy_records.append({"role": "production_rtl", "original": record(source), "prepared": record(destination)})
    copy_tree_record(args.board_files, prepared / "board_files", copy_records, "board_files")
    for tier_name, tier in (("current12", firmware12), ("current10", firmware10)):
        copy_tree_record(tier, prepared / "firmware" / tier_name / "shared", copy_records, "firmware")
    # Preserve the directory layout expected by the day14 simulation scripts.
    independent = prepared / "firmware/current12/image10/src"
    independent.mkdir(parents=True)
    shutil.copy2(firmware12 / "image10.bin", independent / "firmware.bin")
    for target, package in packages.items():
        destination = prepared / "packages" / target
        destination.mkdir(parents=True)
        for name in PACKAGE_NAMES:
            source = package / name
            if source.is_file():
                shutil.copy2(source, destination / name)
                copy_records.append({"role": f"package:{target}", "original": record(source), "prepared": record(destination / name)})
    for item in copy_records:
        item["hash_matches"] = item["original"]["sha256"] == item["prepared"]["sha256"]
    report = {
        "status": "prepared" if all(item["hash_matches"] for item in copy_records) else "copy_mismatch",
        "base": {"absolute_path": str(base.resolve()), "directory": True,
                 "files": [record(base / name) for name in BASE_NAMES]},
        "base_effective": {
            "absolute_path": str(base.resolve()),
            "build_command_passes_base": True,
            "copied_files": [{"name": name, **record(base / name),
                              "prepared": record(prepared / "source_base" / name)} for name in BASE_NAMES],
        },
        "sources": originals,
        "copies": copy_records,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    write_json(prepared / "copy_manifest.json", report)
    if report["status"] != "prepared":
        raise RuntimeError(f"Prepared copy hash mismatch: {prepared / 'copy_manifest.json'}")
    print(json.dumps({"status": report["status"], "manifest": str(prepared / "copy_manifest.json"),
                      "base": str(base.resolve()), "files": len(copy_records)}, ensure_ascii=False, indent=2))


def subst_mappings():
    existing = subprocess.check_output(["subst"], text=True, encoding="gb18030", errors="replace")
    result = []
    for line in existing.splitlines():
        match = re.match(r"([A-Za-z]:\\:)\s*=>\s*(.*)", line.strip())
        if match:
            result.append((match.group(1)[:2] + "\\", Path(match.group(2)).resolve()))
    return result


def short_workspace_drive(workspace=HERE):
    """Map this directory to a drive letter so Vivado stays below MAX_PATH."""
    global CREATED_MAPPING
    workspace = workspace.resolve()
    if sys.platform != "win32":
        return workspace
    for root, target in subst_mappings():
        if target == workspace:
            return Path(root)
    for letter in string.ascii_uppercase:
        root = f"{letter}:\\"
        if Path(root).exists():
            continue
        proc = subprocess.run(["subst", letter + ":", str(workspace)], capture_output=True, text=True)
        if proc.returncode == 0:
            CREATED_MAPPING = Path(root)
            return CREATED_MAPPING
    raise RuntimeError("No free drive letter for the Vivado MAX_PATH workaround")


def release_created_mapping(workspace=HERE):
    """Release only a mapping created by this process, never a pre-existing one."""
    global CREATED_MAPPING
    if CREATED_MAPPING is None:
        return
    root = CREATED_MAPPING
    CREATED_MAPPING = None
    if any(Path(mapped_root) == root and target == workspace.resolve() for mapped_root, target in subst_mappings()):
        subprocess.run(["subst", str(root)[:2], "/d"], check=True, capture_output=True, text=True)


def run_build(args, output_root):
    workspace = short_workspace_drive(output_root)
    command = [sys.executable, "-X", "utf8", "-B", str(DAY14 / "build_candidate.py"),
               "--base", str(workspace / "prepared/source_base"),
               "--rtl-root", str(workspace / "prepared/rtl"),
               "--board-files", str(workspace / "prepared/board_files"),
               "--firmware", str(workspace / "prepared/firmware/current12/shared"),
               "--current10", str(workspace / "prepared/firmware/current10/shared"),
               "--work-root", str(workspace / "work"), "--result-root", str(workspace),
               "--vivado", str(args.vivado), "--target", args.target, "--force", "--no-stage"]
    (output_root / "logs").mkdir(exist_ok=True)
    log = output_root / "logs/build_candidate_command.log"
    with log.open("w", encoding="utf-8") as stream:
        stream.write("$ " + subprocess.list2cmdline(command) + "\n")
        stream.flush()
        proc = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
    if proc.returncode:
        raise RuntimeError(f"Build failed with exit code {proc.returncode}; see {log}")
    return command


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=HERE / "source_base")
    parser.add_argument("--output-root", type=Path, default=HERE,
                        help="write prepared inputs, build reports and bitstreams here")
    parser.add_argument("--firmware", type=Path, default=REPO / "03_实验与结果/results/pynq_z2/image_night12_wbuf36_resident_30mhz")
    parser.add_argument("--current10", type=Path, default=REPO / "03_实验与结果/results/pynq_z2/image10_wbuf36_resident_30mhz")
    parser.add_argument("--board-files", type=Path, default=FLOW / "board_files")
    parser.add_argument("--vivado", type=Path, default=Path("E:/AMDDesignTools/2026.1/Vivado/bin/vivado.bat"))
    parser.add_argument("--target", choices=("resident", "independent", "current10_resident", "all"), default="all")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="validate inputs and Vivado without preparing or building")
    mode.add_argument("--prepare-only", action="store_true", help="copy and hash all inputs without Vivado")
    args = parser.parse_args()
    args.output_root = args.output_root.resolve()
    args.output_root.mkdir(parents=True, exist_ok=True)
    if args.base == HERE / "source_base" and args.output_root != HERE:
        args.base = args.output_root / "source_base"
    firmware12 = args.firmware.resolve()
    firmware10 = args.current10.resolve()
    packages = {target: (REPO / "03_实验与结果/results/pynq_z2" / spec["release"]).resolve()
                for target, spec in TARGETS.items()}
    problems = []
    for path in (firmware12, firmware10, args.board_files.resolve()):
        if not path.exists():
            problems.append(f"Missing input: {path}")
    if not args.base.exists() and not args.check and not args.prepare_only:
        problems.append(f"Missing source base: {args.base}")
    if not args.vivado.is_file():
        problems.append(f"Vivado not found: {args.vivado}")
    if problems:
        for problem in problems:
            print(problem, file=sys.stderr)
        raise SystemExit(2)
    if args.check:
        prepare_base(args.base)
        problems = validate(firmware12, firmware10, packages)
        version = subprocess.run([str(args.vivado), "-version"], capture_output=True, text=True,
                                 encoding="utf-8", errors="replace")
        report = {"status": "ok" if not problems and "vivado v" in (version.stdout + version.stderr).lower() else "failed",
                  "vivado": str(args.vivado.resolve()), "vivado_version": version.stdout + version.stderr,
                  "vivado_version_exit_code": version.returncode,
                  "firmware_current12": record(firmware12 / "resident.bin"),
                  "firmware_current10": record(firmware10 / "resident.bin"),
                  "sources": source_records(args.base, firmware12, firmware10, args.board_files),
                  "problems": problems, "created_utc": datetime.now(timezone.utc).isoformat()}
        write_json(args.output_root / "check.json", report)
        print(json.dumps({key: value for key, value in report.items() if key != "sources"}, ensure_ascii=False, indent=2))
        if report["status"] != "ok":
            raise SystemExit(2)
        return
    prepare_base(args.base)
    prepare(args, args.base, firmware12, firmware10, packages, args.output_root)
    if args.prepare_only:
        return
    # Build from the prepared copies, never directly from the release directories.
    try:
        command = run_build(args, args.output_root)
    finally:
        release_created_mapping(args.output_root)
    summary = {"status": "built", "command": command,
               "build": json.loads((args.output_root / "build.json").read_text(encoding="utf-8")),
               "vivado": str(args.vivado.resolve()),
               "output_root": str(args.output_root),
               "short_workspace_drive": command[command.index("--work-root") + 1].split("\\")[0],
               "created_utc": datetime.now(timezone.utc).isoformat()}
    write_json(args.output_root / "rebuild_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
