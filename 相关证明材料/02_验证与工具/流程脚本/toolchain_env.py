#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Portable toolchain, bash, Verilator, and temp/work directory discovery."""
from __future__ import annotations

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import os
from pathlib import Path
import shutil
import tempfile


def _common_toolchain_dirs() -> list[Path]:
    dirs: list[Path] = []
    msys_root = os.environ.get("MSYS2_ROOT")
    if msys_root:
        for sub in ("ucrt64/bin", "mingw64/bin", "usr/bin"):
            dirs.append(Path(msys_root) / sub)
    if os.name == "nt":
        for drive in ("E:", "C:", "D:", "F:"):
            for base in (f"{drive}/msys64", f"{drive}/tools/msys64"):
                dirs.append(Path(base) / "ucrt64/bin")
                dirs.append(Path(base) / "mingw64/bin")
    else:
        dirs.extend([Path("/usr/local/bin"), Path("/usr/bin")])
    return dirs


def find_toolchain_dir() -> Path | None:
    env_dir = os.environ.get("EPV32_TOOLCHAIN_DIR")
    if env_dir:
        candidate = Path(env_dir)
        if candidate.is_dir():
            return candidate
    for exe in ("riscv64-unknown-elf-gcc", "verilator_bin", "g++"):
        found = shutil.which(exe)
        if found:
            return Path(found).resolve().parent
    for candidate in _common_toolchain_dirs():
        if candidate.is_dir() and (
            (candidate / ("riscv64-unknown-elf-gcc.exe" if os.name == "nt" else "riscv64-unknown-elf-gcc")).is_file()
            or (candidate / ("verilator_bin.exe" if os.name == "nt" else "verilator_bin")).is_file()
        ):
            return candidate
    return None


def find_tool(name: str, env_var: str | None = None) -> Path | None:
    if env_var:
        explicit = os.environ.get(env_var)
        if explicit:
            p = Path(explicit)
            if p.is_file():
                return p
            found = shutil.which(explicit)
            if found:
                return Path(found)
    found = shutil.which(name)
    if found:
        return Path(found)
    tc = find_toolchain_dir()
    if tc is not None:
        exe = name if (os.name != "nt" or name.endswith(".exe")) else name + ".exe"
        candidate = tc / exe
        if candidate.is_file():
            return candidate
    for candidate_dir in _common_toolchain_dirs():
        exe = name if (os.name != "nt" or name.endswith(".exe")) else name + ".exe"
        candidate = candidate_dir / exe
        if candidate.is_file():
            return candidate
    return None


def find_verilator_bin() -> Path:
    found = find_tool("verilator_bin", "VERILATOR_BIN") or find_tool("verilator", "VERILATOR_BIN")
    if found is not None:
        return found
    raise FileNotFoundError(
        "Unable to locate verilator_bin. Set VERILATOR_BIN or EPV32_TOOLCHAIN_DIR, or add Verilator to PATH."
    )


def find_verilator_root(verilator_bin: Path | None = None) -> str | None:
    env_root = os.environ.get("VERILATOR_ROOT")
    if env_root and Path(env_root).is_dir():
        return env_root
    candidates: list[Path] = []
    if verilator_bin is not None:
        candidates.append(verilator_bin.resolve().parent.parent / "share/verilator")
    tc = find_toolchain_dir()
    if tc is not None:
        candidates.append(tc.parent / "share/verilator")
    candidates.extend([Path("/usr/share/verilator"), Path("/usr/local/share/verilator")])
    for c in candidates:
        if c.is_dir():
            return c.as_posix()
    return None


def find_bash() -> Path:
    explicit = os.environ.get("EPV32_BASH")
    if explicit:
        p = Path(explicit)
        if p.is_file():
            return p
    if os.name == "nt":
        candidates: list[Path] = []
        tc = find_toolchain_dir()
        if tc is not None:
            candidates.append(tc.parent.parent / "usr/bin/bash.exe")
        msys_root = os.environ.get("MSYS2_ROOT")
        if msys_root:
            candidates.append(Path(msys_root) / "usr/bin/bash.exe")
        for drive in ("E:", "C:", "D:", "F:"):
            candidates.append(Path(f"{drive}/msys64/usr/bin/bash.exe"))
            candidates.append(Path(f"{drive}/tools/msys64/usr/bin/bash.exe"))
        candidates.append(Path("C:/Program Files/Git/bin/bash.exe"))
        for c in candidates:
            if c.is_file():
                return c
    found = shutil.which("bash")
    if found and "WindowsApps" not in found:
        return Path(found)
    if found:
        return Path(found)
    raise FileNotFoundError("Unable to locate bash. Set EPV32_BASH or MSYS2_ROOT, or add bash to PATH.")


def find_make_dir(bash_path: Path | None = None) -> Path | None:
    found = shutil.which("make")
    if found:
        return Path(found).resolve().parent
    if bash_path is not None and bash_path.parent.is_dir():
        if (bash_path.parent / ("make.exe" if os.name == "nt" else "make")).is_file():
            return bash_path.parent
    tc = find_toolchain_dir()
    if tc is not None:
        usr_bin = tc.parent.parent / "usr/bin"
        if (usr_bin / "make.exe").is_file():
            return usr_bin
    return None


def default_work_dir(subdir: str) -> Path:
    env_work = os.environ.get("EPV32_WORK_DIR")
    if env_work:
        return Path(env_work) / subdir
    legacy = Path("E:/codexproject")
    if legacy.is_dir():
        return legacy / subdir
    return Path(tempfile.gettempdir()) / subdir


def temp_dir() -> str:
    return tempfile.gettempdir()


def build_subprocess_env(extra: dict[str, str] | None = None, *, include_verilator: bool = False) -> dict[str, str]:
    env = dict(os.environ)
    if extra:
        extra_path = extra.get("PATH")
        for k, v in extra.items():
            if k != "PATH":
                env[k] = v
        if extra_path:
            env["PATH"] = extra_path
    prepend: list[str] = []
    tc = find_toolchain_dir()
    if tc is not None:
        prepend.append(str(tc))
    try:
        bash_p = find_bash()
        if bash_p.parent.is_dir():
            prepend.append(str(bash_p.parent))
        make_dir = find_make_dir(bash_p)
        if make_dir is not None:
            prepend.append(str(make_dir))
    except FileNotFoundError:
        pass
    if prepend:
        seen = []
        for item in prepend:
            if item not in seen:
                seen.append(item)
        env["PATH"] = os.pathsep.join(seen + ([env["PATH"]] if env.get("PATH") else []))
    if include_verilator and not env.get("VERILATOR_ROOT"):
        try:
            vbin = find_verilator_bin()
            vroot = find_verilator_root(vbin)
            if vroot:
                env["VERILATOR_ROOT"] = vroot
        except FileNotFoundError:
            pass
    env.setdefault("TMP", temp_dir())
    env.setdefault("TEMP", env["TMP"])
    return env
