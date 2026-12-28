"""核对并安全迁移 G:\\我的云端硬盘\\CIE高校 中的复现数据到本地 data/完整数据 与 data/整理输入。"""
import argparse
from pathlib import Path
import shutil
import sys
import time
import zipfile

HERE = Path(__file__).resolve().parent
DATA = HERE.parent
FULL = DATA / "完整数据"
READY = DATA / "整理输入"
DEFAULT_CLOUD = Path("G:/我的云端硬盘/CIE高校")

sys.path.insert(0, str(HERE))
from 恢复复现数据 import MAP, translate


def map_cloud_to_local(rel: Path) -> Path:
    parts = rel.parts
    if parts and parts[0] == "01_复现数据":
        sub = translate("/".join(parts[1:]))
        for base in (FULL, READY):
            hit = MAP.get("04_数据与参考/data/" + base.name + "/" + sub)
            if hit is not None and hit.exists():
                return hit
        return FULL / sub
    sub = translate(rel.as_posix())
    hit = MAP.get("04_数据与参考/data/" + sub)
    return hit if hit is not None else HERE / sub


def verify_file(path: Path, expected_size: int | None = None) -> tuple[bool, str]:
    if not path.exists():
        return False, "missing"
    size = path.stat().st_size
    if expected_size is not None and size != expected_size:
        return False, f"size mismatch ({size} != {expected_size})"
    if path.suffix.lower() == ".zip":
        try:
            with zipfile.ZipFile(path) as zf:
                bad = zf.testzip()
                if bad is not None:
                    return False, f"zip CRC error: {bad}"
        except zipfile.BadZipFile as exc:
            return False, f"bad zip: {exc}"
    return True, "ok"


def scan(cloud: Path, category: str | None = None):
    cloud_files = []
    if cloud.exists():
        for p in sorted(cloud.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(cloud)
            if category and category not in rel.as_posix():
                continue
            dst = map_cloud_to_local(rel)
            cloud_files.append((rel, p, dst, p.stat().st_size))

    local_files = []
    for p in sorted(DATA.rglob("*")):
        if not p.is_file() or p.name in {"README.md", Path(__file__).name} or p.suffix == ".partial":
            continue
        rel = p.relative_to(DATA)
        if category and category not in rel.as_posix():
            continue
        local_files.append((rel, p, p.stat().st_size))
    return local_files, cloud_files


def cmd_status(cloud: Path, category: str | None):
    local_files, cloud_files = scan(cloud, category)
    local_bytes = sum(s for _, _, s in local_files)
    cloud_bytes = sum(s for _, _, _, s in cloud_files)
    print(f"本地已就绪 ({DATA}): {len(local_files)} 个文件, {local_bytes / (1024**3):.2f} GiB")
    for rel, _, size in local_files:
        print(f"  [LOCAL] {rel.as_posix()} ({size:,} B)")
    print(f"\n网盘待迁移 ({cloud}): {len(cloud_files)} 个文件, {cloud_bytes / (1024**3):.2f} GiB")
    for rel, _, _, size in cloud_files:
        print(f"  [CLOUD] {rel.as_posix()} ({size:,} B)")


def cmd_verify(category: str | None):
    local_files, _ = scan(DEFAULT_CLOUD, category)
    errors = 0
    for rel, p, size in local_files:
        ok, msg = verify_file(p)
        tag = "OK" if ok else "FAIL"
        print(f"  [{tag}] {rel.as_posix()} ({size:,} B) - {msg}")
        if not ok:
            errors += 1
    if errors:
        raise SystemExit(f"发现 {errors} 个异常文件")
    print(f"全部 {len(local_files)} 个本地文件校验通过。")


def copy_with_retry(src: Path, dst: Path, retries: int = 3):
    for attempt in range(1, retries + 1):
        try:
            with src.open("rb") as fsrc, dst.open("wb") as fdst:
                shutil.copyfileobj(fsrc, fdst, length=1024 * 1024)
            shutil.copystat(src, dst)
            return
        except OSError as exc:
            dst.unlink(missing_ok=True)
            if attempt == retries:
                raise
            print(f"  [RETRY {attempt}/{retries}] {src.name}: {exc}", flush=True)
            time.sleep(2 * attempt)


def cmd_move(cloud: Path, category: str | None, keep_source: bool):
    if not cloud.exists():
        raise SystemExit(f"未找到源目录: {cloud}")
    _, cloud_files = scan(cloud, category)
    if not cloud_files:
        print("没有需要迁移的文件。")
        return
    for rel, src, dst, expected_size in cloud_files:
        if dst.exists():
            ok, msg = verify_file(dst, expected_size)
            if ok:
                print(f"[EXISTS-OK] {rel.as_posix()} -> 跳过复制" + ("" if keep_source else "，删除网盘副本"))
                if not keep_source:
                    src.unlink()
                continue
            raise SystemExit(f"目标文件已存在但校验失败 {dst}: {msg}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        part = dst.with_name(dst.name + ".partial")
        t0 = time.time()
        print(f"[COPYING] {rel.as_posix()} ({expected_size:,} B) ...", flush=True)
        copy_with_retry(src, part)
        ok, msg = verify_file(part, expected_size)
        if not ok:
            part.unlink(missing_ok=True)
            raise SystemExit(f"校验失败 {rel.as_posix()}: {msg}")
        part.replace(dst)
        if not keep_source:
            src.unlink()
        dt = time.time() - t0
        speed = (expected_size / (1024 * 1024)) / max(dt, 0.001)
        print(f"[DONE] {rel.as_posix()} in {dt:.1f}s ({speed:.2f} MiB/s)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cloud", type=Path, default=DEFAULT_CLOUD, help="网盘源目录（默认 G:/我的云端硬盘/CIE高校）")
    parser.add_argument("--category", help="仅处理路径中包含该子串的文件，例如 20261212整理 或 CIFAR-10")
    parser.add_argument("--status", action="store_true", help="列出本地与网盘文件状态")
    parser.add_argument("--verify", action="store_true", help="校验本地压缩包完整性")
    parser.add_argument("--move", action="store_true", help="从网盘安全迁移（复制+校验+删除源文件）到当前目录")
    parser.add_argument("--copy-only", action="store_true", help="配合 --move 使用时仅复制校验，不删除网盘源文件")
    args = parser.parse_args()

    if args.verify:
        cmd_verify(args.category)
    elif args.move:
        cmd_move(args.cloud, args.category, keep_source=args.copy_only)
    else:
        cmd_status(args.cloud, args.category)


if __name__ == "__main__":
    main()
