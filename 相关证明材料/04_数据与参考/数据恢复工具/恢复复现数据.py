"""按实验目录恢复复现所需的原图、音频、标注或模型。"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import shutil
import tarfile
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
WORKSPACE = REPO.parent
DATA = REPO / "04_数据与参考"
READY = DATA / "整理输入"
FULL = DATA / "完整数据"
CURRENT = DATA / "当前实验输入"
CRED = REPO / "05_本机凭据"
DEFAULT_CLOUD = Path("G:/我的云端硬盘/CIE高校")
ORIGINAL_LAYOUT = {"板卡与早期实测", "道路与航拍原始资料", "道路补充实验", "早期逐周期记录"}


DIR_RENAME = {
    "决赛优化实作_20261212": "决赛优化",
    "道路检测类别修正_20261207": "道路类别修正",
    "第14天航拍样本_20261208": "航拍样本",
    "道路定位与选框对照_20261210": "道路选框对照",
    "道路定位与选框补充评估_20261210": "道路选框补充评估",
    "道路单框夜间轨迹复核_20261211": "夜间轨迹复核",
    "联合训练实板复测": "联合训练复测",
    "第三方开发": "第三方代码",
    "20261211整理": "训练数据归档",
    "20261212整理": "补充资料归档",
    "02_开发补充": "开发补充",
    "bdd_road_selection_20261210": "bdd_road_selection",
    "bdd_road_selection_followup_20261210": "bdd_road_selection_followup",
    "BDD夜间道路评分_20261211": "BDD夜间道路评分",
    "epv32_cifar102_adaptation_20261205": "epv32_cifar102_adaptation",
    "epv32_vehicle_resolution_router_20261205": "epv32_vehicle_resolution_router",
    "epv32_vehicle_selection_20261205": "epv32_vehicle_selection",
    "epv32_aerial_vehicle_20261205": "epv32_aerial_vehicle",
    "epv32_domain_train_20261205": "epv32_domain_train",
    "epv32_object_background_20261205": "epv32_object_background",
    "epv32_road_views_20261205": "epv32_road_views",
    "epv32_vehicle_view_20261205": "epv32_vehicle_view",
}


def translate(rel: str) -> str:
    return "/".join(DIR_RENAME.get(part, part) for part in rel.split("/"))


def _load_map():
    index = {}
    path = REPO / "目录映射.tsv"
    if not path.exists():
        return index
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            index[row["原路径"]] = REPO / row["新路径"]
    return index


MAP = _load_map()
_NAME_INDEX = None


def _mapped(*keys):
    for key in keys:
        path = MAP.get(key)
        if path is not None and path.exists():
            return path
    return None


def _suffix_lookup(name: str):
    global _NAME_INDEX
    if _NAME_INDEX is None:
        _NAME_INDEX = {}
        for path in REPO.rglob("*"):
            if path.is_file():
                _NAME_INDEX.setdefault(path.name, []).append(path)
    hits = _NAME_INDEX.get(name, [])
    if not hits:
        hits = [p for k, vals in _NAME_INDEX.items() if k.endswith("__" + name) for p in vals]
    return hits[0] if len(hits) == 1 else None


def resolve_source_path(origin: str, cloud: Path) -> Path:
    if origin.startswith("01_复现数据/"):
        rel = translate(origin.removeprefix("01_复现数据/"))
        hit = _mapped("04_数据与参考/data/整理输入/" + rel, "04_数据与参考/data/完整数据/" + rel)
        if hit:
            return hit
        for candidate in (READY / rel, FULL / rel):
            if candidate.exists():
                return candidate
        return cloud / origin
    if origin.startswith("02_开发补充/"):
        rel = translate(origin)
        hit = _mapped("04_数据与参考/data/完整数据/" + rel, "04_数据与参考/data/整理输入/" + rel)
        if hit:
            return hit
        for candidate in (READY / rel, FULL / rel):
            if candidate.exists():
                return candidate
        return cloud / origin
    if origin.startswith("01_项目源库_整合版/"):
        rel = translate(origin.removeprefix("01_项目源库_整合版/"))
        return _mapped("03_实验与结果/" + rel, "04_数据与参考/" + rel, "02_验证与工具/" + rel) or (REPO / rel)
    if origin.startswith("03_开发复现/当前复现输入/"):
        rel = translate(origin.removeprefix("03_开发复现/当前复现输入/"))
        return _mapped("04_数据与参考/data/当前复现输入/" + rel, "04_数据与参考/当前实验输入/" + rel) or (CURRENT / rel)
    if origin.startswith("03_开发复现/"):
        rel = translate(origin.removeprefix("03_开发复现/"))
        return _mapped(
            "03_实验与结果/experiments/" + rel,
            "03_实验与结果/" + rel,
            "04_数据与参考/data/" + rel,
        ) or (REPO / "03_实验与结果" / "experiments" / rel)
    if origin.startswith("04_本机运行/本机配置/"):
        rel = origin.removeprefix("04_本机运行/本机配置/")
        return _mapped("05_本机凭据/" + rel) or (CRED / rel)
    if origin.startswith("04_本机运行/"):
        rel = translate(origin.removeprefix("04_本机运行/"))
        return _mapped("03_实验与结果/experiments/" + rel, "03_实验与结果/" + rel) or (REPO / "03_实验与结果" / "experiments" / rel)
    if origin.startswith("05_CIE高校_复现数据/"):
        rel = origin.removeprefix("05_CIE高校_复现数据/")
        hit = _mapped(
            "04_数据与参考/data/整理输入/" + translate(rel),
            "04_数据与参考/data/完整数据/" + translate(rel),
        )
        if hit:
            return hit
        for candidate in (READY / translate(rel), FULL / translate(rel)):
            if candidate.exists():
                return candidate
        return cloud / "01_复现数据" / rel
    return WORKSPACE / origin


def resolve_member(member: str) -> Path:
    rel = translate(member)
    variants = [rel]
    if rel.startswith("03_开发复现/"):
        variants.append(rel.removeprefix("03_开发复现/"))
    if rel.startswith("01_项目源库_整合版/"):
        variants.append(rel.removeprefix("01_项目源库_整合版/"))
    if rel.startswith("04_本机运行/"):
        variants.append(rel.removeprefix("04_本机运行/"))
    keys = []
    for item in variants:
        keys.extend((
            "03_实验与结果/experiments/" + item,
            "03_实验与结果/" + item,
            "04_数据与参考/data/当前复现输入/" + item,
            "04_数据与参考/data/整理输入/" + item,
            "04_数据与参考/data/完整数据/" + item,
            "04_数据与参考/" + item,
            "02_验证与工具/" + item,
            "01_设计源码/" + item,
            "05_本机凭据/" + item,
        ))
    hit = _mapped(*keys)
    if hit:
        return hit
    name = member.rsplit("/", 1)[-1]
    hit = _suffix_lookup(name)
    if hit:
        return hit
    return WORKSPACE / member


def inputs():
    groups = defaultdict(list)
    with (HERE / "复现文件位置.tsv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            groups[row["实验目录"]].append(row)
    return groups

def copy_input(stream, destination, expected_size):
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".partial")
    with partial.open("wb") as output:
        shutil.copyfileobj(stream, output, length=1024 * 1024)
    if partial.stat().st_size != expected_size:
        partial.unlink()
        raise OSError(f"恢复的文件大小不符 {destination}")
    partial.replace(destination)

def restore(group, rows, destination, cloud, *, original=False):
    base = destination if original else destination / group
    for row in rows:
        target = base / row["相对文件"]
        if target.exists():
            raise FileExistsError(f"目标已有文件，请换一个恢复目录 {target}")
    archives = defaultdict(list)
    for row in rows:
        target = base / row["相对文件"]
        expected = int(row["字节数"])
        origin = row["保存位置"]
        member = row["压缩包成员"]
        if member:
            archive_path = resolve_source_path(origin, cloud)
            if origin.startswith("02_正式提交/") and not archive_path.exists():

                source_path = resolve_member(member)
                with source_path.open("rb") as source:
                    copy_input(source, target, expected)
                continue
            archives[archive_path].append((member, target, expected))
        else:
            source_path = resolve_source_path(origin, cloud)
            with source_path.open("rb") as source:
                copy_input(source, target, expected)
    for archive, entries in archives.items():
        if archive.suffix.lower() == ".zip":
            with ZipFile(archive) as package:
                for member, target, expected in entries:
                    with package.open(member) as source:
                        copy_input(source, target, expected)
        else:
            with tarfile.open(archive, "r:*") as package:
                for member, target, expected in entries:
                    source = package.extractfile(package.getmember(member))
                    if source is None:
                        raise OSError(f"归档成员不是普通文件: {member}")
                    with source:
                        copy_input(source, target, expected)

def main():
    parser = argparse.ArgumentParser(description="按实验恢复复现所需的原图、音频、标注或模型。")
    parser.add_argument("--list", action="store_true", help="列出可恢复的实验目录")
    parser.add_argument("--group", help="实验目录名")
    parser.add_argument("--to", type=Path, help="指定恢复位置，默认放在本目录下的按需恢复文件夹")
    parser.add_argument("--original", action="store_true", help="按原目录放回指定工作区，适用于板卡与早期实测、道路与航拍原始资料、道路补充实验和早期逐周期记录")
    parser.add_argument("--cloud", type=Path, default=DEFAULT_CLOUD, help="CIE高校网盘根目录")
    args = parser.parse_args()
    groups = inputs()
    if args.list:
        for group in sorted(groups):
            print(group)
        return
    if args.group not in groups:
        parser.error("请使用 --list 查找实验目录，再用 --group 指定。")
    if args.original and args.group not in ORIGINAL_LAYOUT:
        parser.error("该组有独立的实验目录，请用 --to 指定恢复位置。")
    destination = args.to or (WORKSPACE if args.original else HERE / "按需恢复")
    output = destination if args.original else destination / args.group
    rows = groups[args.group]
    if args.original and destination.resolve() == WORKSPACE:
        rows = [r for r in rows if r["相对文件"] != r["保存位置"]]
    restore(args.group, rows, destination, args.cloud, original=args.original)
    print(f"已恢复 {len(rows)} 个文件到 {output}")

if __name__ == "__main__":
    main()
