"""按实际访问顺序计算第二层卷积读取的可复用次数。"""

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
import csv
from collections import OrderedDict
from pathlib import Path


DEFAULT_PROFILE = (
    Path(__file__).resolve().parents[2]
    / "03_实验与结果/results/bench/night_road_next10"
    / "day8_conv2_input_reuse/profile_baseline"
)


def read_events(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return [(int(row["address"], 16), int(row["stall_cycles"]))
                for row in csv.DictReader(stream)]


def replay(events, capacity):
    recent = OrderedDict()
    hits = 0
    original_wait = 0
    for address, wait in events:
        if address in recent:
            hits += 1
            original_wait += wait
            recent.move_to_end(address)
        else:
            recent[address] = None
            if len(recent) > capacity:
                recent.popitem(last=False)
    return hits, original_wait


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, default=DEFAULT_PROFILE)
    args = parser.parse_args()
    for name, filename, entry_bytes in (
        ("输入", "input_l1a_read_events.csv", 4),
        ("权重", "weight_lvb_events.csv", 16),
    ):
        events = read_events(args.profile / filename)
        unique = len({address for address, _ in events})
        print(f"{name}共读取 {len(events)} 次，涉及 {unique} 个起始地址")
        print("条目数,数据字节,可复用次数,这些访问原有的等待周期")
        for capacity in (8, 16, 32, 36, 64, 96, 128):
            hits, wait = replay(events, capacity)
            print(f"{capacity},{capacity * entry_bytes},{hits},{wait}")


if __name__ == "__main__":
    main()
