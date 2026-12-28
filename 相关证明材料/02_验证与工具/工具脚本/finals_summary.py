"""Compare the original, 4x4 and final firmware on the same 10,000 images."""
# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parents[2]/"03_实验与结果/results/finals"


def compare(balanced=False, dest=None):
    suffix = "_balanced" if balanced else ""
    rows = []
    for name in ("row", "fixed", "final"):
        folder = OUT/"conv1" if name == "final" else OUT
        table = pd.read_csv(folder/f"board8_{name}{suffix}.csv", nrows=10000)
        if len(table) != 10000 or not table["index"].equals(pd.Series(range(10000))):
            raise ValueError(f"Expected the 10,000 test images in order for {name}")
        for prefix in ("s", "f"):
            scores = table[[prefix+str(i) for i in range(10)]].to_numpy()
            if prefix == "s":
                ordered = scores.copy()
                ordered.sort(axis=1)
                passes = 1 + ((ordered[:, -1] - ordered[:, -2]) <= (8 if balanced else 2))
                if not (passes == table.passes).all():
                    raise ValueError(f"Pass choice differs for {name}")
            elif not (scores.argmax(axis=1) == table.prediction).all():
                raise ValueError(f"Score order differs for {name}")
        values = table.drop(columns=["cycles", "first", "mirror"])
        if name == "row":
            original = table
            reference = values
        else:
            mismatch = values.ne(reference)
            if mismatch.any().any():
                row = mismatch.any(axis=1).idxmax()
                raise ValueError(f"Image {row}, {name}: {list(values.columns[mismatch.loc[row]])}")
        if name == "fixed":
            fixed = table
        metrics = dict(policy="balanced" if balanced else "quick", program=name, images=len(table),
                       correct=(table.prediction == table.label).sum(), twice=(table.passes == 2).sum(),
                       mean=table.cycles.mean(), p50=table.cycles.median(), p95=table.cycles.quantile(.95),
                       maximum=table.cycles.max(), max_id=table.cycles.idxmax(),
                       saved_vs_row_pct=100*(1-table.cycles.sum()/original.cycles.sum()),
                       slower_vs_row=(table.cycles > original.cycles).sum())
        if name == "final":
            metrics.update(saved_vs_fixed_pct=100*(1-table.cycles.sum()/fixed.cycles.sum()),
                           slower_vs_fixed=(table.cycles > fixed.cycles).sum())
        rows.append(metrics)
    result = pd.DataFrame(rows)
    print(result.round(5).fillna("").to_string(index=False))
    print("20 scores per image and program, labels, passes and predictions all match")
    if dest:
        dest.mkdir(parents=True, exist_ok=True)
        result.to_csv(dest/f"comparison{suffix}.csv", index=False, float_format="%.6f")
    return result


def history():
    base = OUT.parent/"bench/night_road_next10/day15_release"
    files = pd.read_csv(base/"ordinary_file_timing_20261210/覆盖来源逐请求.csv")
    print("PNG", files[files["取景与编码"].str.contains("PNG")].elapsed_ms.quantile([.5,.95]).tolist())
    for kind, g in list(files.groupby("取景与编码"))+[("all",files)]:
        print(kind, len(g), g.elapsed_ms.quantile([.5, .95]).tolist())
    data = pd.read_csv(base/"joint_measurement/results/per_request.csv")
    print(data.groupby("config")[["whole_request_ms","board_compute_ms","prepare_ms","prepare_locate_ms"]].median().to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--balanced", action="store_true")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--history", action="store_true", help="also read legacy request timing tables")
    args = parser.parse_args()
    compare(args.balanced, args.out)
    if args.history:
        history()
