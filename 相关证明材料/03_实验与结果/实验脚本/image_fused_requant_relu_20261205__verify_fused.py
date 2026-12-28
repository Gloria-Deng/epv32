"""Check classification equivalence and measure cycles for paired FPGA runs."""

from argparse import ArgumentParser
from csv import DictReader, DictWriter
from pathlib import Path
from statistics import mean
from zipfile import ZIP_DEFLATED, ZipFile


CLASSES = ("airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck")
COMPARABLE = ("index", "image_id", "label", "margin", "flipped",
              "inference_count", "original_prediction", "final_prediction")
SCORES = tuple(f"{kind}_{name}" for kind in ("original", "final", "flip") for name in CLASSES)


def read(path):
    with path.open(newline="", encoding="utf-8-sig") as source:
        return list(DictReader(source))


def summarize(dataset, reference, fused):
    original, updated = read(reference), read(fused)
    for first, second in zip(original, updated, strict=True):
        changed = [name for name in (*COMPARABLE, *SCORES) if first[name] != second[name]]
        if changed:
            raise ValueError(f"{dataset} image {first['index']} changed: {', '.join(changed)}")
    pre = [int(row["image_cycles"]) for row in original]
    post = [int(row["image_cycles"]) for row in updated]
    exact_cycles = {int(older["conv2_cycles"]) - int(newer["conv2_cycles"])
                    for older, newer in zip(original, updated, strict=True)}
    return dict(dataset=dataset, images=len(updated),
                correct=sum(row["label"] == row["final_prediction"] for row in updated),
                mirror=sum(int(row["flipped"]) for row in updated),
                mean_previous=round(mean(pre), 6), mean_fused=round(mean(post), 6),
                mean_saved=round(mean(pre) - mean(post), 6),
                minimum_saved=min(a - b for a, b in zip(pre, post, strict=True)),
                maximum_saved=max(a - b for a, b in zip(pre, post, strict=True)),
                previous_conv2=original[0]["conv2_cycles"], fused_conv2=updated[0]["conv2_cycles"],
                minimum_conv2_saved=min(exact_cycles), maximum_conv2_saved=max(exact_cycles))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dataset", action="append", required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    summary = []
    with ZipFile(args.out / "board_pairs.zip", "w", ZIP_DEFLATED, compresslevel=7) as bundle:
        for name in args.dataset:
            paths = [args.work / f"{name}_{kind}.csv" for kind in ("current", "fused")]
            entry = summarize(name, *paths)
            summary.append(entry)
            print(entry)
            for path in paths:
                bundle.write(path, path.name)
    with (args.out / "cycles.csv").open("w", newline="", encoding="utf-8") as destination:
        writer = DictWriter(destination, list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)


if __name__ == "__main__":
    main()
