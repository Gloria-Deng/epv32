"""Compare per-picture board results for two crops of the same subject."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

from prepare_detail_views import read, write


def summarize(rows, first, second):
    paired = defaultdict(dict)
    for row in rows:
        if row["view"] in (first, second):
            identity = row["source"], row["group"], row["photo"]
            paired[identity][row["view"]] = row
    groups = defaultdict(list)
    comparisons = []
    for (source, group, photo), versions in paired.items():
        before, after = versions[first], versions[second]
        if before["label"] != after["label"]:
            raise ValueError(f"Unexpected picture order at {photo}")
        label = int(before["label"])
        outcome = dict(source=source, group=group, photo=photo, label=label, before=first, after=second,
                       old_prediction=before["prediction"], new_prediction=after["prediction"],
                       old_cycles=before["cycles"], new_cycles=after["cycles"],
                       used_selected=int(after["used_selected"]), original_short_side=after["original_short_side"],
                       marked_in_context=after["marked_in_context"])
        comparisons.append(outcome)
        for location in (group, "all"):
            groups[source, location, str(label)].append(outcome)
            groups[source, location, "all"].append(outcome)
    report = []
    for (source, group, label), images in sorted(groups.items()):
        was = [item["old_prediction"] == item["label"] for item in images]
        now = [item["new_prediction"] == item["label"] for item in images]
        report.append(dict(source=source, group=group, label=label, before=first, after=second,
                           photos=len(images), correct_before=sum(was), correct_after=sum(now),
                           repaired=sum(not x and y for x, y in zip(was, now, strict=True)),
                           regressed=sum(x and not y for x, y in zip(was, now, strict=True)),
                           detail_applied=sum(item["used_selected"] for item in images),
                           mean_image_cycles=round(mean(item["new_cycles"] for item in images), 3)))
    return report, comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cards, captures = read(args.data / "photo_order.csv"), read(args.capture)
    results = []
    for card, answer in zip(cards, captures, strict=True):
        if card["label"] != answer["label"] or answer["inference_count"] != "1":
            raise ValueError(f"Unexpected input or inference count for {card['photo']}")
        if int(answer["conv2_cycles"]) != 29579:
            raise ValueError(f"Unexpected second-layer cycles for {card['photo']}")
        results.append(dict(**card, prediction=int(answer["final_prediction"]),
                            cycles=int(answer["image_cycles"])))
    summaries, detail = summarize(results, "context", "selected")
    marked = [row for row in results if row["view"].startswith("marked_")]
    if marked:
        both, more = summarize(marked, "marked_six_pixels", "marked_native")
        summaries.extend(both)
        detail.extend(more)
    args.out.mkdir(parents=True, exist_ok=True)
    write(args.out / "board_by_camera.csv", summaries)
    write(args.out / "board_by_photo.csv", detail)
    for row in summaries:
        if row["group"] == "all" and row["label"] == "all":
            print(row, flush=True)


if __name__ == "__main__":
    main()
