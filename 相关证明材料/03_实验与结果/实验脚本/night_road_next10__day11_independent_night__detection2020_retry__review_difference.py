#!/usr/bin/env python3
"""Record the per-image visual review of the five Detection 2020-only candidates."""
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REVIEW = {
    "b51daa04-f4e62d2f.jpg": "distant headlights and taillights are visible on the highway; vehicles cannot be excluded",
    "b9d42546-22bbbe03.jpg": "oncoming headlights are visible near the distant intersection; vehicles cannot be excluded",
    "c3ac34e8-2701e034.jpg": "vehicle-like headlights are visible in the middle of the intersection; too ambiguous to confirm no vehicle",
    "c55fef10-97ed70d9.jpg": "bright spots beyond the retaining wall may be vehicle headlights; too ambiguous to confirm no vehicle",
    "c5b7b466-eac86195.jpg": "distant lights on the curved roadway and overpass may be vehicles; too dark to confirm no vehicle",
}


def main():
    with (HERE / "difference_images.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    output = []
    for row in rows:
        record = dict(row)
        record.update({
            "review_status": "pending",
            "review_reason": REVIEW[row["photo"]],
            "review_method": "read_image on original JPEG plus brightness 2.2 review copy",
            "review_date": "2026-12-07",
        })
        output.append(record)
    with (HERE / "difference_review.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    summary = {
        "reviewed_count": len(output),
        "confirmed_no_vehicle_count": sum(row["review_status"] == "confirmed_no_vehicle" for row in output),
        "pending_count": sum(row["review_status"] == "pending" for row in output),
        "note": "All five are valid Detection 2020 no-vehicle-label candidates, but none is visually confirmed as no-vehicle.",
    }
    (HERE / "difference_review_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
