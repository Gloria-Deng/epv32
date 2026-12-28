#!/usr/bin/env python3
"""Verify the fine-tuned road evaluation and paired baseline comparison."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVAL = HERE / "evaluation"


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    frames = read_csv(EVAL / "frames.csv")
    targets = read_csv(EVAL / "targets.csv")
    paired = read_csv(EVAL / "paired_changes.csv")
    summary = json.loads((EVAL / "summary.json").read_text(encoding="utf-8"))
    export = json.loads((HERE / "export_verification.json").read_text(encoding="utf-8"))
    dataset = json.loads((HERE / "dataset_verification.json").read_text(encoding="utf-8"))
    checks = {
        "export_pass": export["status"] == "pass",
        "dataset_pass": dataset["status"] == "pass",
        "frame_count": len(frames) == 152,
        "target_count": len(targets) == 182,
        "paired_count": len(paired) == 182,
        "model_hash_matches": summary["model_sha256"] == hashlib.sha256(Path(summary["model"]).read_bytes()).hexdigest(),
        "overall_counts": (
            sum(int(row["with_suitable_candidate"]) for row in targets) == summary["overall"]["with_suitable_candidate"]
            and sum(int(row["selected"]) for row in targets) == summary["overall"]["selected"]
            and sum(int(row["selected_and_correct"]) for row in targets) == summary["overall"]["selected_and_correct"]),
        "selected_owner_valid": all(
            row["selected_owner"] == row["expected_owner"] and float(row["chosen_iou"]) >= 0.5
            for row in targets if int(row["selected"])),
        "night_count": sum(row["source"] == "traffic" for row in targets) == 74,
        "mio_count": sum(row["source"] == "mio" for row in targets) == 108,
        "false_trigger_rate_unavailable": summary["frame_errors"]["false_trigger_rate"] is None,
    }
    for source in ("mio", "traffic"):
        rows = [row for row in paired if row["source"] == source]
        for key in ("newly_suitable", "lost_suitable", "newly_selected", "lost_selected", "newly_correct", "lost_correct"):
            checks[f"{source}_{key}"] = sum(int(row[key]) for row in rows) == summary["paired"][source][key]
    result = dict(status="pass" if all(checks.values()) else "fail", checks=checks,
                  failed_checks=[name for name, passed in checks.items() if not passed],
                  recomputed=dict(overall=summary["overall"], by_source=summary["by_source"], paired=summary["paired"]))
    (EVAL / "verification.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not all(checks.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
