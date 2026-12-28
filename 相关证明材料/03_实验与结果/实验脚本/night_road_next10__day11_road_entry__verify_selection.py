#!/usr/bin/env python3
"""Verify selection outputs against the corrected epoch-2 archives."""
from __future__ import annotations

import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
EPOCH2 = ROOT.parent / "03_开发复现/道路检测类别修正_20261207/epoch2"


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    out = HERE / "selection"
    targets = read_csv(out / "targets.csv")
    frames = read_csv(out / "frames.csv")
    archive_targets = read_csv(EPOCH2 / "combinations/targets.csv")
    archive_frames = {row["frame_id"]: row for row in read_csv(EPOCH2 / "evaluation/frames.csv")}
    archive_combo_frames = {(row["combo"], row["frame_id"]): row
                            for row in read_csv(EPOCH2 / "combinations/frames.csv")}
    checks = []
    fields = ("with_suitable_candidate", "selected", "selected_and_correct", "prediction")
    for classifier, combo in (("formal", "newloc_oldcls"), ("ordinary", "newloc_newcls")):
        actual = {row["target_id"]: row for row in targets
                  if row["variant"] == "formal_priority" and row["classifier"] == classifier}
        expected = {row["target_id"]: row for row in archive_targets if row["combo"] == combo}
        for target_id in sorted(expected):
            row, old = actual[target_id], expected[target_id]
            checks.append({"classifier": classifier, "target_id": target_id,
                           "metrics_match": int(all(int(row[key]) == int(old[key]) for key in fields))})
    formal_frames = {row["frame_id"]: row for row in frames
                     if row["variant"] == "formal_priority" and row["classifier"] == "formal"}
    frame_checks = [{"frame_id": frame_id,
                     "chosen_index_match": int(int(row["chosen_candidate_index"])
                                               == int(archive_frames[frame_id]["chosen_candidate_index"])),
                     "scores_match": int(all(int(row[f"score_{name}"]) == int(
                         archive_combo_frames[("newloc_oldcls", frame_id)][f"score_{name}"])
                         for name in ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")))}
                    for frame_id, row in formal_frames.items()]
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    result = {
        "target_checks": len(checks),
        "target_metrics_matches": sum(row["metrics_match"] for row in checks),
        "frame_checks": len(frame_checks),
        "chosen_index_matches": sum(row["chosen_index_match"] for row in frame_checks),
        "frame_scores_matches": sum(row["scores_match"] for row in frame_checks),
        "lost_night_targets": len(summary["lost_night_targets"]),
        "passed": (all(row["metrics_match"] for row in checks)
                   and all(row["chosen_index_match"] and row["scores_match"] for row in frame_checks)
                   and len(summary["lost_night_targets"]) == 22),
    }
    (out / "verification.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
