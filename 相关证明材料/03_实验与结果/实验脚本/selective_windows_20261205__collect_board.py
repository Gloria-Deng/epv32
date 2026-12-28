"""Summarize the verified replays and identify newly added false events."""

from collections import Counter
import csv
import json
from pathlib import Path
import sys
from zipfile import ZIP_DEFLATED, ZipFile

REPORT = Path(__file__).resolve().parent
ROOT = REPORT.parents[2]
sys.path[:0]=[str(ROOT/"tools"),str(ROOT/"02_验证与工具/flow/pynq_z2")]

from kws_conversation import meeting_index
from kws_idiap_diagnosis import changed_false_triggers, timed_words

def apply(work, annotations, mixed):
    coarse=json.loads((work/"unified_evaluation/coarse.json").read_text(encoding="utf-8"))
    sparse=json.loads((work/"sparse_hardware/board_selective.json").read_text(encoding="utf-8"))
    expected=json.loads((work/"unified_evaluation/selective.json").read_text(encoding="utf-8"))
    if sparse != expected:
        raise ValueError("Board and compute outputs differ")
    totals=json.loads((work/"sparse_hardware/board_work.json").read_text(encoding="utf-8"))
    prior={row["meeting"]:row for row in coarse["meeting"]}
    changes, added_words, by_room = [], [], {}
    with ZipFile(annotations) as arc:
        people=meeting_index(arc)
        for row in sparse["meeting"]:
            name,room=row["meeting"],row["room"]
            old=prior[name]
            tally=by_room.setdefault(room,Counter())
            tally.update(dict(targets=row["targets"],short_targets=row["short_targets"],before_hits=old["hits"],
                              before_short=old["short_hits"],before_false=old["false_triggers"],
                              after_hits=row["hits"],after_short=row["short_hits"],after_false=row["false_triggers"],
                              negative_seconds=row["negative_seconds"]))
            for a,b in zip(old["words"],row["words"],strict=True):
                if a["trigger_ms"] is None and b["trigger_ms"] is not None:
                    added_words.append(dict(meeting=name,room=room,**b))
            old_fires = set(old["trigger_times"])-{q["trigger_ms"] for q in old["words"]}
            new_fires = set(row["trigger_times"])-{q["trigger_ms"] for q in row["words"]}
            added,removed = changed_false_triggers(old_fires,new_fires,500)
            labels=timed_words(arc,name,people[name])
            for change, times in (("added",added),("removed",removed)):
                for when in times:
                    same_window=[w for w in labels if w[1]>=when-1000 and w[0]<when]
                    near=min(same_window,key=lambda token:abs(token[1]-(when-180)),default=None)
                    changes.append(dict(recording=name,room=room,change=change,time_ms=when,
                                        nearby=near[2] if near else "",start_ms=near[0] if near else "",
                                        end_ms=near[1] if near else ""))
    manifest=json.loads(mixed.read_text(encoding="utf-8"))
    start,stop=manifest.get("negative_start_ms",0),manifest["negative_ms"]
    added,removed=changed_false_triggers({t for t in coarse["command"][0]["trigger_times"] if start<=t<=stop},
                                         {t for t in sparse["command"][0]["trigger_times"] if start<=t<=stop},500)
    for change,times in (("added",added),("removed",removed)):
        for when in times:
            part="mixed" if when>manifest["negative_background_start_ms"] else "clean"
            changes.append(dict(recording="continuous",room=part,change=change,time_ms=when,nearby="",start_ms="",end_ms=""))
    def table(name, records):
        if records:
            with (REPORT/name).open("w",encoding="utf-8-sig",newline="") as file:
                w=csv.DictWriter(file,fieldnames=list(records[0]))
                w.writeheader()
                w.writerows(records)
    table("board_by_room.csv",[dict(room=name,**metrics) for name,metrics in by_room.items()])
    table("changed_false_triggers.csv",changes)
    table("newly_recognized.csv",added_words)
    table("board_cost.csv",[{k:v for k,v in row.items() if k!="trigger_times"} for row in totals])
    with ZipFile(REPORT/"board_records.zip","w",compression=ZIP_DEFLATED,compresslevel=7) as raw:
        captures=[work/"coarse_board.txt",work/"sparse_board.txt",*sorted(work.glob("coarse_windows_*.txt")),
                  *sorted((work/"sparse_hardware").glob("*_extra.csv"))]
        for name in captures:
            raw.write(name,name.name)
    print("room",by_room)
    print("matched new",added_words)
    print("false changes",changes)
    totals={key:sum(r[key] for r in totals) for key in
            ("coarse_windows","coarse_cycles","extra_windows","extra_cycles","selected_intervals")}
    print("board work",totals)


if __name__ == "__main__":
    apply(*map(Path,sys.argv[1:]))

