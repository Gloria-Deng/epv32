"""Count official phoneme timings that agree with human word labels."""

import argparse
from bisect import bisect_left
from collections import Counter
import csv
import json
from pathlib import Path
import sys
from xml.etree import ElementTree
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))
from kws_conversation import meeting_index

NITE = "{http://nite.sourceforge.net/}id"
ASR_RELEASE = "ASR_AS_CTM_v1.0_feb07"
WORDS = {"yes", "yeah", "yeh", "yep", "yup", "guess", "less", "test"}
SHORT_MAX_MS = 275


def timed(element):
    return tuple(round(float(element.attrib[name]) * 1000) for name in ("starttime", "endtime"))


def labeled_words(manual, automatic, meeting, speaker, *, include_spans=False):
    stem = f"{meeting}.{speaker.attrib['nxt_agent']}"
    reference = ElementTree.fromstring(manual.read(f"words/{stem}.words.xml"))
    recognized_path = f"ASR/{ASR_RELEASE}/{stem}.words.xml"
    phones_path = f"phonemes/{stem}.asrphon.xml"
    alignment_path = f"wordAlignment/{ASR_RELEASE}/{stem}.wordalign.xml"
    available = (recognized_path in automatic.namelist() and phones_path in automatic.namelist()
                 and alignment_path in automatic.namelist())
    recognized = {}
    alignment = {}
    phones = []
    if available:
        recognized = {node.attrib[NITE]: node for node in ElementTree.fromstring(
            automatic.read(recognized_path)).iter("w")}
        links = ElementTree.fromstring(automatic.read(alignment_path))
        for row in links.iter("wordalign"):
            if row.get("type") != "C":
                continue
            roles = {child.attrib["role"]: child.attrib["href"].split("#id(", 1)[-1].rstrip(")") for child in row}
            alignment[roles["reference"]] = roles["asr"]
        phones = [((start + stop)/2, phone.text.casefold(), start, stop)
                  for phone in ElementTree.fromstring(automatic.read(phones_path)).iter("asrphon")
                  if phone.text and phone.text.casefold() not in ("sil", "sp")
                  for start, stop in (timed(phone),)]
        phones.sort()
    centres = [phone[0] for phone in phones]
    for token in reference.iter("w"):
        text = (token.text or "").strip().casefold()
        if text not in WORDS or "starttime" not in token.attrib or "endtime" not in token.attrib:
            continue
        start, stop = timed(token)
        matched = recognized.get(alignment.get(token.attrib[NITE], ""))
        actual = []
        if matched is not None and (matched.text or "").strip().casefold() == text:
            first, last = timed(matched)
            if min(stop, last) > max(start, first):
                actual = phones[bisect_left(centres, first):bisect_left(centres, last)]
        result = {
            "meeting": meeting, "speaker": speaker.attrib["global_name"], "word": text,
            "start_ms": start, "end_ms": stop, "short": int(stop-start <= SHORT_MAX_MS),
            "matched_phones": " ".join(phone[1] for phone in actual),
            "last_phone_start_ms": actual[-1][2] if actual else "",
            "last_phone_end_ms": actual[-1][3] if actual else "",
        }
        if include_spans:
            result["phone_spans"] = [(name, first, last) for _, name, first, last in actual]
        yield result


def run(args):
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    records = []
    with ZipFile(args.manual) as manual, ZipFile(args.automatic) as automatic:
        entries = meeting_index(manual)
        for split in ("train", "development"):
            for meeting in plan["ami"][split]:
                records += [{"split": split, **row} for speaker in entries[meeting]
                            for row in labeled_words(manual, automatic, meeting, speaker)]
    with args.out.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    for split in ("train", "development"):
        for word in sorted(WORDS):
            for short in (0, 1):
                these = [r for r in records if (r["split"], r["word"], r["short"]) == (split, word, short)]
                phones = Counter(r["matched_phones"] for r in these if r["matched_phones"])
                tail = sum(count for sequence, count in phones.items() if sequence.split()[-1] == "s")
                print(split, word, short, len(these), sum(phones.values()), tail, phones.most_common(3))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for argument in ("manual", "automatic", "plan", "out"):
        cli.add_argument("--" + argument, type=Path, required=True)
    run(cli.parse_args())

