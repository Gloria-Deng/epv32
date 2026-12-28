"""Relate added meeting false triggers to independently annotated words."""

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
import csv
from functools import lru_cache
import json
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np

from kws_conversation import meeting_index
from kws_data import SAMPLE_RATE, TARGET_CLASS, read_wav_pcm16
from kws_stream_eval import captured_windows


def timed_words(archive, meeting, speakers):
    if meeting.startswith("B"):
        files = [(name, Path(name).name.split(".")[1]) for name in archive.namelist()
                 if name.startswith(f"ICSI/Words/{meeting}.") and name.endswith(".words.xml")]
    else:
        files = [(f"words/{meeting}.{p.attrib['nxt_agent']}.words.xml", p.attrib["global_name"])
                 for p in speakers]
    return sorted((round(float(word.attrib["starttime"]) * 1000),
                   round(float(word.attrib["endtime"]) * 1000), word.text.casefold(), speaker)
                  for file, speaker in files for word in ElementTree.fromstring(archive.read(file)).iter("w")
                  if word.get("starttime") and word.get("endtime") and word.text and any(map(str.isalpha, word.text)))


def unmatched(capture, scores):
    windows = captured_windows(capture.read_text(encoding="utf-8-sig"))
    logits = np.asarray([[int(v) for v in row[6].split()] for row in windows], dtype=np.int16)
    matches = {row["trigger_ms"] for row in scores["words"] if row["trigger_ms"] is not None}
    times = np.asarray([int(row[1]) for row in windows])
    return {int(row[1]) for row in windows if int(row[5]) and int(row[1]) not in matches}, times, logits


def changed_false_triggers(before, after, tolerance_ms):
    remaining = set(after)
    removed = []
    for timestamp in sorted(before):
        nearest = min(remaining, key=lambda event: (abs(event - timestamp), event), default=None)
        if nearest is not None and abs(nearest - timestamp) <= tolerance_ms:
            remaining.remove(nearest)
        else:
            removed.append(timestamp)
    return sorted(remaining), removed


def write_table(out, rows):
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8-sig", newline="") as file:
        if rows:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def compare_masked_yeah(rows, audio, model):
    from train_kws import load_quant_bundle
    from train_kws_acoustic import feature_crops, integer_logits
    from train_kws_phases import current_score

    q = load_quant_bundle(model)[0]
    profile = json.loads((model / "trigger_profile.json").read_text(encoding="utf-8"))
    samples_per_ms = SAMPLE_RATE // 1000
    fade = np.hanning(20 * samples_per_ms)[:10 * samples_per_ms]

    @lru_cache(maxsize=4)
    def pcm(recording):
        return read_wav_pcm16(audio / (recording + ".wav"))

    def masked(x, start, stop):
        trial = x.copy()
        trial[start:stop] = 0
        trial[start:start+len(fade)] = x[start:start+len(fade)] * (1 - fade)
        trial[stop-len(fade):stop] = x[stop-len(fade):stop] * fade
        return trial

    def scores(x, stops):
        logits = integer_logits(feature_crops(x, stops, "original"), q)
        last = logits[-1].astype(np.int16)
        margin = last[TARGET_CLASS] - np.delete(last, TARGET_CLASS).max()
        return int(current_score(logits, profile)[-1]), int(margin)

    comparisons = []
    for row in rows:
        if (row["change"], row["room"], row["nearby_word"]) != ("added", "Idiap", "yeah"):
            continue
        fired = row["fire_ms"]
        start, stop = row["word_start_ms"], min(fired, row["word_end_ms"])
        origin = max(0, fired - 1550)
        control_stop = start - 140
        control_start = control_stop - (stop - start)
        if stop-start <= 20 or control_start < origin or fired-origin < 1500:
            continue
        x = pcm(row["recording"])[origin*samples_per_ms:fired*samples_per_ms]
        stops = (fired-origin-np.array([500, 250, 0])) * samples_per_ms
        original, margin = scores(x, stops)
        word, word_margin = scores(masked(x, (start-origin)*samples_per_ms, (stop-origin)*samples_per_ms), stops)
        control, control_margin = scores(masked(x, (control_start-origin)*samples_per_ms,
                                               (control_stop-origin)*samples_per_ms), stops)
        comparisons.append(dict(recording=row["recording"], fire_ms=fired, yeah_start_ms=start,
                                yeah_end_ms=stop, control_start_ms=control_start, control_end_ms=control_stop,
                                original_event_score=original, word_removed_event_score=word,
                                control_removed_event_score=control, original_margin=margin,
                                word_removed_margin=word_margin, control_removed_margin=control_margin))
    return comparisons


def compare(args):
    rows = []
    with ZipFile(args.ami) as ami, ZipFile(args.icsi) as icsi:
        speakers = meeting_index(ami)
        for index, stem in enumerate(args.recording, 1):
            old, new = (json.loads((args.previous / directory / (stem + ".json")).read_text(encoding="utf-8"))
                        for directory in ("reference_words", "original_fit_words"))
            old_false, _, old_logits = unmatched(args.previous / f"reference_meeting_windows_{index}.txt", old)
            new_false, ends, logits = unmatched(args.previous / f"original_fit_meeting_windows_{index}.txt", new)
            name = old["meeting"]
            words = timed_words(icsi if name.startswith("B") else ami, name, speakers.get(name, ()))
            rivals = np.delete(logits, TARGET_CLASS, axis=1).max(axis=1)
            old_rivals = np.delete(old_logits, TARGET_CLASS, axis=1).max(axis=1)
            added, removed = changed_false_triggers(old_false, new_false, args.tolerance_ms)
            for status, different, use_new in (("added", added, True), ("removed", removed, False)):
                for fire in sorted(different):
                    at = int(np.searchsorted(ends, fire))
                    margin = logits[:, TARGET_CLASS] - rivals if use_new else old_logits[:, TARGET_CLASS] - old_rivals
                    first = max(0, at - 2)
                    peak = first + int(margin[first:at+1].argmax())
                    anchor = int(ends[peak])
                    speech = [w for w in words if w[1] >= anchor - 1000 and w[0] < anchor]
                    last = min(speech, key=lambda w: (abs(w[1] - (anchor - 180)), -w[1]), default=None)
                    active = [w for w in speech if w[1] > anchor - 375 and w[0] <= anchor - 50]
                    rows.append(dict(change=status, room=old["room"], recording=stem, fire_ms=fire,
                                     acoustic_peak_ms=anchor, nearby_word=last[2] if last else "",
                                     word_start_ms=last[0] if last else "", word_end_ms=last[1] if last else "",
                                     concurrent_words=len({w[3] for w in active}),
                                     words_in_window=" ".join(w[2] for w in speech),
                                     original_yes_margin=int(old_logits[peak, TARGET_CLASS] - old_rivals[peak]),
                                     retrained_yes_margin=int(logits[peak, TARGET_CLASS] - rivals[peak])))
    write_table(args.out, rows)
    if args.mask_out:
        write_table(args.mask_out, compare_masked_yeah(rows, args.audio, args.model))
    for room in sorted({row["room"] for row in rows}):
        added = [row for row in rows if row["room"] == room and row["change"] == "added"]
        removed = sum(row["room"] == room and row["change"] == "removed" for row in rows)
        print(room, len(added), removed, Counter(row["nearby_word"] for row in added).most_common(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ami", "icsi", "previous", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("audio", "model", "mask-out"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--recording", nargs="+", required=True)
    parser.add_argument("--tolerance-ms", type=int, default=500)
    args = parser.parse_args()
    if args.mask_out and not (args.audio and args.model):
        parser.error("--mask-out needs --audio and --model")
    compare(args)


if __name__ == "__main__":
    main()
