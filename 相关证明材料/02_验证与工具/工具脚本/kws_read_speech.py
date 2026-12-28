"""Prepare and score independent LibriSpeech keyword playback."""

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
import csv
from io import BytesIO
from itertools import islice
from pathlib import Path
import re
import sys
from tempfile import TemporaryFile
import wave


RATE = 16000
SECONDS_PER_READER = 180
YES = re.compile(r"\bYES\b", re.IGNORECASE)
WINDOW = re.compile(r"KWS_WINDOW step=(\d+) end_ms=(\d+).*?\btrigger=([01])\b")
TAKES = {"negative": "read_speech_negative.wav", "yes": "read_speech_yes.wav"}
CLIP_COLUMNS = (
    "take", "speaker", "chapter", "clip", "start_sample", "end_sample",
    "splice_before", "yes_count", "score_until_sample", "transcript",
)
WORD_COLUMNS = ("clip", "word_index", "clip_start_sample", "clip_end_sample",
                "wav_start_sample", "wav_end_sample")


def write_rows(path, columns, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, columns)
        writer.writeheader()
        writer.writerows(rows)


def clip_order(row):
    return tuple(map(int, row["id"].split("-")))


def prepare(args):
    import pyarrow.parquet as parquet
    import soundfile

    args.out.mkdir(parents=True, exist_ok=True)
    args.manifest.mkdir(parents=True, exist_ok=True)
    source = parquet.ParquetFile(args.parquet)
    metadata = sorted(source.read(columns=["id", "text"]).to_pylist(), key=clip_order)
    positions = {row["id"]: position for position, row in enumerate(metadata)}
    if len(positions) != len(metadata):
        raise ValueError("Duplicate LibriSpeech recording IDs")


    stored = {}
    with TemporaryFile(dir=args.out) as pcm:
        for batch in source.iter_batches(batch_size=16, columns=["id", "audio"]):
            for row in batch.to_pylist():
                with soundfile.SoundFile(BytesIO(row["audio"]["bytes"])) as clip:
                    if (clip.samplerate, clip.channels, clip.subtype) != (RATE, 1, "PCM_16"):
                        raise ValueError(f"Unexpected audio format for {row['id']}")
                    stored[row["id"]] = pcm.tell(), len(clip)
                    pcm.write(clip.read(dtype="int16").astype("<i2", copy=False).tobytes())

        clips = []
        for take, wav_name in TAKES.items():
            totals = Counter()
            previous = None
            sample = 0
            with wave.open(str(args.out / wav_name), "wb") as audio:
                audio.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
                for row in metadata:
                    ident = row["id"]
                    speaker, chapter, _ = clip_order(row)
                    count = len(YES.findall(row["text"]))
                    if take == "negative" and (count or totals[speaker] >= SECONDS_PER_READER * RATE):
                        continue
                    if take == "yes" and not count:
                        continue
                    offset, length = stored[ident]
                    current = speaker, chapter, positions[ident]
                    if previous is None:
                        splice = "start"
                    elif current[0] != previous[0]:
                        splice = "reader_change"
                    elif current[1] != previous[1]:
                        splice = "chapter_change"
                    elif current[2] != previous[2] + 1:
                        splice = "skipped_recording"
                    else:
                        splice = "adjacent_source_segments"
                    pcm.seek(offset)
                    audio.writeframesraw(pcm.read(length * 2))
                    gap = RATE if take == "yes" else 0
                    if gap:
                        audio.writeframesraw(bytes(2 * gap))
                    clips.append(dict(zip(CLIP_COLUMNS, (
                        take, speaker, chapter, ident, sample, sample + length,
                        splice, count, sample + length + gap, row["text"],
                    ), strict=True)))
                    sample += length + gap
                    totals[speaker] += length
                    previous = current
            print(f"{wav_name}: {sum(totals.values()) / RATE:.3f} s source audio, "
                  f"{sample / RATE:.3f} s WAV, {len(totals)} readers", flush=True)
    write_rows(args.manifest / "recordings.csv", CLIP_COLUMNS, clips)

    readers = defaultdict(list)
    for clip in clips:
        readers[clip["take"], clip["speaker"]].append(clip)
    summary = []
    for (take, speaker), group in readers.items():
        summary.append({
            "take": take, "speaker": speaker, "recordings": len(group),
            "chapters": len({clip["chapter"] for clip in group}),
            "source_seconds": f"{sum(clip['end_sample'] - clip['start_sample'] for clip in group) / RATE:.6f}",
            "yes_count": sum(clip["yes_count"] for clip in group),
        })
    write_rows(args.manifest / "readers.csv",
               ("take", "speaker", "recordings", "chapters", "source_seconds", "yes_count"), summary)


def recordings(manifest, take):
    with manifest.open(encoding="utf-8", newline="") as stream:
        return [row for row in csv.DictReader(stream) if row["take"] == take]


def align_words(args):
    import pyarrow.parquet as parquet
    import soundfile

    clips = recordings(args.manifest, "yes")
    source = parquet.ParquetFile(args.alignment)
    selected = {clip["clip"] for clip in clips}
    rows = {}
    for batch in source.iter_batches(batch_size=16, columns=["id", "audio", "transcript", "words"]):
        rows.update((row["id"], row) for row in batch.to_pylist() if row["id"] in selected)

    words = []
    matched_clips = 0
    with wave.open(str(args.wav), "rb") as playback:
        for clip in clips:
            ident = clip["clip"]
            if ident not in rows:
                print(f"{ident}: missing alignment")
                continue
            row = rows[ident]
            aligned = [word["word"].upper() for word in row["words"]]
            if aligned != clip["transcript"].split() or row["transcript"].upper().split() != aligned:
                print(f"{ident}: word sequence differs from transcript")
                continue
            offset = int(clip["start_sample"])
            span = int(clip["end_sample"]) - offset
            with soundfile.SoundFile(BytesIO(row["audio"]["bytes"])) as audio:
                if (audio.samplerate, audio.channels, len(audio)) != (RATE, 1, span):
                    print(f"{ident}: audio format or length differs from playback")
                    continue
                playback.setpos(offset)
                if audio.read(dtype="int16").astype("<i2", copy=False).tobytes() != playback.readframes(span):
                    print(f"{ident}: audio samples differ from playback")
                    continue
            matched_clips += 1
            for index, word in enumerate(row["words"], 1):
                if word["word"].upper() != "YES":
                    continue
                start = round(word["start"] * RATE)
                end = round(word["end"] * RATE)
                if not 0 <= start < end <= span:
                    raise ValueError(f"Unexpected word times in {ident}")
                words.append(dict(zip(WORD_COLUMNS, (
                    ident, index, start, end, offset + start, offset + end,
                ), strict=True)))
    write_rows(args.output, WORD_COLUMNS, words)
    print(f"clips={matched_clips}/{len(clips)}, "
          f"aligned_yes={len(words)}/{sum(int(clip['yes_count']) for clip in clips)}")


def review_audio(args):
    import pyarrow.parquet as parquet
    import soundfile

    words = aligned_words(args.words)
    needed = {word["clip"] for word in words}
    args.out.mkdir(parents=True, exist_ok=True)
    captured = set()
    raw = parquet.ParquetFile(args.parquet)
    for batch in raw.iter_batches(batch_size=16, columns=["id", "audio"]):
        for item in batch.to_pylist():
            ident = item["id"]
            if ident not in needed:
                continue
            with soundfile.SoundFile(BytesIO(item["audio"]["bytes"])) as sample:
                pcm = sample.read(dtype="int16")
                soundfile.write(args.out / (ident + ".wav"), pcm, sample.samplerate, subtype="PCM_16")
            captured.add(ident)
    if captured != needed:
        raise ValueError(f"Missing clips: {sorted(needed - captured)}")
    rows = []
    for word in words:
        clip = word["clip"]
        rows.append({"audio": clip + ".wav", "word_index": word["word_index"],
                     "start_ms_auto": int(word["clip_start_sample"]) * 1000 / RATE,
                     "end_ms_auto": int(word["clip_end_sample"]) * 1000 / RATE,
                     "start_ms_review": "", "end_ms_review": "", "review_note": ""})
    write_rows(args.out / "word_review.csv", tuple(rows[0]), rows)
    print(f"{len(captured)} source clips and {len(rows)} annotated words")


def aligned_words(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def word_intervals(words, clips):
    clip_indices = {clip["clip"]: index for index, clip in enumerate(clips)}
    for index, word in enumerate(words):
        start = int(word["wav_start_sample"]) + RATE // 10
        stop = int(word["wav_end_sample"]) + RATE // 2 + 1
        if index + 1 < len(words):
            stop = min(stop, int(words[index + 1]["wav_start_sample"]) + RATE // 10)
        yield word, clip_indices[word["clip"]], start, stop


def score_words(args, clips, fired, class_margins):
    words = aligned_words(args.words)
    eligible = set()
    reporting = []
    for word, clip_index, start, stop in word_intervals(words, clips):
        eligible.add(clip_index)
        events = fired[clip_index]
        matched = next((end for end, _ in events if start <= end * RATE // 1000 < stop), None)
        row = {**word, "matched_trigger_end_ms": "" if matched is None else matched}
        if class_margins:
            margins = [margin for end, margin in class_margins.get(clip_index, ()) if start <= end < stop]
            row.update(windows_scored=len(margins), peak_yes_margin=max(margins) if margins else "")
        reporting.append(row)
    hits = sum(row["matched_trigger_end_ms"] != "" for row in reporting)
    covered_triggers = sum(len(fired[index]) for index in eligible)
    print(f"word_hits={hits}/{len(words)}, aligned_clips={len(eligible)}/{len(clips)}, "
          f"unmatched_triggers_in_aligned_clips={covered_triggers - hits}")
    if class_margins:
        misses = [row for row in reporting if row["matched_trigger_end_ms"] == ""]
        led = sum(row["windows_scored"] > 0 and row["peak_yes_margin"] > 0 for row in misses)
        print(f"missed_words_with_yes_strictly_first_in_a_window={led}/{len(misses)}")
    if args.word_output:
        columns = (*WORD_COLUMNS, "matched_trigger_end_ms")
        if class_margins:
            columns += ("windows_scored", "peak_yes_margin")
        write_rows(args.word_output, columns, reporting)


def trigger_frames(capture, profile, clips):
    import json

    from kws_data import CLASSES, TARGET_CLASS
    from kws_stream_eval import captured_windows
    from kws_stream import KeywordTrigger, score_features

    settings = json.loads(profile.read_text(encoding="utf-8"))
    hop = settings["hop_ms"] * RATE // 1000
    audio_end = int(clips[-1]["score_until_sample"])
    starts = [int(clip["start_sample"]) for clip in clips]
    trigger = KeywordTrigger(**settings["trigger"])
    frames = captured_windows(capture.read_text(encoding="utf-8-sig"))
    if [int(frame[1]) * RATE // 1000 for frame in frames] != list(range(RATE, audio_end + 1, hop)):
        raise ValueError(f"{capture.name} does not cover the complete reading")
    by_clip = defaultdict(list)
    last_trigger = ""
    for _, end_ms, _, _, _, fired, encoded, *_ in frames:
        end_ms = int(end_ms)
        end_sample = end_ms * RATE // 1000
        scores = list(map(int, encoded.split()))
        if len(scores) != len(CLASSES):
            raise ValueError(f"{capture.name} window {end_ms} ms does not contain all class scores")
        gap = score_features(scores)[len(CLASSES)]
        was_active = trigger.active
        cooldown = max(0, trigger.cooldown - 1)
        fired_again = trigger.update(scores)
        if fired_again != bool(int(fired)):
            raise ValueError(f"{capture.name} trigger differs at {end_ms} ms")
        score = trigger.margins[-1]
        allowed_score = trigger.minimum_score is None or scores[TARGET_CLASS] >= trigger.minimum_score
        strong = allowed_score and trigger.strong_margin is not None and score >= trigger.strong_margin
        qualified = strong or trigger.confirmations >= trigger.confirm_windows
        active = was_active and trigger.negatives < trigger.rearm_windows
        clip_index = bisect_left(starts, end_sample) - 1
        by_clip[clip_index].append({
            "end_ms": end_ms, "end_sample": end_sample, "yes_score": scores[TARGET_CLASS],
            "yes_lead": gap, "trigger_score": score,
            "confirmation_count": min(trigger.confirmations, trigger.confirm_windows),
            "strong_threshold_met": int(strong), "qualified": int(qualified),
            "cooldown_windows": cooldown, "waiting_to_rearm": int(active),
            "previous_trigger_ms": last_trigger, "triggered": int(fired_again),
        })
        if fired_again:
            last_trigger = end_ms
    return by_clip, len(frames), hop


def missed_stage(frames):
    if not frames:
        return "no_window"
    if any(frame["triggered"] for frame in frames):
        return "detected"
    if any(frame["qualified"] for frame in frames):
        return "repeat_suppression"
    if any(frame["confirmation_count"] for frame in frames):
        return "confirmation"
    return "below_weak_threshold"


def diagnose_trigger(args):
    clips = recordings(args.manifest, "yes")
    old, old_count, old_hop = trigger_frames(args.old_capture, args.old_profile, clips)
    new, new_count, new_hop = trigger_frames(args.new_capture, args.new_profile, clips)
    if old_hop != new_hop:
        raise ValueError("Reading captures use different window steps")

    summaries, details = [], []
    for word, clip_index, start, stop in word_intervals(aligned_words(args.words), clips):
        key = {name: word[name] for name in ("clip", "word_index")}
        recording_start = int(clips[clip_index]["start_sample"])
        previous = [frame for frame in old[clip_index] if start <= frame["end_sample"] < stop]
        current = [frame for frame in new[clip_index] if start <= frame["end_sample"] < stop]
        first_lead = next((frame for frame in current if frame["yes_lead"] > 0), None)
        near_triggers = [frame["end_ms"] for frame in new[clip_index]
                         if frame["triggered"] and start - new_hop <= frame["end_sample"] < stop + new_hop
                         and not start <= frame["end_sample"] < stop]
        summaries.append({
            **word,
            "clip_start_ms": int(word["clip_start_sample"]) * 1000 / RATE,
            "clip_end_ms": int(word["clip_end_sample"]) * 1000 / RATE,
            "match_start_ms": start * 1000 / RATE, "match_end_exclusive_ms": stop * 1000 / RATE,
            "old_trigger_ms": next((f["end_ms"] for f in previous if f["triggered"]), ""),
            "new_trigger_ms": next((f["end_ms"] for f in current if f["triggered"]), ""),
            "windows_in_match_interval": len(current),
            "old_peak_yes_lead": max((f["yes_lead"] for f in previous), default=""),
            "new_peak_yes_lead": max((f["yes_lead"] for f in current), default=""),
            "new_peak_trigger_score": max((f["trigger_score"] for f in current), default=""),
            "new_max_confirmation_count": max((f["confirmation_count"] for f in current), default=""),
            "new_qualified_windows": sum(f["qualified"] for f in current),
            "new_qualified_during_cooldown": sum(f["qualified"] and f["cooldown_windows"] > 0 for f in current),
            "new_qualified_while_waiting_to_rearm": sum(f["qualified"] and f["waiting_to_rearm"] for f in current),
            "new_first_yes_lead_window_ms": first_lead["end_ms"] if first_lead else "",
            "new_first_yes_lead_window_stage": missed_stage([first_lead]) if first_lead else "",
            "nearby_new_trigger_ms": " ".join(map(str, near_triggers)),
            "new_stage": missed_stage(current),
        })
        for version, by_clip in (("old", old), ("new", new)):
            for frame in by_clip[clip_index]:
                end = frame["end_sample"]
                if start - new_hop <= end < stop + new_hop:
                    details.append({
                        **key, "version": version, "in_match_interval": int(start <= end < stop),
                        "clip_window_end_ms": (end - recording_start) * 1000 / RATE,
                        **frame, "stage": missed_stage([frame]),
                    })
    write_rows(args.output, tuple(summaries[0]), summaries)
    write_rows(args.window_output, tuple(details[0]), details)
    misses = [row for row in summaries if row["new_trigger_ms"] == ""]
    losses = [row for row in misses if row["old_trigger_ms"] != ""]
    print(f"Exact trigger replay: {old_count} old and {new_count} new windows")
    print("New misses:", dict(Counter(row["new_stage"] for row in misses)))
    print("Old hits missed by new:", dict(Counter(row["new_stage"] for row in losses)))


def score(args):
    if args.words:
        from kws_data import TARGET_CLASS
        from kws_stream_eval import WINDOW_RESULT

    clips = recordings(args.manifest, args.take)
    starts = [int(clip["start_sample"]) for clip in clips]
    length = int(clips[-1]["score_until_sample"])
    fired = defaultdict(list)
    class_margins = defaultdict(list)
    finished = False
    total = covered = previous_end = inside = last_inside = 0
    with args.capture.open(encoding="utf-8-sig") as stream:
        for raw in stream:
            line = raw.strip()
            if line.startswith("KWS_HOP_MS="):
                hop = int(line.split("=")[-1]) * RATE // 1000
            elif line.startswith("KWS_INPUT_MS="):
                width = int(line.split("=")[-1]) * RATE // 1000
            elif line in ("EPV32_PYNQ_OK", "KWS_SOFTWARE_OK"):
                finished = True
            elif match := WINDOW.fullmatch(line.split(" scores=", 1)[0]):
                step, end_ms, triggered = map(int, match.groups())
                end = RATE + total * hop
                if step != total or end_ms != end * 1000 // RATE or end > length:
                    raise ValueError(f"Unexpected playback window {step} at {end_ms} ms")
                start = end - width
                covered += end - max(previous_end, start)
                previous_end = end
                total += 1
                index = bisect_left(starts, end) - 1
                crossing = start < starts[index]
                if not crossing:
                    inside += end - max(last_inside, start)
                    last_inside = end
                if triggered:
                    fired[index].append((end_ms, crossing))
                if args.words and (full := WINDOW_RESULT.fullmatch(line)):
                    values = list(map(int, full[7].split()))
                    best_other = max(values[:TARGET_CLASS] + values[TARGET_CLASS + 1:])
                    class_margins[index].append((end, values[TARGET_CLASS] - best_other))
    expected = 1 + (length - RATE) // hop
    if total != expected or not finished:
        raise ValueError(f"Incomplete playback: got {total}, expected {expected} windows")
    events = sum(map(len, fired.values()))
    crosses = sum(crossing for group in fired.values() for _, crossing in group)
    print(f"windows={total}, covered_seconds={covered / RATE:.6f}, triggers={events}, "
          f"crossing_recordings={crosses}")
    if args.take == "negative":
        print(f"false_triggers_per_hour={events * 3600 * RATE / covered:.6f}")
        print(f"covered_within_recordings_seconds={inside / RATE:.6f}, "
              f"triggers_within_recordings={events - crosses}, "
              f"false_triggers_per_hour_within_recordings={(events - crosses) * 3600 * RATE / inside:.6f}")
    else:
        print(f"sentences_with_trigger={len(fired)}/{len(clips)}")
        if args.words:
            score_words(args, clips, fired, class_margins)
    reporting = []
    for index, clip in enumerate(clips):
        reporting.append({
            "clip": clip["clip"], "speaker": clip["speaker"], "yes_count": clip["yes_count"],
            "trigger_count": len(fired[index]),
            "crossing_recordings": sum(crossing for _, crossing in fired[index]),
            "trigger_end_ms": " ".join(str(end) for end, _ in fired[index]),
        })
    if args.output:
        write_rows(args.output, ("clip", "speaker", "yes_count", "trigger_count",
                                 "crossing_recordings", "trigger_end_ms"), reporting)


def software(args):
    import json

    import numpy as np

    from kws_data import features_from_pcm
    from kws_model import forward_int8
    from kws_suffix import ENDING, apply_suffix, window_suffix
    from train_kws import load_quant_bundle

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "02_验证与工具/板卡构建"))
    from kws_stream import DEFAULT_HOP_MS, KeywordTrigger, pcm_windows

    profile = json.loads(args.profile.read_text(encoding="utf-8"))
    hop = profile.get("hop_ms", DEFAULT_HOP_MS)
    width = profile.get("input_ms", 1000)
    reduce_noise = profile.get("noise_reduction", False)
    standard_mel = profile.get("standard_mel", False)
    trigger = KeywordTrigger(**profile.get("trigger", {}))
    weights, _, _ = load_quant_bundle(args.bundle)
    windows = pcm_windows(args.wav, hop, width)
    step = 0
    with args.capture.open("w", encoding="utf-8") as output:
        print(f"KWS_HOP_MS={hop}\nKWS_INPUT_MS={width}\nKWS_PROGRAM=software", file=output)
        while batch := list(islice(windows, 32)):
            features = np.stack([features_from_pcm(pcm, reduce_noise, standard_mel=standard_mel)
                                 for _, pcm in batch])
            scores, _ = forward_int8(features, weights, want_layers=False)
            if weights.get("suffix") is not None:
                layout = weights["suffix"].get("layout", ENDING)
                auxiliary = np.stack([window_suffix(pcm, layout) for _, pcm in batch])
                scores = apply_suffix(scores, auxiliary, weights["suffix"])
            for (end, _), values in zip(batch, scores.tolist(), strict=True):
                print(f"KWS_WINDOW step={step} end_ms={end * 1000 // RATE} "
                      f"trigger={int(trigger.update(values))}", file=output)
                step += 1
        print("KWS_SOFTWARE_OK", file=output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    build = commands.add_parser("prepare")
    build.add_argument("--parquet", type=Path, required=True)
    build.add_argument("--out", type=Path, required=True)
    build.add_argument("--manifest", type=Path, required=True)
    build.set_defaults(run=prepare)
    align = commands.add_parser("align-words")
    align.add_argument("--manifest", type=Path, required=True)
    align.add_argument("--alignment", type=Path, required=True)
    align.add_argument("--wav", type=Path, required=True)
    align.add_argument("--output", type=Path, required=True)
    align.set_defaults(run=align_words)
    review = commands.add_parser("review-audio", help="export original clips alongside the automatic word positions")
    review.add_argument("--parquet", type=Path, required=True)
    review.add_argument("--words", type=Path, required=True)
    review.add_argument("--out", type=Path, required=True)
    review.set_defaults(run=review_audio)
    evaluate = commands.add_parser("score")
    evaluate.add_argument("--manifest", type=Path, required=True)
    evaluate.add_argument("--take", choices=TAKES, required=True)
    evaluate.add_argument("--capture", type=Path, required=True)
    evaluate.add_argument("--output", type=Path)
    evaluate.add_argument("--words", type=Path)
    evaluate.add_argument("--word-output", type=Path)
    evaluate.set_defaults(run=score)
    diagnose = commands.add_parser("diagnose-trigger", help="explain each word using the saved board scores")
    for name in ("manifest", "words", "old-capture", "old-profile", "new-capture", "new-profile",
                 "output", "window-output"):
        diagnose.add_argument(f"--{name}", type=Path, required=True)
    diagnose.set_defaults(run=diagnose_trigger)
    replay = commands.add_parser("software")
    replay.add_argument("--wav", type=Path, required=True)
    replay.add_argument("--bundle", type=Path, required=True)
    replay.add_argument("--profile", type=Path, required=True)
    replay.add_argument("--capture", type=Path, required=True)
    replay.set_defaults(run=software)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    sys.exit(main())
