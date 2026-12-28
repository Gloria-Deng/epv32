"""Prepare and score a reproducible continuous replay of public Speech Commands audio."""

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
from collections import defaultdict
from itertools import islice
from math import gcd
import json
from pathlib import Path
import re
import sys
import wave

import numpy as np

from kws_data import CLASSES, SAMPLE_RATE, TARGET_CLASS, collect_split, read_wav_pcm16

SEED = 20261202
GAP_SAMPLES = SAMPLE_RATE // 2
SEGMENT_MS = 1500
HOP_MS = 250
WINDOW_RESULT = re.compile(
    r"^KWS_WINDOW step=(\d+) end_ms=(\d+) cycles=(\d+) host_ms=([\d.]+) "
    r"predicted=(\w+) trigger=([01]) scores=([\d -]+)"
    r"(?: keyword_id=(\d+) core_request_id=(\d+))?$", re.M
)
FLOW = Path(__file__).resolve().parents[2] / "02_验证与工具/板卡构建"
sys.path.insert(0, str(FLOW))


def prepare(data_root, out, validation=False):
    out.mkdir(parents=True, exist_ok=True)
    grouped = [[] for _ in CLASSES]
    split = collect_split(data_root, "valid") if validation else collect_split(data_root, "test", data_root)
    for path, label in split:
        if isinstance(path, Path):
            grouped[label].append(path)
    order = np.random.default_rng(SEED)
    for clips in grouped:
        order.shuffle(clips)
    unknown = len(grouped[CLASSES.index("unknown")])
    limits = {"unknown": min(408, unknown) if validation else unknown, "silence": 64}
    negatives = [clip for label, clips in enumerate(grouped) if label != TARGET_CLASS
                 for clip in clips[:limits.get(CLASSES[label], 24)]]
    order.shuffle(negatives)
    targets = grouped[TARGET_CLASS][:64]
    negative_set = set(negatives)
    fillers = [clip for label, clips in enumerate(grouped) if label != TARGET_CLASS
               for clip in clips if clip not in negative_set]
    order.shuffle(fillers)

    clips = negatives + [clip for pair in zip(targets, fillers) for clip in pair]
    indices = {clip: label for label, group in enumerate(grouped) for clip in group}
    manifest = {"seed": SEED, "sample_rate": SAMPLE_RATE, "window_ms": 1000, "hop_ms": HOP_MS,
                "split": "validation" if validation else "test",
                "negative_ms": 1000 + len(negatives) * SEGMENT_MS,
                "audio_ms": 1000 + len(clips) * SEGMENT_MS, "clips": []}
    with wave.open(str(out / "continuous.wav"), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(SAMPLE_RATE)
        audio.writeframes(np.zeros(SAMPLE_RATE, dtype="<i2").tobytes())
        silence = np.zeros(GAP_SAMPLES, dtype="<i2").tobytes()
        for index, clip in enumerate(clips):
            pcm = read_wav_pcm16(clip)[:SAMPLE_RATE]
            padded = np.zeros(SAMPLE_RATE, dtype="<i2")
            padded[:len(pcm)] = (pcm * 32768).round().clip(-32768, 32767).astype("<i2")
            audio.writeframes(padded.tobytes() + silence)
            manifest["clips"].append({"file": clip.relative_to(data_root).as_posix(), "class": CLASSES[indices[clip]],
                                      "start_ms": 1000 + index * SEGMENT_MS})
    (out / "continuous_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared {len(negatives)} negative clips, {len(targets)} target clips, {manifest['audio_ms'] / 1000:g} s")


def speech_span(pcm):
    frame = SAMPLE_RATE // 50
    padded = np.pad(pcm, (0, -len(pcm) % frame))
    power = np.mean(padded.reshape(-1, frame) ** 2, axis=1)
    active = np.flatnonzero(power > power.max() * 0.01)
    if not active.size:
        return pcm
    return pcm[active[0] * frame:(active[-1] + 1) * frame]


def prepare_events(data_root, out, validation, backgrounds, training=False, seed=SEED):
    out.mkdir(parents=True, exist_ok=True)
    split = "training" if training else "validation" if validation else "test"
    lists = {name: (data_root / f"{name}_list.txt").read_text(encoding="utf-8").splitlines()
             for name in ("validation", "testing")}
    speakers = {name: {Path(clip).name.split("_nohash_")[0] for clip in paths}
                for name, paths in lists.items()}
    if speakers["validation"] & speakers["testing"]:
        raise ValueError("Validation and test lists share speakers")
    rng = np.random.default_rng(seed)
    if training:
        held_out = speakers["validation"] | speakers["testing"]
        recording_list = [path.relative_to(data_root).as_posix() for path, _ in collect_split(data_root, "train")
                          if isinstance(path, Path) and path.name.split("_nohash_")[0] not in held_out]
    else:
        recording_list = lists["validation" if validation else "testing"]
    by_speaker = defaultdict(list)
    negatives = []
    for relative in sorted(recording_list):
        path = Path(relative)
        if path.parent.name == CLASSES[TARGET_CLASS]:
            by_speaker[path.name.split("_nohash_")[0]].append(path)
        else:
            negatives.append(path)
    rng.shuffle(negatives)
    negative_count = 2500 if training else 1000 if validation else 1800
    groups = 256 if training else 64
    paired = [speaker for speaker, clips in by_speaker.items() if len(clips) >= 2]
    rng.shuffle(paired)
    paired = paired[:groups]
    singles = sorted(set(by_speaker) - set(paired))
    rng.shuffle(singles)
    if len(negatives) < negative_count + groups * 2 or min(len(paired), len(singles)) < groups:
        raise ValueError(f"Not enough {split} recordings for the continuous replay")

    noise_clips = [read_wav_pcm16(path) for path in backgrounds]
    noise = np.concatenate([clip * (10 ** (-36 / 20) / np.sqrt(np.mean(clip ** 2))) for clip in noise_clips])
    manifest = {
        "seed": seed, "split": split, "sample_rate": SAMPLE_RATE,
        "window_ms": 1000, "hop_ms": HOP_MS, "negative_start_ms": 1000,
        "negative_clips": negative_count, "background": [path.name for path in backgrounds], "background_rms_dbfs": -36,
        "clips": [],
    }
    position = 0
    next_filler = iter(negatives[negative_count:])
    samples_per_ms = SAMPLE_RATE // 1000
    with wave.open(str(out / "continuous.wav"), "wb") as audio:
        audio.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))

        def write(pcm, with_noise=False):
            nonlocal position
            if with_noise:
                pcm = pcm + noise[(position + np.arange(len(pcm))) % len(noise)]
            audio.writeframesraw((pcm * 32768).round().clip(-32768, 32767).astype("<i2").tobytes())
            position += len(pcm)

        def pause(ms, with_noise=False):
            write(np.zeros(ms * samples_per_ms), with_noise)

        def target(relative, with_noise, pattern):
            waveform = speech_span(read_wav_pcm16(data_root / relative))
            start_ms = position // samples_per_ms
            write(waveform, with_noise)
            manifest["clips"].append({
                "file": relative.as_posix(), "class": CLASSES[TARGET_CLASS],
                "start_ms": start_ms, "end_ms": position // samples_per_ms,
                "background": "mixed" if with_noise else "clean", "pattern": pattern,
            })

        pause(1000)
        for index, relative in enumerate(negatives[:negative_count]):
            with_noise = index >= negative_count // 2
            if index == negative_count // 2:
                manifest["negative_background_start_ms"] = position // samples_per_ms
            write(read_wav_pcm16(data_root / relative), with_noise)
            pause(int(rng.choice((0, 70, 130, 230))), with_noise)
        pause(1000, True)
        manifest["negative_ms"] = position // samples_per_ms
        for half, with_noise in enumerate((False, True)):
            for index in range(half * (groups // 2), (half + 1) * (groups // 2)):
                pause(int(rng.choice((80, 140, 200, 310))), with_noise)
                target(by_speaker[singles[index]][0], with_noise, "single")
                pause(600, with_noise)
                write(read_wav_pcm16(data_root / next(next_filler)), with_noise)
                pause(650, with_noise)
                clips = by_speaker[paired[index]]
                rng.shuffle(clips)
                target(clips[0], with_noise, "pair_first")
                gap = int(rng.choice((80, 160, 280, 460)))
                pause(gap, with_noise)
                target(clips[1], with_noise, "pair_second")
                manifest["clips"][-1]["gap_ms"] = gap
                pause(650, with_noise)
                write(read_wav_pcm16(data_root / next(next_filler)), with_noise)
        pause(1000, True)
    manifest["audio_ms"] = position // samples_per_ms
    (out / "continuous_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared {split} replay: {negative_count} negative clips, {len(manifest['clips'])} targets, "
          f"{manifest['audio_ms'] / 1000:g} s")


def captured_windows(transcript):
    rows = WINDOW_RESULT.findall(transcript)
    if "EPV32_PYNQ_OK" not in transcript or not rows:
        raise ValueError("Board capture did not complete the replay")
    if [int(row[0]) for row in rows] != list(range(len(rows))):
        raise ValueError("Board capture has missing or unordered windows")
    program = re.search(r"^KWS_PROGRAM=(\w+)$", transcript, re.M)
    identifiers = [(int(keyword), int(core)) for *_, keyword, core in rows if keyword and core]
    if program or identifiers:
        maximum = 0x7FFFFFFF if program and program[1] == "resident" else 0xFFFFFFFF
        if len(identifiers) != len(rows) or any(
            current != tuple(number % maximum + 1 for number in previous)
            for previous, current in zip(identifiers, identifiers[1:])
        ):
            raise ValueError("Board capture has missing or unordered request IDs")
    return rows


def summarize(manifest_path, capture):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    transcript = capture.read_text(encoding="utf-8-sig")
    hop_line = re.search(r"^KWS_HOP_MS=(\d+)$", transcript, re.M)
    hop_ms = int(hop_line[1]) if hop_line else manifest["hop_ms"]
    rows = captured_windows(transcript)
    end_times = list(range(manifest["window_ms"], manifest["audio_ms"] + 1, hop_ms))
    if end_times != [int(row[1]) for row in rows]:
        raise ValueError("Board capture does not cover the complete replay")
    triggers = [int(row[1]) for row in rows if row[5] == "1"]
    window_ms = np.asarray([float(row[3]) for row in rows])
    timing_device = "arm" if "KWS_TIMING_SOURCE=pynq_arm" in transcript.splitlines() else "host"
    result = {
        "audio_seconds": manifest["audio_ms"] / 1000,
        "windows": len(rows), "hop_ms": hop_ms, **score_triggers(manifest, triggers),
        "median_epv_cycles": float(np.median([int(row[2]) for row in rows])),
        f"median_{timing_device}_window_ms": float(np.median(window_ms)),
        f"p95_{timing_device}_window_ms": float(np.percentile(window_ms, 95)),
    }
    if rows[0][7]:
        result["keyword_ids"] = [int(rows[0][7]), int(rows[-1][7])]
        result["core_request_ids"] = [int(rows[0][8]), int(rows[-1][8])]
    return result


def match_targets(manifest, triggers):
    mixed = iter(sorted(t for t in triggers if t > manifest["negative_ms"]))
    pending = next(mixed, None)
    targets = sorted((clip for clip in manifest["clips"] if clip["class"] == CLASSES[TARGET_CLASS]),
                     key=lambda clip: clip["start_ms"])
    for index, clip in enumerate(targets):
        start = clip["start_ms"]
        end = clip.get("end_ms", start + 1000)
        min_offset = 100 if "end_ms" in clip else 1
        latest = end + 500
        if index + 1 < len(targets):
            latest = min(latest, targets[index + 1]["start_ms"] + min_offset - 1)
        while pending is not None and pending < start + min_offset:
            pending = next(mixed, None)
        if pending is not None and pending <= latest:
            yield clip, pending
            pending = next(mixed, None)
        else:
            yield clip, None


def score_triggers(manifest, triggers):
    negative_start = manifest.get("negative_start_ms", 0)
    negative_end = manifest["negative_ms"]
    negative_seconds = (negative_end - negative_start) / 1000
    false_on_negative = sum(negative_start <= t <= negative_end for t in triggers)
    negative_groups = {}
    if "negative_background_start_ms" in manifest:
        mixed_start = manifest["negative_background_start_ms"]
        mixed_false = sum(mixed_start < t <= negative_end for t in triggers)
        negative_groups = {
            "clean": {"seconds": (mixed_start - negative_start) / 1000, "triggers": false_on_negative - mixed_false},
            "mixed": {"seconds": (negative_end - mixed_start) / 1000, "triggers": mixed_false},
        }
    targets = list(match_targets(manifest, triggers))
    detections, after_end = [], []
    strata = defaultdict(lambda: {"hits": 0, "targets": 0})
    for clip, matched in targets:
        if matched is not None:
            detections.append(matched - clip["start_ms"])
            after_end.append(matched - clip.get("end_ms", clip["start_ms"] + 1000))
        if "pattern" in clip:
            row = strata[f"{clip['background']}/{clip['pattern']}"]
            row["targets"] += 1
            row["hits"] += int(matched is not None)
    return {
        "target_clips": len(targets), "target_hits": len(detections),
        "negative_seconds": negative_seconds,
        "negative_triggers": false_on_negative,
        "negative_triggers_per_hour": 3600 * false_on_negative / negative_seconds,
        "mixed_unmatched_triggers": len(triggers) - false_on_negative - len(detections),
        "median_detection_from_clip_start_ms": float(np.median(detections)) if detections else None,
        "p95_detection_from_clip_start_ms": float(np.percentile(detections, 95)) if detections else None,
        "median_detection_from_clip_end_ms": float(np.median(after_end)) if after_end else None,
        **({"target_groups": dict(strata)} if strata else {}),
        **({"negative_groups": negative_groups} if negative_groups else {}),
    }


def replay_scores(bundle, wav_path, manifest, hop_ms, input_ms=1000, noise_reduction=False, *, standard_mel=False):
    from kws_model import forward_int8
    from kws_data import features_from_pcm
    from kws_stream import pcm_windows
    from train_kws import load_quant_bundle

    quantized, _, _ = load_quant_bundle(bundle)
    ends, scores = [], []
    source = pcm_windows(wav_path, hop_ms, input_ms)
    while batch := list(islice(source, 128)):
        x = np.stack([features_from_pcm(pcm, noise_reduction, standard_mel=standard_mel) for _, pcm in batch])
        ends.extend(end * 1000 // SAMPLE_RATE for end, _ in batch)
        scores.extend(forward_int8(x, quantized)[0].tolist())
    if ends != list(range(manifest["window_ms"], manifest["audio_ms"] + 1, hop_ms)):
        raise ValueError("WAV duration does not match the annotated replay")
    return ends, scores


def evaluate_profile(manifest, ends, scores, score_hop, profile):
    from kws_stream import KeywordTrigger

    hop = profile.get("hop_ms", HOP_MS)
    settings = profile.get("trigger", {})
    trigger = KeywordTrigger(**settings)
    stride = hop // score_hop
    events = [end for end, output in zip(ends[::stride], scores[::stride]) if trigger.update(output)]
    return {"hop_ms": hop, "input_ms": profile.get("input_ms", 1000), "trigger": settings,
            **score_triggers(manifest, events)}


PUBLISHED_PROFILE = {
    "hop_ms": 250, "trigger": {"weak_margin": 2, "strong_margin": 5, "confirm_windows": 2, "rearm_windows": 2}
}


def published_diagnostics(manifest, ends, scores, score_hop):
    from kws_stream import KeywordTrigger

    settings = PUBLISHED_PROFILE["trigger"]
    stride = PUBLISHED_PROFILE["hop_ms"] // score_hop
    actual, unrestricted = KeywordTrigger(**settings), KeywordTrigger(**settings)
    events = defaultdict(list)
    for end, output in zip(ends[::stride], scores[::stride]):
        margin = output[TARGET_CLASS] - max(output[:TARGET_CLASS] + output[TARGET_CLASS + 1:])
        if output.index(max(output)) == TARGET_CLASS:
            events["top1"].append(end)
        if margin >= settings["weak_margin"]:
            events["weak_margin"].append(end)
        if margin >= settings["strong_margin"]:
            events["strong_margin"].append(end)
        unrestricted.active = False
        if unrestricted.update(output):
            events["without_repeat_suppression"].append(end)
        if actual.update(output):
            events["published"].append(end)
    groups = ("top1", "weak_margin", "strong_margin", "without_repeat_suppression", "published")
    matches = {name: {clip["start_ms"] for clip, end in match_targets(manifest, events[name]) if end is not None}
               for name in groups}
    return {"hop_ms": PUBLISHED_PROFILE["hop_ms"], "input_ms": 1000,
            **{name: len(matched) for name, matched in matches.items()},
            "blocked_by_repeat_suppression": len(matches["without_repeat_suppression"] - matches["published"])}


def tune_validation(bundle, wav_path, manifest_path):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("split") != "validation":
        raise ValueError("Calibration needs a replay prepared with --validation-root")
    score_hop = HOP_MS // 2
    ends, scores = replay_scores(bundle, wav_path, manifest, score_hop)
    published = evaluate_profile(manifest, ends, scores, score_hop, PUBLISHED_PROFILE)
    candidates = [published]
    for input_ms in (1000, 875, 750):
        if input_ms != 1000:
            ends, scores = replay_scores(bundle, wav_path, manifest, score_hop, input_ms)
        for hop in (125, 250):
            for average in (1, 2, 3):
                for rearm in (250 // hop, 500 // hop):
                    for confirm in (1, 2, 3):
                        for weak in (-2, 2, 4, 6, 8):
                            for strong in (None, 5, 9, 13):
                                profile = {"hop_ms": hop, "input_ms": input_ms, "trigger": {
                                    "weak_margin": weak, "strong_margin": strong, "confirm_windows": confirm,
                                    "rearm_windows": rearm, "average_windows": average,
                                }}
                                candidates.append(evaluate_profile(manifest, ends, scores, score_hop, profile))
    eligible = [candidate for candidate in candidates
                if candidate["negative_triggers"] <= published["negative_triggers"]
                and candidate["mixed_unmatched_triggers"] <= published["mixed_unmatched_triggers"]]
    selected = max(eligible, key=lambda row: (row["target_hits"], -row["negative_triggers"],
                                            -row["mixed_unmatched_triggers"], row["hop_ms"]))
    challenger = max((row for row in candidates if row["negative_triggers"] <= published["negative_triggers"]),
                     key=lambda row: (row["target_hits"] - row["mixed_unmatched_triggers"],
                                      -row["negative_triggers"], -row["mixed_unmatched_triggers"], row["hop_ms"]))
    return {"hop_ms": selected["hop_ms"], "input_ms": selected["input_ms"], "trigger": selected["trigger"],
            "validation_windows": len(ends),
            "audio_seconds": manifest["audio_ms"] / 1000, "background": manifest.get("background"),
            "profiles_evaluated": len(candidates), "published": published, "selected": selected,
            "challenger": challenger}


def evaluate_replay(bundle, wav_path, manifest_path, profile_path):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    profiles = {"published": PUBLISHED_PROFILE, "selected": profile}
    if "challenger" in profile:
        profiles["challenger"] = profile["challenger"]
    score_hop = HOP_MS
    for settings in profiles.values():
        score_hop = gcd(score_hop, settings["hop_ms"])
    noise_reduction = profile.get("noise_reduction", False)
    standard_mel = profile.get("standard_mel", False)
    scores_by_input = {length: replay_scores(bundle, wav_path, manifest, score_hop, length, noise_reduction,
                                             standard_mel=standard_mel)
                       for length in sorted({p.get("input_ms", 1000) for p in profiles.values()})}
    full_ends, full_scores = scores_by_input[1000]
    top1_events = [end for end, output in zip(full_ends, full_scores)
                   if output.index(max(output)) == TARGET_CLASS]
    return {"audio_seconds": manifest["audio_ms"] / 1000,
            "split": manifest.get("split"), "background": manifest.get("background"),
            "full_input_top1_hop_ms": score_hop,
            "targets_with_full_input_top1_window": score_triggers(manifest, top1_events)["target_hits"],
            "published_event_diagnostics": published_diagnostics(manifest, full_ends, full_scores, score_hop),
            **{name: evaluate_profile(manifest, *scores_by_input[settings.get("input_ms", 1000)], score_hop, settings)
               for name, settings in profiles.items()}}


def compare_captures(bundle, wav_path, captures):
    from kws_data import features_from_pcm
    from kws_model import forward_int8
    from kws_stream import pcm_windows
    from train_kws import load_quant_bundle

    runs = []
    for capture in captures:
        text = capture.read_text(encoding="utf-8-sig")
        rows = captured_windows(text)
        input_line = re.search(r"^KWS_INPUT_MS=(\d+)$", text, re.M)
        hop_line = re.search(r"^KWS_HOP_MS=(\d+)$", text, re.M)
        input_ms = int(input_line[1]) if input_line else 1000
        header = text.partition("KWS_WINDOW")[0].splitlines()
        noise_reduction = "KWS_NOISE_REDUCTION=1" in header
        standard_mel = "KWS_STANDARD_MEL=1" in header
        observations = [(int(end), prediction, int(trigger), scores)
                        for _, end, _, _, prediction, trigger, scores, _, _ in rows]
        inferred_hop = observations[1][0] - observations[0][0] if len(observations) > 1 else HOP_MS
        hop = int(hop_line[1]) if hop_line else inferred_hop
        runs.append((input_ms, hop, noise_reduction, standard_mel, observations))
    first_run, *others = runs
    input_ms, hop, noise_reduction, standard_mel, first = first_run
    if any(run != first_run for run in others):
        raise ValueError("Board captures disagree on window times, scores or triggers")

    quantized, _, _ = load_quant_bundle(bundle)
    source = pcm_windows(wav_path, hop, input_ms)
    start = 0
    while batch := list(islice(source, 128)):
        recorded = first[start:start + len(batch)]
        if [end * 1000 // SAMPLE_RATE for end, _ in batch] != [time for time, *_ in recorded]:
            raise ValueError("Board capture and WAV playback use different windows")
        frames = np.stack([features_from_pcm(samples, noise_reduction, standard_mel=standard_mel)
                           for _, samples in batch])
        expected, _ = forward_int8(frames, quantized)
        reported = [[int(score) for score in row[3].split()] for row in recorded]
        if not np.array_equal(expected, reported):
            raise ValueError(f"Python and board scores differ in the batch starting at window {start}")
        start += len(batch)
    if start != len(first):
        raise ValueError("Board capture and WAV playback use different windows")
    return {"captures": len(runs), "windows": len(first), "python_scores_compared": len(first) * len(CLASSES)}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="action", required=True)
    make = commands.add_parser("prepare")
    source = make.add_mutually_exclusive_group(required=True)
    source.add_argument("--test-root", type=Path)
    source.add_argument("--validation-root", type=Path)
    source.add_argument("--training-root", type=Path)
    make.add_argument("--out", type=Path, required=True)
    make.add_argument("--background", nargs="+", type=Path,
                      help="build event replay with one or more background WAVs; use the full archive root")
    make.add_argument("--seed", type=int, default=SEED, help="recording order for an event replay")
    score = commands.add_parser("score")
    score.add_argument("--manifest", type=Path, required=True)
    score.add_argument("--capture", type=Path, required=True)
    score.add_argument("--out", type=Path)
    tune = commands.add_parser("tune")
    tune.add_argument("--bundle", type=Path, required=True)
    tune.add_argument("--wav", type=Path, required=True)
    tune.add_argument("--manifest", type=Path, required=True)
    tune.add_argument("--out", type=Path, required=True)
    replay = commands.add_parser("replay")
    replay.add_argument("--bundle", type=Path, required=True)
    replay.add_argument("--wav", type=Path, required=True)
    replay.add_argument("--manifest", type=Path, required=True)
    replay.add_argument("--profile", type=Path, required=True)
    replay.add_argument("--out", type=Path)
    compare = commands.add_parser("compare")
    compare.add_argument("--bundle", type=Path, required=True)
    compare.add_argument("--wav", type=Path, required=True)
    compare.add_argument("--captures", type=Path, nargs="+", required=True)
    compare.add_argument("--out", type=Path)
    args = cli.parse_args()
    if args.action == "prepare":
        root = args.test_root or args.validation_root or args.training_root
        validation = args.validation_root is not None
        if args.training_root and not args.background:
            cli.error("--training-root requires --background")
        if args.background:
            prepare_events(root, args.out, validation, args.background,
                           training=args.training_root is not None, seed=args.seed)
        else:
            prepare(root, args.out, validation)
    else:
        if args.action == "tune":
            result = tune_validation(args.bundle, args.wav, args.manifest)
        elif args.action == "replay":
            result = evaluate_replay(args.bundle, args.wav, args.manifest, args.profile)
        elif args.action == "compare":
            result = compare_captures(args.bundle, args.wav, args.captures)
        else:
            result = summarize(args.manifest, args.capture)
        report = json.dumps(result, indent=2)
        if args.out:
            args.out.write_text(report + "\n", encoding="utf-8")
        print(json.dumps(result["selected"], indent=2) if args.action == "tune" else report)


if __name__ == "__main__":
    main()
