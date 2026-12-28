"""Assemble a replay from unused Speech Commands test speakers and clips."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import csv
import json
import wave

import numpy as np

from merge_reply_events import HERE
from kws_data import SAMPLE_RATE, read_wav_pcm16
from kws_stream_eval import speech_span


def speaker(relative):
    return Path(relative).name.split("_nohash_")[0]


def previous_negatives(corpus, manifest):
    testing = sorted((corpus / "testing_list.txt").read_text(encoding="utf-8").splitlines())
    positive = defaultdict(list)
    negative = []
    for item in testing:
        if Path(item).parent.name == "yes":
            positive[speaker(item)].append(item)
        else:
            negative.append(item)
    random = np.random.default_rng(manifest["seed"])
    random.shuffle(negative)
    groups = len(manifest["clips"]) // 3
    pairs = [name for name, files in positive.items() if len(files) >= 2]
    random.shuffle(pairs)
    singles = sorted(set(positive) - set(pairs[:groups]))
    random.shuffle(singles)
    return testing, negative, random


def audit_previous(corpus, anchor, manifest, switches):
    testing, negatives, random = previous_negatives(corpus, manifest)
    position = SAMPLE_RATE
    old = manifest["negative_clips"]
    selected = []
    with wave.open(str(anchor / "continuous.wav"), "rb") as replay:
        for number, name in enumerate(negatives[:old]):
            pcm = read_wav_pcm16(corpus / name)
            start, end = position, position + len(pcm)
            next_start = end + 16 * int(random.choice((0, 70, 130, 230)))
            if number == old // 2 and position // 16 != manifest["negative_background_start_ms"]:
                raise ValueError("The reconstructed clean and mixed negative segments do not align")
            for at in switches:
                if start <= at * 16 < end:
                    selected.append(dict(trigger_ms=at, label=Path(name).parent.name,
                                         start_ms=start//16, end_ms=end//16, clip=name, region="speech"))
                elif end <= at * 16 < next_start:
                    selected.append(dict(trigger_ms=at, label=Path(name).parent.name,
                                         start_ms=end//16, end_ms=next_start//16, clip=name, region="following_gap"))
            if number < 3:
                replay.setpos(start)
                expected = np.rint(pcm * 32768).clip(-32768, 32767).astype("<i2").tobytes()
                if replay.readframes(len(pcm)) != expected:
                    raise ValueError("The reconstructed waveform does not match the original replay")
            position = next_start
        if position//16 + 1000 != manifest["negative_ms"]:
            raise ValueError("The reconstructed negative duration does not match the original")
    filled = 2 * (len(manifest["clips"]) // 3)
    return testing, set(negatives[:old + filled]), selected


def build(args, testing, used_negative, old):
    rng = np.random.default_rng(20261224)
    used_speakers = {speaker(clip["file"]) for clip in old["clips"]}
    words = defaultdict(list)
    negatives = []
    for path in testing:
        if Path(path).parent.name == "yes":
            if speaker(path) not in used_speakers:
                words[speaker(path)].append(path)
        elif path not in used_negative:
            negatives.append(path)
    rng.shuffle(negatives)
    pairs = sorted(name for name, files in words.items() if len(files) >= 2)
    rng.shuffle(pairs)
    clean = sorted(set(words) - set(pairs))
    rng.shuffle(clean)
    backgrounds = [args.corpus / "_background_noise_" / name
                   for name in ("running_tap.wav", "exercise_bike.wav", "doing_the_dishes.wav")]
    pieces = [read_wav_pcm16(path) for path in backgrounds]
    noise = np.concatenate([part * (10**(-34/20) / np.sqrt(np.mean(part**2))) for part in pieces])
    manifest = dict(sample_rate=SAMPLE_RATE, negative_start_ms=1000, background_rms_dbfs=-34,
                    background=[x.name for x in backgrounds], clips=[])
    position = 0
    with wave.open(str(args.out / "continuous.wav"), "wb") as file:
        file.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))

        def write(audio, mixed):
            nonlocal position
            if mixed:
                audio = audio + noise[(position + np.arange(len(audio))) % len(noise)]
            file.writeframesraw(np.rint(audio*32768).clip(-32768, 32767).astype("<i2").tobytes())
            position += len(audio)

        def pause(ms, mixed):
            write(np.zeros(ms*16), mixed)

        def target(relative, mixed, pattern):
            start = position // 16
            write(speech_span(read_wav_pcm16(args.corpus / relative)), mixed)
            manifest["clips"].append(dict(file=relative, **{"class": "yes"}, pattern=pattern,
                                          start_ms=start, end_ms=position//16,
                                          background="mixed" if mixed else "clean"))

        count = min(1000, len(negatives)-len(clean)-len(pairs))
        pause(1000, False)
        for number, name in enumerate(negatives[:count]):
            mixed = number >= count//2
            if number == count//2:
                manifest["negative_background_start_ms"] = position//16
            write(read_wav_pcm16(args.corpus / name), mixed)
            pause(int(rng.choice((0, 70, 160, 260))), mixed)
        pause(1000, True)
        manifest["negative_ms"] = position//16
        filler = iter(negatives[count:])
        for i, name in enumerate(clean):
            mixed = bool(i % 2)
            target(words[name][0], mixed, "single")
            pause(600, mixed)
            write(read_wav_pcm16(args.corpus / next(filler)), mixed)
            pause(650, mixed)
        for i, name in enumerate(pairs):
            mixed = bool(i % 2)
            first, second = rng.permutation(words[name])[:2]
            target(str(first), mixed, "pair_first")
            gap = (80, 140, 250, 460)[i % 4]
            pause(gap, mixed)
            target(str(second), mixed, "pair_second")
            manifest["clips"][-1]["gap_ms"] = gap
            pause(600, mixed)
            write(read_wav_pcm16(args.corpus / next(filler)), mixed)
            pause(650, mixed)
        pause(1000, True)
    manifest["audio_ms"] = position//16
    manifest["negative_clips"] = count
    (args.out / "continuous_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("held clips", len(manifest["clips"]), "negative clips", count, "duration_ms", manifest["audio_ms"])


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("corpus", "anchor", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    old = json.loads((args.anchor / "continuous_manifest.json").read_text(encoding="utf-8"))
    testing, negatives, labels = audit_previous(args.corpus, args.anchor, old, (180300, 1837750))
    with (args.out.parent / "changed_negative_clips.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, list(labels[0]))
        writer.writeheader()
        writer.writerows(labels)
    build(args, testing, negatives, old)
