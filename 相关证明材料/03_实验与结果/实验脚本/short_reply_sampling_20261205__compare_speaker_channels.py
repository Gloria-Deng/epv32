"""Measure the same short word on the table microphone and its speaker's headset."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
from struct import unpack_from
from types import SimpleNamespace
from urllib.parse import urlencode
from zipfile import ZipFile

import numpy as np

from short_word_positions import ROOT, scores_at
from kws_conversation import meeting_index
from kws_data import SAMPLE_RATE, TARGET_CLASS, _http_range, open_pcm_wav, decode_pcm
from train_kws import load_quant_bundle
from train_kws_acoustic import SHORT_MS, groups


ORIGIN = "https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus"


def wav_payload(header):
    offset = 12
    while offset + 8 <= len(header):
        kind, size = unpack_from("<4sI", header, offset)
        offset += 8
        if kind == b"fmt ":
            encoding, channels, rate, _, _, bits = unpack_from("<HHIIHH", header, offset)
        if kind == b"data":
            if (encoding, channels, rate, bits) != (1, 1, SAMPLE_RATE, 16):
                raise ValueError("Expected the published 16 kHz PCM headset channel")
            return offset, size // 2
        offset += size + size % 2
    raise ValueError("WAV header does not contain the sample data offset")


def available_range(url, first, last):
    for attempt in range(3):
        query = urlencode(dict(offset=first, pass_number=attempt))
        try:
            return _http_range(f"{url}?{query}", first, last)
        except (OSError, RuntimeError):
            if attempt == 2:
                raise


def headset_clip(meeting, channel, first, end, cache):
    path = cache / f"{meeting}.Headset-{channel}.{first}-{end}.pcm"
    if path.is_file():
        return decode_pcm(path.read_bytes(), 1, 2)
    url = f"{ORIGIN}/{meeting}/audio/{meeting}.Headset-{channel}.wav"
    start, count = wav_payload(available_range(url, 0, 4095))
    if end > count:
        raise ValueError(f"{meeting}: word range is outside the headset recording")
    samples = available_range(url, start + first * 2, start + end * 2 - 1)
    path.write_bytes(samples)
    return decode_pcm(samples, 1, 2)


def compare(task, official, dense, audio, cache):
    meeting, channel, word, last = task
    begin, end = word["start_ms"], word["end_ms"]
    first = max(1500, begin + 100)
    ends = np.arange((first + 24) // 25 * 25, last + 1, 25)
    start = int(ends[0] - 1500)
    stop = int(ends[-1])
    samples_per_ms = SAMPLE_RATE // 1000
    source = audio / f"{meeting}.Array1-01.wav"
    with open_pcm_wav(source) as far:
        far.setpos(start * samples_per_ms)
        signal = decode_pcm(far.readframes((stop-start) * samples_per_ms), 1, 2)
    nearby = headset_clip(meeting, channel, start * samples_per_ms, stop * samples_per_ms, cache)
    result = []
    for name, (weights, profile, layout) in (("official", official), ("dense", dense)):
        for mic, pcm in (("table", signal), ("own_headset", nearby)):
            raw, score = scores_at(pcm, ends-start, weights, profile, layout)
            margin = raw[:, TARGET_CLASS] - np.delete(raw, TARGET_CLASS, axis=1).max(axis=1)
            result.append(dict(meeting=meeting, speaker=word["speaker"], headset=channel,
                               begin_ms=begin, end_ms=end, overlap=int(word["overlaps"]),
                               model=name, microphone=mic, peak_margin=int(margin.max()),
                               yes_first=int((margin > 0).any()), peak_trigger=int(score.max()),
                               above_weak=int((score >= profile["trigger"]["weak_margin"]).any())))
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    for option in ("ami", "plan", "audio", "cache", "dense", "out"):
        parser.add_argument("--" + option, type=Path, required=True)
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    models = []
    for folder, layout in ((ROOT / "03_实验与结果/results/bench/kws/continuous_noise_20261204", "original"),
                           (args.dense, "short-reply")):
        weights, _, _ = load_quant_bundle(folder)
        profile = json.loads((folder / "trigger_profile.json").read_text(encoding="utf-8"))
        models.append((weights, profile, layout))
    meetings = groups(SimpleNamespace(ami=args.ami, icsi=None, meeting_plan=args.plan))["test"]
    with ZipFile(args.ami) as archive:
        index = meeting_index(archive)
    tasks = []
    for meeting in meetings:
        name, words = meeting["meeting"], meeting["targets"]
        channels = {row.attrib["global_name"]: row.attrib["channel"] for row in index[name]}
        for i, word in enumerate(words):
            begin, end = word["start_ms"], word["end_ms"]
            if end - begin > SHORT_MS:
                continue
            stop = end + 500
            if i + 1 < len(words):
                stop = min(stop, words[i+1]["start_ms"] + 99)
            if (max(1500, begin + 100) + 24) // 25 * 25 <= stop:
                tasks.append((name, channels[word["speaker"]], word, stop))
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = [row for result in pool.map(lambda task: compare(task, *models, args.audio, args.cache), tasks)
                for row in result]
    with args.out.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
