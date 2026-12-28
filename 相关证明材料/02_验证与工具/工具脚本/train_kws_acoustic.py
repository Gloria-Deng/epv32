"""Adapt the acoustic CNN to word-aligned meetings while keeping its trigger fixed."""

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
from shutil import copyfile
import sys
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "02_验证与工具/板卡构建"))
from kws_conversation import MICS, meeting_index, score_recording
from kws_data import (CLIP_SAMPLES, EXTENDED_BANDS, RETAINED_BANDS, INPUT_SCALE, SAMPLE_RATE, TARGET_CLASS,
                      compact_feature_filters, feature_constants, open_pcm_wav, read_wav_pcm16, round_half_away)
from kws_model import forward_int8, state_from_torch, torch_state_from_numpy, quantize_state
from kws_stream_eval import captured_windows, score_triggers
from kws_temporal import PHASE_TAPS, adjust_temporal_yes, phase_input
from train_kws import load_quant_bundle, write_quant_bundle
from train_kws_crossroom import SOURCES, ADDITIONAL_TEST
from train_kws_phases import SPLITS, current_score
from train_kws_aligned import ADDITIONAL_PREVIOUS, FRESH
from train_kws_temporal import GROUPS, NEAR_WORDS, words_for, write_data
from train_kws_trigger import events_at


AMI = {
    "train": ("IN1008", "EN2006a", "ES2013d", "TS3010d", "TS3008d", "IS1008d",
              "ES2015d", "TS3005d", "IS1007d", "IN1016", "IB4004", "ES2005b"),
    "development": ("EN2009b", "IN1001", "TS3004d", "ES2014d", "IS1006d", "TS3012b", "ES2016d"),
    "test": ("ES2002d", "ES2009a", "IS1001a", "IS1004c"),
}
ICSI = {
    "train": ("Btr001", "Btr002", "Bns003", "Bsr001", "Bmr003"),
    "development": (),
    "test": ("Bro017", "Bed011"),
}
ROOM = {"E": "Edinburgh", "I": "Idiap", "T": "TNO", "B": "ICSI Berkeley"}
HOP = SAMPLE_RATE // 4
LAYOUTS = {"original": False, "extended": EXTENDED_BANDS, "retained": RETAINED_BANDS}
SEEDS = {"original": 20261281, "extended": 20261282, "retained": 20261283}
SHORT_MS = 275


def icsi_recordings(notes, meetings, near_words=NEAR_WORDS):
    with ZipFile(notes) as archive:
        for meeting in meetings:
            targets, near, speakers = [], [], []
            for item in sorted(archive.namelist()):
                if not item.startswith(f"ICSI/Words/{meeting}.") or not item.endswith(".words.xml"):
                    continue
                channel = item.split(".")[1]
                segments = ElementTree.fromstring(archive.read(f"ICSI/Segments/{meeting}.{channel}.segs.xml"))
                speaker = next(x.attrib["participant"] for x in segments.iter("segment") if x.get("participant"))
                speakers.append(speaker)
                words = []
                for word in ElementTree.fromstring(archive.read(item)).iter("w"):
                    text = (word.text or "").strip().casefold()
                    if text.isalpha() and word.get("starttime") and word.get("endtime"):
                        words.append((round(float(word.attrib["starttime"]) * 1000),
                                      round(float(word.attrib["endtime"]) * 1000), text))
                for i, (begin, end, text) in enumerate(words):
                    if text in near_words:
                        near.append((begin, end, text))
                    if text == "yes":
                        before = begin - words[i - 1][1] if i else 9999
                        after = words[i + 1][0] - end if i + 1 < len(words) else 9999
                        targets.append(dict(speaker=speaker, start_ms=begin, end_ms=end,
                                            joined=min(before, after) <= 120))
            yield dict(meeting=meeting, targets=sorted(targets, key=lambda item: item["start_ms"]),
                       near=sorted(near), speakers=sorted(set(speakers)))


def groups(args):
    old = set().union(*GROUPS.values(), *SPLITS.values(), *SOURCES.values(), ADDITIONAL_TEST, FRESH, ADDITIONAL_PREVIOUS)
    plan = json.loads(args.meeting_plan.read_text(encoding="utf-8")) if args.meeting_plan else {}
    ami = plan.get("ami", AMI)
    icsi = plan.get("icsi", ICSI)
    microphones = plan.get("microphones", {})
    near_words = NEAR_WORDS | set(plan.get("near_words", ()))
    with ZipFile(args.ami) as archive:
        index = meeting_index(archive)

        def people(names):
            return {row.attrib["global_name"] for name in names for row in index[name]}

        if plan:
            old |= set().union(*AMI.values())
            if set(ami["test"]) & old:
                raise ValueError("AMI test recordings overlap previous experiments")
            old = set()
        if people(ami["test"]) & people(old | set(ami["train"]) | set(ami["development"])):
            raise ValueError("An AMI test speaker belongs to an earlier meeting")
        if people(ami["train"]) & people(ami["development"]):
            raise ValueError("AMI training and development share speakers")
        data = {}
        for split, names in ami.items():
            data[split] = []
            for name in names:
                targets, near = words_for(archive, index, name, near_words)
                data[split].append(dict(meeting=name, targets=targets, near=near,
                                        speakers=sorted(people((name,)))))
    other = {key: list(icsi_recordings(args.icsi, names, near_words)) if names else []
             for key, names in icsi.items()}
    people = {key: {s for row in rows for s in row["speakers"]} for key, rows in other.items()}
    if people["test"] & (people["train"] | people["development"]):
        raise ValueError("An ICSI test speaker belongs to training or development")
    return {split: [{**row, "microphones": microphones[row["meeting"]]}
                    if row["meeting"] in microphones else row for row in data[split] + other[split]]
            for split in data}


def recordings(args, split, metadata):
    for room in metadata[split]:
        name = room["meeting"]
        if "microphones" in room:
            microphones = room["microphones"]
        elif name.startswith("B") or name == "ES2005b":
            microphones = ("Mix-Headset",)
        elif name == "IB4004":
            microphones = ("Array1-01",)
        elif name == "IS1007d":
            microphones = ("Mix-Headset", "Array2-02")
        else:
            microphones = MICS
        for microphone in microphones:
            stem = f"{name}.{microphone}"
            wav = next((folder / (stem + ".wav") for folder in args.audio if (folder / (stem + ".wav")).is_file()), None)
            if wav is None:
                raise FileNotFoundError(stem + ".wav")
            yield {**room, "microphone": microphone, "room": ROOM[name[0]]}, wav, stem
    replay = {"train": args.command_train, "development": args.command_dev, "test": args.command_test}[split]
    for parent in replay:
        row = json.loads((parent / "continuous_manifest.json").read_text(encoding="utf-8"))
        name = f"{parent.parent.name}_{parent.name}"
        yield {**row, "replay": name}, parent / "continuous.wav", name


def feature_crops(pcm, stops, layout):
    frame, window, basis = feature_constants(LAYOUTS[layout])
    active = compact_feature_filters(LAYOUTS[layout])
    pieces = []
    for start in range(0, len(stops), 192):
        start_sample = stops[start:start+192, None, None] - CLIP_SAMPLES
        pcm_frames = pcm[start_sample + frame] * window
        spectrum = np.abs(np.fft.rfft(pcm_frames, n=512, axis=-1))[..., active]
        mel = spectrum @ basis[active]
        floor = np.percentile(mel, 25, axis=1, keepdims=True) + 0.015
        log = 0.85 * np.log1p(mel / floor) + 0.15 * np.log(np.maximum(mel, 1e-6))
        centered = np.clip((log - log.mean(axis=(1, 2), keepdims=True)) / 1.25, -4, 4)
        pieces.append(np.clip(round_half_away(centered / INPUT_SCALE), -127, 127).astype(np.int8))
    return np.concatenate(pieces)


def cache_features(args, wav, name, layout):
    destination = args.cache / f"{name}.{layout}.npz"
    if not destination.exists():
        pcm = read_wav_pcm16(wav)
        stops = np.arange(CLIP_SAMPLES, len(pcm) + 1, HOP)
        feature = feature_crops(pcm, stops, layout)
        np.savez_compressed(destination, features=feature, ends=stops * 1000 // SAMPLE_RATE)
        print(name, layout, len(stops), flush=True)
    return destination


def read_features(args, wav, name, layout):
    with np.load(cache_features(args, wav, name, layout)) as saved:
        return saved["ends"], saved["features"]


def integer_logits(x, weights):
    return np.concatenate([forward_int8(x[i:i+320], weights, want_layers=False)[0]
                           for i in range(0, len(x), 320)])


def masks(row, ends):
    positive = np.zeros(len(ends), dtype=np.float32)
    ambiguous = np.zeros(len(ends), dtype=bool)
    lexical = np.zeros(len(ends), dtype=bool)
    for word in row["targets"]:
        start, end = word["start_ms"], word["end_ms"]
        short = end - start <= SHORT_MS
        weight = 1.0 + 0.7 * short + 0.45 * word.get("joined", False)
        index = (ends >= max(start + 100, end - 42)) & (ends <= end + 420)
        positive[index] = np.maximum(positive[index], weight)
        ambiguous |= (ends >= start - 150) & (ends <= end + 920)
    for start, end, _ in row["near"]:
        lexical |= (ends >= max(start + 75, end - 60)) & (ends <= end + 420)
    return positive, ~ambiguous, lexical


def load_set(args, split, layout, reference):
    data = []
    metadata = groups(args)
    for row, wav, name in recordings(args, split, metadata):
        ends, teacher_x = read_features(args, wav, name, "original")
        teacher = integer_logits(teacher_x, reference)
        if layout == "original":
            data.append((row, ends, teacher_x, teacher))
        else:
            _, student_x = read_features(args, wav, name, layout)
            data.append((row, ends, student_x, teacher))
    return data


def train_examples(data, profile, mine_weights=None, distant_short=False):
    rng = np.random.default_rng(20261204)
    groups = {"meeting": [], "command": []}
    stats = []
    histories = np.array([-2, -1, 0])
    for row, ends, x, teacher in data:
        if "targets" not in row:
            sample = {"x": x, "teacher": teacher}
            groups["command"].append({key: value[np.maximum(np.arange(len(ends))[:, None] + histories, 0)]
                                       for key, value in sample.items()})
            continue
        strength, safe, lexical = masks(row, ends)
        negatives = np.flatnonzero(safe)
        note = current_score(teacher, profile)
        close = teacher[:, TARGET_CLASS].astype(np.int16) - np.delete(teacher, TARGET_CLASS, axis=1).max(axis=1)
        hard_triggers = negatives[np.argsort(note[negatives])[-310:]]
        hard_spectrum = negatives[np.argsort(close[negatives])[-280:]]
        background = rng.choice(negatives, min(370, len(negatives)), replace=False)
        hard_words = np.flatnonzero(safe & lexical)
        replay_hard = np.array([], dtype=np.int64)
        if mine_weights is not None:
            adapted_score = current_score(integer_logits(x, mine_weights), profile)
            fired = events_at(ends.tolist(), adapted_score, profile["trigger"])
            hits = np.searchsorted(ends, fired)

            preceding = np.maximum(hits[:, None] + histories, 0).ravel()
            replay_hard = preceding[safe[preceding]]
        selected = np.unique(np.r_[np.flatnonzero(strength), hard_triggers, hard_spectrum,
                                   hard_words, background, replay_hard])
        idx = np.maximum(selected[:, None] + histories, 0)
        weight = np.where(strength[selected] > 0, strength[selected],
                          np.where(lexical[selected], 1.65, 1.0))
        if distant_short:
            conflicting = np.isin(selected, np.r_[hard_triggers, replay_hard]) & (strength[selected] == 0)
            weight[conflicting] *= 2.0
            if row["microphone"].startswith("Array"):
                weight *= 1.35 if row["room"] == "Idiap" else 1.15
        groups["meeting"].append(dict(x=x[idx], teacher=teacher[idx], label=strength[selected] > 0,
                                      weight=weight))
        stats.append(dict(meeting=row["meeting"], microphone=row["microphone"],
                          targets=len(row["targets"]), short=sum(w["end_ms"]-w["start_ms"] <= SHORT_MS
                                                                 for w in row["targets"]),
                          joined=sum(w.get("joined", False) for w in row["targets"]),
                          positives=int((strength[selected] > 0).sum()), near_windows=len(hard_words),
                          mined_windows=len(np.unique(replay_hard)),
                          windows=len(selected)))
    joined = {group: {key: np.concatenate([row[key] for row in rows]) for key in rows[0]}
              for group, rows in groups.items()}
    return joined, stats


def short_examples(args, reference):
    rows, counts = [], []
    for recording, wav, stem in recordings(args, "train", groups(args)):
        if not recording.get("microphone", "").startswith("Array"):
            continue
        words = [word for word in recording["targets"] if word["end_ms"]-word["start_ms"] <= SHORT_MS]
        if not words:
            continue
        pcm = read_wav_pcm16(wav)
        offset = np.array([35, 95, 155, 215, 300])
        stops = np.unique(np.concatenate([word["end_ms"] + offset for word in words])) * (SAMPLE_RATE // 1000)
        stops = stops[(stops >= CLIP_SAMPLES + 2*HOP) & (stops <= len(pcm))]
        if not stops.size:
            continue
        history = stops[:, None] - np.array([2, 1, 0]) * HOP
        x = feature_crops(pcm, history.ravel(), args.layout)
        labels = np.ones(len(stops), dtype=bool)
        factor = 2.5 if recording["room"] == "Idiap" else 1.9
        reference_x = x if args.layout == "original" else feature_crops(pcm, history.ravel(), "original")
        scores = integer_logits(reference_x, reference).reshape(len(stops), 3, -1)
        pair = np.zeros(len(stops), dtype=np.float32)
        headset = next((folder / (recording["meeting"] + ".Mix-Headset.wav") for folder in args.audio
                        if (folder / (recording["meeting"] + ".Mix-Headset.wav")).is_file()), None)
        if args.paired_distill and headset is not None:
            nearby = read_wav_pcm16(headset)
            both = stops <= len(nearby)
            if both.any():
                aligned = feature_crops(nearby, history[both].ravel(), "original")
                soft = integer_logits(aligned, reference).reshape(-1, 3, scores.shape[-1])
                margin = soft[:, -1, TARGET_CLASS].astype(np.float32) - np.delete(soft[:, -1], TARGET_CLASS, axis=1).max(1)
                pair[both] = np.clip((margin+5)/16, 0, 1)
                scores[both] = soft
        rows.append(dict(x=x.reshape(-1, 3, 32, 16),
                         teacher=scores, label=labels, weight=np.full(len(stops), factor, dtype=np.float32), pair=pair))
        counts.append(dict(recording=stem, short_words=len(words), phase_windows=len(stops),
                           paired_windows=int(np.count_nonzero(pair))))
    combined = {key: np.concatenate([row[key] for row in rows]) for key in rows[0]}
    return combined, counts


def add_short_examples(args, reference, examples):
    short, counts = short_examples(args, reference)
    meeting = examples["meeting"]
    meeting["pair"] = np.zeros(len(meeting["x"]), dtype=np.float32)
    examples["meeting"] = {key: np.concatenate((value, short[key])) for key, value in meeting.items()}
    write_data(args.out / "short_training_rows.json", counts)


def dequantized(q):
    state = {}
    previous = q["input_scale"]
    for name in ("conv1", "dw1", "pw1", "dw2", "pw2", "fc"):
        weight = q[name + "_w"].astype(np.float64)
        if name.startswith("dw"):
            weight = weight.T
        weight_scale = q[name + "_weight_scale"]
        state[name + "_w"] = weight * weight_scale.reshape((-1,) + (1,) * (weight.ndim - 1))
        state[name + "_b"] = q[name + "_b"] * previous * weight_scale
        previous = q[name + "_scale"]
    return state


def event_function(profile):
    import torch

    network = profile["trigger"]["score_network"]
    event_w, event_b, event_out = (torch.tensor(network[key], dtype=torch.float32)
                                  for key in ("weights", "bias", "output"))

    def event(scores):
        best = torch.cat((scores[..., :TARGET_CLASS], scores[..., TARGET_CLASS + 1:]), dim=-1).topk(2)[0]
        row = torch.cat((scores, scores[..., TARGET_CLASS:TARGET_CLASS+1] - best), dim=2)
        linear = (row.flatten(1) @ event_w + event_b) / 64
        hidden = (linear + (linear.floor() - linear).detach()).relu()
        value = (hidden @ event_out + network["output_bias"]) / 64
        return value + (value.floor() - value).detach()

    return event


def acoustic_fit(data, reference, profile, layout, epochs, threads, head_only=False, command_focus=False,
                 seed=None, distant_short=False, initial_weights=None):
    import torch
    from torch.nn import functional as F

    torch.set_num_threads(threads)
    seed = SEEDS[layout] if seed is None else seed
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    init = dequantized(reference if initial_weights is None else initial_weights)
    model = torch_state_from_numpy(init, len(reference["classes"]))
    if head_only:
        for module in (model.conv1, model.block1, model.block2):
            module.requires_grad_(False)
    elif command_focus and not distant_short:
        for module in (model.conv1, model.block1):
            module.requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.00052 if distant_short else 0.00072,
                                  weight_decay=0.002)
    raw_layers = (model.conv1, model.block1.dw, model.block1.pw, model.block2.dw, model.block2.pw)
    layers = tuple(zip(("conv1", "dw1", "pw1", "dw2", "pw2"), raw_layers, strict=True))
    fc_scale = reference["fc_scale"]
    fc_weight = torch.from_numpy(reference["fc_weight_scale"].astype(np.float32))[:, None]
    scales = {name: torch.from_numpy(reference[name + "_weight_scale"].astype(np.float32))[:, None, None]
              for name, _ in layers}
    rule = profile["trigger"]
    event = event_function(profile)

    def clip_round(value, minimum, maximum):
        fixed = (value + 0.5).floor().clamp(minimum, maximum)
        return value + (fixed - value).detach()

    def forward(x):
        count, history = x.shape[:2]
        value = x.reshape(-1, 32, 16).transpose(1, 2).float() * reference["input_scale"]
        for name, layer in layers:
            scale = scales[name]
            weight = clip_round(layer.weight / scale, -127, 127) * scale
            value = F.conv1d(value, weight, layer.bias, padding=layer.padding, groups=layer.groups)
            activation = reference[name + "_scale"]
            value = clip_round(value / activation, 0, 127) * activation
        pooled = model.pool_features(value)
        scale = reference["pw2_scale"]
        pooled = clip_round(pooled / scale, 0, 127) * scale
        weight = clip_round(model.fc.weight / fc_weight, -127, 127) * fc_weight
        output = F.linear(pooled, weight, model.fc.bias)
        return clip_round(output / fc_scale, -128, 127).reshape(count, history, -1)

    natural = data["meeting"]
    known = data["command"]
    pos, neg = (np.flatnonzero(natural["label"] == label) for label in (True, False))
    other = torch.arange(len(reference["classes"])) != TARGET_CLASS
    with torch.no_grad():
        reference_events = event(torch.from_numpy(known["teacher"]).float()).numpy()
    distance = np.minimum(abs(reference_events - rule["weak_margin"]),
                          abs(reference_events - rule["strong_margin"]))
    hard_commands = np.argsort(distance)[:min(5500, len(distance))]
    for epoch in range(1, epochs + 1):
        running = []
        order = rng.permutation(neg)
        for i in range(0, len(order), 120):
            background = order[i:i+120]
            natural_ids = np.r_[rng.choice(pos, 64 if distant_short else 48), background]
            if command_focus:
                command_ids = np.r_[rng.choice(hard_commands, 100, replace=False),
                                    rng.choice(len(known["x"]), 44, replace=False)]
            else:
                command_ids = rng.choice(len(known["x"]), 144, replace=False)
            sampled = np.concatenate((known["x"][command_ids], natural["x"][natural_ids]))
            logits = forward(torch.from_numpy(sampled))
            command, meeting = logits[:len(command_ids)], logits[len(command_ids):]
            anchor = torch.from_numpy(known["teacher"][command_ids]).float()
            teacher_meeting = torch.from_numpy(natural["teacher"][natural_ids]).float()
            target = torch.from_numpy(natural["label"][natural_ids])
            weight = torch.from_numpy(natural["weight"][natural_ids])
            rivals = meeting[:, -1, other].max(dim=1)[0]
            delta = meeting[:, -1, TARGET_CLASS] - rivals
            trigger = event(meeting)
            acoustic = torch.where(target, F.softplus((6 - delta) / 5), F.softplus((delta + 4) / 5))
            temporal = torch.where(target,
                                   F.softplus((rule["strong_margin"] + 4 - trigger) / 11),
                                   F.softplus((trigger - rule["weak_margin"] + 16) / 11))
            keep_clips = F.smooth_l1_loss(command / 4, anchor / 4)
            drift = event(command) - torch.from_numpy(reference_events[command_ids])
            divisor = 7 if command_focus else 11
            keep_events = F.smooth_l1_loss(drift / divisor, torch.zeros_like(drift))
            balanced = lambda loss: .5 * ((loss[target] * weight[target]).mean()
                                         + (loss[~target] * weight[~target]).mean())
            temporal_weight = 1.15 if distant_short else 0.88
            loss = (2.7 * keep_clips + 2.8 * keep_events + balanced(acoustic)
                    + temporal_weight * balanced(temporal)
                    + .16 * F.smooth_l1_loss(meeting[..., other] / 6, teacher_meeting[..., other] / 6))
            if distant_short:
                paired = torch.from_numpy(natural["pair"][natural_ids])
                aligned = (teacher_meeting[:, -1, TARGET_CLASS] - meeting[:, -1, TARGET_CLASS]) / 6
                loss += .6 * (F.smooth_l1_loss(aligned, torch.zeros_like(aligned), reduction="none")
                               * paired).mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 6)
            optimizer.step()
            running.append(float(loss.detach()))
        print(layout, "epoch", epoch, "loss", round(float(np.mean(running)), 5), flush=True)
        if epoch in {1, 2, 4, epochs}:
            yield epoch, state_from_torch(model), init


def score_set(data, weights, profile, reference=False):
    scored = ((row, ends, teacher if reference else integer_logits(x, weights))
              for row, ends, x, teacher in data)
    return score_rows(scored, profile)


def score_rows(data, profile):
    command, meeting = [], []
    for row, ends, logits in data:
        events = events_at(ends.tolist(), current_score(logits, profile), profile["trigger"])
        if "targets" in row:
            meeting.append({**score_recording(row, ends, events), "room": row["room"]})
        else:
            command.append({**score_triggers(row, events), "replay": row["replay"]})
    return {"meeting": meeting, "command": command}


def mixed_hits(row):
    return sum(group["hits"] for kind, group in row["target_groups"].items() if kind.startswith("mixed/"))


def command_changes(reference, candidate):
    return [[new["target_hits"]-old["target_hits"], mixed_hits(new)-mixed_hits(old),
             new["negative_triggers"]-old["negative_triggers"],
             new["mixed_unmatched_triggers"]-old["mixed_unmatched_triggers"]]
            for old, new in zip(reference, candidate, strict=True)]


def ranking(reference, candidate, distant_short=False):
    command = command_changes(reference["command"], candidate["command"])
    rooms = sorted({row["room"] for row in reference["meeting"]})
    gains = [sum(new["hits"]-old["hits"]
                 for old, new in zip(reference["meeting"], candidate["meeting"], strict=True)
                 if old["room"] == room) for room in rooms]
    same_recordings = list(zip(reference["meeting"], candidate["meeting"], strict=True))
    false_by_room = {room: sum(new["false_triggers"]-old["false_triggers"]
                               for old, new in same_recordings if old["room"] == room) for room in rooms}
    false = sum(false_by_room.values())
    penalty = sum(2*max(c, 0) + 5*max(d, 0) + max(-a, 0) + 2*max(-b, 0)
                  for a, b, c, d in command)
    if distant_short:
        idiap = [(old, new) for old, new in same_recordings
                 if old["room"] == "Idiap" and old["microphone"].startswith("Array")]
        idiap_far = sum(new["hits"]-old["hits"] for old, new in idiap)
        idiap_short = sum(int(new["trigger_ms"] is not None)-int(old["trigger_ms"] is not None)
                          for before, after in idiap
                          for old, new in zip(before["words"], after["words"], strict=True)
                          if old["end_ms"]-old["start_ms"] <= SHORT_MS)
        excess_false = sum(max(0, delta) for delta in false_by_room.values())
        return (-penalty, -excess_false, idiap_far, idiap_short,
                sum(delta > 0 for delta in gains), sum(gains), -false), dict(
                    rooms=dict(zip(rooms, gains)), command=command,
                    room_false_delta=false_by_room, idiap_far_delta=idiap_far, idiap_short_delta=idiap_short)
    return (-penalty, sum(delta > 0 for delta in gains), -sum(delta < 0 for delta in gains),
            sum(gains), -false), dict(rooms=dict(zip(rooms, gains)), command=command,
                                      meeting_false_delta=false)


def fit(args, reference, features, labels, profile):
    layout = args.layout
    dataset = load_set(args, "train", layout, reference)
    previous = load_quant_bundle(args.mine_with)[0] if args.mine_with else None
    initial = load_quant_bundle(args.start_from)[0] if args.start_from else None
    example, statistics = train_examples(dataset, profile, previous, args.distant_short)
    del dataset
    if args.distant_short:
        add_short_examples(args, reference, example)
    validation = load_set(args, "development", layout, reference)
    baseline = score_set(validation, reference, profile, reference=True)
    write_data(args.out / "development_current.json", baseline)
    write_data(args.out / "training_rows.json", statistics)
    print(layout, len(example["meeting"]["x"]), int(example["meeting"]["label"].sum()),
          len(example["command"]["x"]), "command windows", flush=True)
    samples = np.concatenate([example[key]["x"][::47, -1] for key in ("command", "meeting")])
    summaries, best = [], None
    for epoch, state, start in acoustic_fit(example, reference, profile, layout, args.epochs,
                                            args.threads, args.head_only, args.command_focus,
                                            args.seed, args.distant_short, initial):
        blends = (0.125, 0.25, 0.4, 0.6, 1.0) if args.command_focus or args.distant_short else (
            (0.25, 0.5, 1.0) if layout == "original" else (1.0,))
        for mix in blends:
            blended = {key: start[key] + mix * (value-start[key]) for key, value in state.items()}
            integer = quantize_state(blended, samples, scale_reference=reference)
            results = score_set(validation, integer, profile)
            rank, summary = ranking(baseline, results, args.distant_short)
            summary.update(epoch=epoch, mix=mix, rank=rank)
            summaries.append(summary)
            print(layout, epoch, mix, summary, flush=True)
            if best is None or rank > best:
                best = rank
                bundle = args.out / "candidate"
                write_quant_bundle(bundle, integer, features, labels, "meeting-trained-depthwise-acoustic")
                write_data(bundle / "trigger_profile.json", {**profile, "standard_mel": LAYOUTS[layout]})
                write_data(bundle / "development.json", results)
                write_data(bundle / "selection.json", summary)
                import torch
                model = torch_state_from_numpy(blended, len(reference["classes"]))
                torch.save(model.state_dict(), bundle / "model.pt")
    write_data(args.out / "development_choices.json", summaries)


def local_features(x, q, source="pw2"):
    return np.concatenate([phase_input(forward_int8(x[i:i+320], q)[1][source])
                           for i in range(0, len(x), 320)])


def local_fit(args, reference, profile):
    import torch
    from torch import nn
    from torch.nn import functional as F

    torch.set_num_threads(args.threads)
    seed = 20261284 if args.seed is None else args.seed
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dataset = load_set(args, "train", "original", reference)
    previous = load_quant_bundle(args.mine_with)[0] if args.mine_with else None
    example, statistics = train_examples(dataset, profile, previous, args.distant_short)
    del dataset
    if args.distant_short:
        add_short_examples(args, reference, example)
    validate = load_set(args, "development", "original", reference)
    baseline = score_set(validate, reference, profile, reference=True)
    source = "pw1" if args.distant_short else "pw2"
    minimum, maximum = (-32, 40) if args.distant_short else (-12, 16)
    dev = [(row, ends, teacher, local_features(x, reference, source)) for row, ends, x, teacher in validate]
    del validate
    write_data(args.out / "training_rows.json", statistics)
    write_data(args.out / "development_current.json", baseline)
    for row in example.values():
        x = row.pop("x")
        phase = local_features(x.reshape(-1, 32, 16), reference, source)
        row["phase"] = phase.reshape(*x.shape[:2], *phase.shape[1:])
    filters = 8
    pool_shift = 7
    projection = nn.Linear(48, filters)
    readout = nn.Linear(filters * 2, 1)
    nn.init.zeros_(readout.weight)
    nn.init.zeros_(readout.bias)
    optimizer = torch.optim.AdamW([*projection.parameters(), *readout.parameters()], lr=.0025, weight_decay=.001)
    event = event_function(profile)
    trigger = profile["trigger"]
    command, natural = (example[name] for name in ("command", "meeting"))
    with torch.no_grad():
        initial_command_events = event(torch.from_numpy(command["teacher"]).float()).numpy()
    edge = np.minimum(abs(initial_command_events-trigger["weak_margin"]),
                      abs(initial_command_events-trigger["strong_margin"]))
    hard = np.argsort(edge)[:min(4500, len(edge))]
    pos, neg = (np.flatnonzero(natural["label"] == label) for label in (True, False))
    target_position = F.one_hot(torch.tensor(TARGET_CLASS), num_classes=len(reference["classes"])).float()

    def quantize(value, low, high):
        fixed = (value + .5).floor().clamp(low, high)
        return value + (fixed - value).detach()

    def project(phase):
        weight = quantize(projection.weight * 32, -127, 127)
        bias = quantize(projection.bias * (1 << pool_shift), -65536, 65535)
        response = F.linear(phase.float(), weight, bias)
        pooled = response.reshape(*response.shape[:2], 2, 4, filters).amax(3).flatten(-2)
        rounded = pooled / (1 << pool_shift)
        rounded = rounded + (rounded.floor().clamp(0, 127)-rounded).detach()
        correction = F.linear(rounded, quantize(readout.weight * 256, -32767, 32767),
                              quantize(readout.bias * 256, -65536, 65535)).squeeze(-1) / 256
        return correction + (correction.floor().clamp(minimum, maximum) - correction).detach()

    best, summaries = None, []
    for epoch in range(1, args.epochs+1):
        order = rng.permutation(neg)
        losses = []
        for i in range(0, len(order), 136):
            chosen = np.r_[rng.choice(pos, 48), order[i:i+136]]
            ids = np.r_[rng.choice(hard, 92, replace=False), rng.choice(len(edge), 52, replace=False)]
            phase = np.concatenate((command["phase"][ids], natural["phase"][chosen]))
            raw = np.concatenate((command["teacher"][ids], natural["teacher"][chosen]))
            shift = project(torch.from_numpy(phase))
            logits = (torch.from_numpy(raw).float() + shift[..., None] * target_position).clamp(-128, 127)
            activity = event(logits)
            score = activity[len(ids):]
            change = shift[len(ids):, -1]
            y = torch.from_numpy(natural["label"][chosen])
            weight = torch.from_numpy(natural["weight"][chosen]).float()
            target_loss = F.softplus((trigger["strong_margin"] + 4 - score[y]) / 11)
            wrong_loss = F.softplus((score[~y] - trigger["weak_margin"] + 14) / 11)
            anchor = torch.from_numpy(initial_command_events[ids])
            restore = F.smooth_l1_loss((activity[:len(ids)]-anchor)/6, torch.zeros_like(anchor))
            score_loss = (target_loss * weight[y]).mean() + (wrong_loss * weight[~y]).mean()
            loss = (1.15 if args.distant_short else .6) * score_loss + 3.5 * restore
            loss += .45 * (shift[:len(ids)]/5).square().mean() + .008 * change.abs().mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([*projection.parameters(), *readout.parameters()], 8)
            optimizer.step()
            losses.append(float(loss.detach()))
        print("phonetic-local", epoch, "loss", round(float(np.mean(losses)), 5), flush=True)
        if epoch not in {1, 2, 4, args.epochs}:
            continue
        fixed_w = np.clip(round_half_away(projection.weight.detach().numpy()*32), -127, 127).astype(np.int32)
        fixed_b = round_half_away(projection.bias.detach().numpy()*(1 << pool_shift)).astype(np.int32)
        fixed_o = readout.weight.detach().numpy().ravel()*256
        fixed_offset = float(readout.bias.detach()[0])*256
        pooled = []
        for row, ends, teacher, phase in dev:
            scores = phase.astype(np.int32) @ fixed_w.T + fixed_b
            bands = np.maximum(scores.reshape(-1, 2, 4, filters).max(axis=2), 0).reshape(-1, filters*2)
            pooled.append((row, ends, teacher, np.clip(bands >> pool_shift, 0, 127)))
        for mix in (0.25, 0.5, 0.75, 1.0):
            output = round_half_away(fixed_o * mix).astype(np.int32)
            offset = int(round(float(fixed_offset*mix)))
            branch = dict(source=source, phase_taps=list(PHASE_TAPS), weights=fixed_w.reshape(filters, 3, 16).tolist(),
                          bias=fixed_b.tolist(), readout=np.r_[output, np.zeros(12, dtype=np.int32)].tolist(),
                          pool_shift=pool_shift, offset=offset, residual_shift=0, residual_centre=0,
                          residual_range=[minimum, maximum])
            rows = [(row, ends, adjust_temporal_yes(teacher, (bands @ output + offset) >> 8, branch, TARGET_CLASS))
                    for row, ends, teacher, bands in pooled]
            results = score_rows(rows, profile)
            rank, summary = ranking(baseline, results, args.distant_short)
            summary.update(epoch=epoch, mix=mix, rank=rank)
            summaries.append(summary)
            print("phonetic-local", epoch, mix, summary, flush=True)
            if best is None or rank > best:
                best = rank
                bundle = args.out / "candidate"
                bundle.mkdir(exist_ok=True)
                copyfile(args.bundle / "quantized.npz", bundle / "quantized.npz")
                metadata = json.loads((args.bundle / "quant.json").read_text(encoding="utf-8"))
                metadata["weights"] = "meeting-trained-local-phonetic-detector"
                write_data(bundle / "quant.json", metadata)
                write_data(bundle / "trigger_profile.json", profile)
                write_data(bundle / "temporal_yes.json", branch)
                write_data(bundle / "development.json", results)
                write_data(bundle / "selection.json", summary)
    write_data(args.out / "development_choices.json", summaries)


def score_board(args):
    for index, (row, wav, stem) in enumerate(recordings(args, "test", groups(args)), 1):
        if "targets" not in row:
            continue
        path = args.capture.with_name(f"{args.capture.stem}_{index}{args.capture.suffix}")
        raw = path.read_text(encoding="utf-8-sig")
        if "KWS_TRIGGER_DEVICE=epv32" not in raw or "EPV32_PYNQ_OK" not in raw:
            raise ValueError(f"No completed EPV32 trigger replay for {stem}")
        hop = int(re.search(r"^KWS_HOP_MS=(\d+)$", raw, re.M)[1])
        windows = captured_windows(raw)
        ends = [int(window[1]) for window in windows]
        with open_pcm_wav(wav) as file:
            duration = (file.getnframes() * SAMPLE_RATE + file.getframerate()-1) // file.getframerate()
        if ends != list(range(1000, duration * 1000 // SAMPLE_RATE + 1, hop)):
            raise ValueError(f"Incomplete windows for {stem}")
        fired = [int(row[1]) for row in windows if int(row[5])]
        result = score_recording(row, np.asarray(ends), fired)
        result.update(room=row["room"], windows=len(windows), scores=12*len(windows))
        write_data(args.out / (stem+".json"), result)
        print(stem, result["hits"], result["targets"], result["false_triggers"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "fit", "local-fit", "evaluate", "score-board", "groups"))
    for option in ("ami", "icsi", "cache", "bundle", "out", "capture", "meeting-plan", "mine-with", "start-from"):
        parser.add_argument("--" + option, type=Path)
    for option in ("audio", "command-train", "command-dev", "command-test", "candidates"):
        parser.add_argument("--" + option, nargs="+", default=[], type=Path)
    parser.add_argument("--layout", choices=LAYOUTS, default="original")
    parser.add_argument("--split", choices=AMI, nargs="+", default=["train", "development"])
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--head-only", action="store_true")
    parser.add_argument("--command-focus", action="store_true", help="rehearse command windows close to the existing trigger")
    parser.add_argument("--distant-short", action="store_true", help="train on shifted short words and distant false triggers")
    parser.add_argument("--paired-distill", action="store_true", help="align distant targets with the same words recorded on headsets")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "groups":
        write_data(args.out / "meeting_groups.json", groups(args))
        return
    if args.stage == "score-board":
        score_board(args)
        return
    args.cache.mkdir(parents=True, exist_ok=True)
    if args.stage == "prepare":
        metadata = groups(args)
        work = [(wav, name) for split in args.split for _, wav, name in recordings(args, split, metadata)]
        with ThreadPoolExecutor(max_workers=args.threads) as pool:
            list(pool.map(lambda row: cache_features(args, *row, args.layout), work))
        return
    reference, features, labels = load_quant_bundle(args.bundle)
    profile = json.loads((args.bundle / "trigger_profile.json").read_text())
    if args.stage == "fit":
        fit(args, reference, features, labels, profile)
        return
    if args.stage == "local-fit":
        local_fit(args, reference, profile)
        return
    cached = {}
    for candidate in (None, *args.candidates):
        candidate_profile = json.loads((candidate / "trigger_profile.json").read_text()) if candidate else profile
        if candidate_profile["trigger"] != profile["trigger"]:
            raise ValueError("Acoustic comparison needs the original trigger")
        active_layout = candidate_profile.get("standard_mel", False)
        layout = next(key for key, value in LAYOUTS.items() if active_layout == value)
        if layout not in cached:
            cached[layout] = load_set(args, "test", layout, reference)
        weights, name = reference, "reference"
        if candidate:
            weights = load_quant_bundle(candidate)[0]
            name = candidate.parent.name if candidate.name == "candidate" else candidate.name
        write_data(args.out / f"{name}.json", score_set(cached[layout], weights, profile, reference=candidate is None))


if __name__ == "__main__":
    main()
