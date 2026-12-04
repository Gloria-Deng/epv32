"""Run overlapping keyword windows on an already opened PYNQ session."""

import base64
import json
from pathlib import Path
import re
import time

import numpy as np

from kws_data import CLASSES, CLIP_SAMPLES, SAMPLE_RATE, TARGET_CLASS, features_from_pcm, read_wav_pcm16

DEFAULT_HOP_MS = 250


class KeywordTrigger:
    def __init__(self, weak_margin=None, strong_margin=None, confirm_windows=2, rearm_windows=2):
        self.weak_margin = weak_margin
        self.strong_margin = strong_margin
        self.confirm_windows = confirm_windows
        self.rearm_windows = rearm_windows
        self.positives = 0
        self.negatives = 0
        self.active = False

    def update(self, scores):
        competitor = max(scores[:TARGET_CLASS] + scores[TARGET_CLASS + 1:])
        margin = scores[TARGET_CLASS] - competitor
        if self.weak_margin is None:
            positive = scores.index(max(scores)) == TARGET_CLASS
        else:
            positive = margin >= self.weak_margin
        strong = self.strong_margin is not None and margin >= self.strong_margin
        self.positives = self.positives + 1 if positive else 0
        self.negatives = self.negatives + 1 if not positive else 0
        if self.negatives >= self.rearm_windows:
            self.active = False
        if not self.active and (strong or self.positives >= self.confirm_windows):
            self.active = True
            return True
        return False


def pcm_windows(wav_path, hop_ms=DEFAULT_HOP_MS):
    hop = SAMPLE_RATE * hop_ms // 1000
    if wav_path:
        pcm = read_wav_pcm16(wav_path)
        if len(pcm) < CLIP_SAMPLES:
            raise ValueError("Continuous WAV playback needs at least one second of audio")
        for end in range(CLIP_SAMPLES, len(pcm) + 1, hop):
            yield end, pcm[end - CLIP_SAMPLES:end]
        return

    try:
        import sounddevice as sd
    except ImportError as exc:
        raise RuntimeError("Install sounddevice to use microphone input.") from exc
    window = np.empty(CLIP_SAMPLES, dtype=np.float32)
    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32") as mic:
        first, overflow = mic.read(CLIP_SAMPLES)
        if overflow:
            raise RuntimeError("Microphone lost audio while filling the first window")
        window[:] = first[:, 0]
        end = CLIP_SAMPLES
        yield end, window
        while True:
            audio, overflow = mic.read(hop)
            if overflow:
                raise RuntimeError("Microphone lost audio during keyword inference")
            window[:-hop] = window[hop:]
            window[-hop:] = audio[:, 0]
            end += hop
            yield end, window


def stream_keywords(input_pipe, output_pipe, wav_path=None, profile=None):
    windows = triggers = 0
    source = None
    response = re.compile(r"^KWS_STREAM step=(\d+) cycles=(\d+) top1=(\d+) scores=([\d -]+)$")
    try:
        preset = json.loads(Path(profile).read_text(encoding="utf-8")) if profile else {}
        hop_ms = preset.get("hop_ms", DEFAULT_HOP_MS)
        trigger = KeywordTrigger(**preset.get("trigger", {}))
        source = pcm_windows(wav_path, hop_ms)
        for line in output_pipe:
            print(line.rstrip(), flush=True)
            if line.rstrip() == "KWS_STREAM_READY":
                break
        else:
            raise RuntimeError("PYNQ did not start keyword streaming")
        input_pipe.write("KWS_BEGIN\n")
        input_pipe.flush()
        print(f"KWS_HOP_MS={hop_ms}", flush=True)
        for index, (end, pcm) in enumerate(source):
            started = time.perf_counter_ns()
            features = features_from_pcm(pcm).tobytes(order="C")
            input_pipe.write(base64.b64encode(features).decode("ascii") + "\n")
            input_pipe.flush()
            reply = response.fullmatch(output_pipe.readline().rstrip())
            if not reply or int(reply[1]) != index:
                raise RuntimeError(f"PYNQ did not return scores for window {index}")
            after_ms = (time.perf_counter_ns() - started) / 1e6
            fired = trigger.update([int(score) for score in reply[4].split()])
            triggers += fired
            windows += 1
            end_ms = end * 1000 // SAMPLE_RATE
            print(f"KWS_WINDOW step={index} end_ms={end_ms} cycles={reply[2]} "
                  f"host_ms={after_ms:.3f} predicted={CLASSES[int(reply[3])]} "
                  f"trigger={int(fired)} scores={reply[4]}", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        if source is not None:
            source.close()
        input_pipe.channel.shutdown_write()
    print(f"KWS_STREAM_SUMMARY windows={windows} triggers={triggers}", flush=True)
