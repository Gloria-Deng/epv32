"""Run overlapping keyword windows on an already opened PYNQ session."""

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import base64
from collections import deque
import json
from pathlib import Path
import re
import time

import numpy as np

from kws_data import CLASSES, CLIP_SAMPLES, SAMPLE_RATE, TARGET_CLASS, features_from_pcm, open_pcm_wav, wav_pcm_blocks

DEFAULT_HOP_MS = 250


def score_features(scores):
    target = scores[TARGET_CLASS]
    rivals = sorted(scores[:TARGET_CLASS] + scores[TARGET_CLASS + 1:])
    return (*scores, target - rivals[-1], target - rivals[-2])


def network_score(features, weights, bias, output, output_bias):
    hidden = np.maximum((features @ weights + bias) // 64, 0)
    return (hidden @ output + output_bias) // 64


class KeywordTrigger:
    def __init__(self, weak_margin=None, strong_margin=None, confirm_windows=2, rearm_windows=2,
                 average_windows=1, minimum_score=None, holdoff_windows=0, score_weights=None, score_bias=0,
                 score_network=None, confirmation_span=None):
        self.weak_margin = weak_margin
        self.strong_margin = strong_margin
        self.confirm_windows = confirm_windows
        self.confirmation_history = deque(maxlen=confirmation_span) if confirmation_span is not None else None
        self.rearm_windows = rearm_windows
        self.minimum_score = minimum_score
        self.holdoff_windows = holdoff_windows
        self.cooldown = 0
        self.score_weights = score_weights
        self.score_bias = score_bias
        self.score_network = None
        history = len(score_weights) if score_weights else 0
        if score_network is not None:
            self.score_network = tuple(np.asarray(score_network[name], dtype=np.int32)
                                       for name in ("weights", "bias", "output", "output_bias"))
            history = score_network["history"]
        self.score_history = deque(maxlen=history) if history else None
        self.margins = deque(maxlen=average_windows)
        self.positives = 0
        self.confirmations = 0
        self.negatives = 0
        self.active = False

    def update(self, scores):
        competitor = max(scores[:TARGET_CLASS] + scores[TARGET_CLASS + 1:])
        margin = scores[TARGET_CLASS] - competitor
        if self.score_history is not None:
            features = score_features(scores)
            if not self.score_history:
                self.score_history.extend([features] * self.score_history.maxlen)
            else:
                self.score_history.append(features)
            if self.score_network is not None:
                context = np.asarray(self.score_history, dtype=np.int32).ravel()
                margin = int(network_score(context, *self.score_network))
            else:
                margin = (self.score_bias + sum(weight * value
                          for row, weights in zip(self.score_history, self.score_weights, strict=True)
                          for weight, value in zip(weights, row, strict=True))) // 64
        self.margins.append(margin)
        if self.weak_margin is None:
            positive = scores.index(max(scores)) == TARGET_CLASS
        else:
            positive = (len(self.margins) == self.margins.maxlen
                        and sum(self.margins) >= self.weak_margin * len(self.margins))
        strong = self.strong_margin is not None and margin >= self.strong_margin
        if self.minimum_score is not None and scores[TARGET_CLASS] < self.minimum_score:
            positive = strong = False
        self.positives = self.positives + 1 if positive else 0
        if self.confirmation_history is not None:
            self.confirmation_history.append(positive)
            self.confirmations = sum(self.confirmation_history) if positive else 0
        else:
            self.confirmations = self.positives
        self.negatives = self.negatives + 1 if not positive else 0
        if self.negatives >= self.rearm_windows:
            self.active = False
        self.cooldown = max(0, self.cooldown - 1)
        if not self.active and not self.cooldown and (strong or self.confirmations >= self.confirm_windows):
            self.active = True
            self.cooldown = self.holdoff_windows
            return True
        return False


def pcm_windows(wav_path, hop_ms=DEFAULT_HOP_MS, input_ms=1000):
    if not 0 < hop_ms <= 1000 or not 0 < input_ms <= 1000:
        raise ValueError("Continuous audio window and step must be between 1 and 1000 ms")
    hop = SAMPLE_RATE * hop_ms // 1000
    input_samples = SAMPLE_RATE * input_ms // 1000
    if wav_path:
        end = CLIP_SAMPLES
        pending = np.empty(0, dtype=np.float64)
        with open_pcm_wav(wav_path) as audio:
            for block in wav_pcm_blocks(audio):
                pending = np.concatenate((pending, block)) if pending.size else block
                start = 0
                while start + CLIP_SAMPLES <= len(pending):
                    stop = start + CLIP_SAMPLES
                    yield end, pending[stop - input_samples:stop]
                    start += hop
                    end += hop
                pending = pending[start:]
        if end == CLIP_SAMPLES:
            raise ValueError("Continuous WAV playback needs at least one second of audio")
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
        yield end, window[-input_samples:]
        while True:
            audio, overflow = mic.read(hop)
            if overflow:
                raise RuntimeError("Microphone lost audio during keyword inference")
            window[:-hop] = window[hop:]
            window[-hop:] = audio[:, 0]
            end += hop
            yield end, window[-input_samples:]


def stream_keywords(input_pipe, output_pipe, wav_path=None, profile=None):
    windows = triggers = 0
    source = None
    response = re.compile(r"^KWS_STREAM step=(\d+) cycles=(\d+) top1=(\d+) scores=([\d -]+)$")
    try:
        preset = json.loads(Path(profile).read_text(encoding="utf-8")) if profile else {}
        hop_ms = preset.get("hop_ms", DEFAULT_HOP_MS)
        input_ms = preset.get("input_ms", 1000)
        noise_reduction = preset.get("noise_reduction", False)
        standard_mel = preset.get("standard_mel", False)
        trigger = KeywordTrigger(**preset.get("trigger", {}))
        source = pcm_windows(wav_path, hop_ms, input_ms)
        for line in output_pipe:
            print(line.rstrip(), flush=True)
            if line.rstrip() == "KWS_STREAM_READY":
                break
        else:
            raise RuntimeError("PYNQ did not start keyword streaming")
        input_pipe.write("KWS_BEGIN\n")
        input_pipe.flush()
        print(f"KWS_HOP_MS={hop_ms}", flush=True)
        if input_ms != 1000:
            print(f"KWS_INPUT_MS={input_ms}", flush=True)
        if noise_reduction:
            print("KWS_NOISE_REDUCTION=1", flush=True)
        if standard_mel:
            print("KWS_STANDARD_MEL=1", flush=True)
        for index, (end, pcm) in enumerate(source):
            started = time.perf_counter_ns()
            features = features_from_pcm(pcm, noise_reduction, standard_mel=standard_mel).tobytes(order="C")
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
