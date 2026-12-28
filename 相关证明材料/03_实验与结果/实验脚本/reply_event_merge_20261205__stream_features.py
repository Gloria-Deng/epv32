"""Read a long WAV in blocks while keeping the endpoint clock and integer scores."""

import numpy as np
import sys

from endpoint_features import (BANDS, FRAME, ROOT, STEP, STEP_MS, frame_powers, receptive_fields)
from kws_data import features_from_pcm, open_pcm_wav, wav_pcm_blocks

sys.path.insert(0, str(ROOT / "02_验证与工具/flow/pynq_z2"))
from kws_stream import pcm_windows


def waveform_bands(wav):
    tail = np.zeros(FRAME - STEP, dtype=np.float64)
    with open_pcm_wav(wav) as audio:
        for block in wav_pcm_blocks(audio):
            signal = np.concatenate((tail, block))
            if len(signal) < FRAME:
                tail = signal
                continue
            frames = np.lib.stride_tricks.sliding_window_view(signal, FRAME)[::STEP]
            yield frame_powers(frames)
            tail = signal[len(frames) * STEP:]


def endpoint_stream(wav, score):
    history = np.zeros((1, BANDS), dtype=np.float32)
    first = 1
    all_times, all_scores = [], []
    energy = [np.zeros(1, dtype=np.float32)]
    for block in waveform_bands(wav):
        last = first + len(block) - 1
        current = np.concatenate((history, block))
        start = max(100, (first + 4) // 5 * 5)
        stops = np.arange(start, last + 1, 5, dtype=np.int64)
        if stops.size:
            beginning = first - len(history)
            local = (stops - beginning) * STEP_MS
            all_scores.append(score(receptive_fields(current, local)))
            all_times.append(stops * STEP_MS)
        energy.append(block.sum(axis=1))
        history = current[-100:]
        first = last + 1
    times = np.concatenate(all_times) if all_times else np.empty(0, dtype=np.int64)
    scores = np.concatenate(all_scores) if all_scores else np.empty(0, dtype=np.int32)
    return times, scores, np.concatenate(energy)


def command_windows(wav, times, hop_ms=50):
    """Read only the selected one-second windows on the requested time grid."""
    if not times.size:
        return
    iterator = iter(times)
    next_request = next(iterator)
    for sample, audio in pcm_windows(wav, hop_ms):
        if sample // 16 != next_request:
            continue
        yield sample, audio
        next_request = next(iterator, None)
        if next_request is None:
            return
    raise ValueError("The source recording did not reach the last requested time")


def command_stream(wav, grid, proposals, model):
    """Compute the published classifier at regular windows and proposed endpoints."""
    from kws_model import forward_int8

    results, block = [], []
    for _, audio in command_windows(wav, np.union1d(grid, proposals)):
        block.append(features_from_pcm(audio, True))
        if len(block) == 128:
            results.append(forward_int8(np.stack(block), model, want_layers=False)[0])
            block.clear()
    if block:
        results.append(forward_int8(np.stack(block), model, want_layers=False)[0])
    return np.concatenate(results) if results else np.empty((0, len(model["classes"])), dtype=np.int8)
