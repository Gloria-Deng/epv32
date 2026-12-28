"""Compact time-ordered band features for a causal word-ending classifier."""

from pathlib import Path
from functools import lru_cache
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))
from kws_data import SAMPLE_RATE, read_wav_pcm16, round_half_away


STEP_MS = 10
FRAME = SAMPLE_RATE // 40
STEP = SAMPLE_RATE * STEP_MS // 1000
DURATIONS = (240, 360, 520)
BANDS = 16
PHASES = 4
SIZE = BANDS * PHASES


@lru_cache(maxsize=1)
def band_tables():
    bins = np.fft.rfftfreq(512, 1 / SAMPLE_RATE)
    edges = np.geomspace(115, 7750, BANDS + 2)
    left, middle, right = edges[:-2], edges[1:-1], edges[2:]
    triangles = np.maximum(0, np.minimum((bins[:, None] - left) / (middle - left),
                                         (right - bins[:, None]) / (right - middle)))
    triangles /= triangles.sum(axis=0)
    return np.hanning(FRAME + 1)[:-1], triangles


def frame_powers(frames):
    window, triangles = band_tables()
    spectrum = np.abs(np.fft.rfft(frames * window, n=512)) ** 2
    return (spectrum @ triangles).astype(np.float32)


def powers(pcm):
    """Return summed power by band for each frame ending on the 10 ms grid."""
    padded = np.pad(pcm, (FRAME - STEP, 0))
    frames = np.lib.stride_tricks.sliding_window_view(padded, FRAME)[::STEP]
    chunks = []
    for start in range(0, len(frames), 2048):
        chunks.append(frame_powers(frames[start:start + 2048]))
    output = np.zeros((1 + len(frames), BANDS), dtype=np.float32)
    if chunks:
        output[1:] = np.concatenate(chunks)
    return output


def receptive_fields(table, ends, durations=DURATIONS):
    """Keep four phase means and express their bands relative to the whole region."""
    floor = 1e-7
    integral = np.vstack((np.zeros((1, BANDS)), np.cumsum(table, axis=0, dtype=np.float64)))
    end = ends // STEP_MS + 1
    outputs = []
    for duration in durations:
        boundaries = np.maximum(0, end[:, None] - np.arange(PHASES, -1, -1) * (duration // STEP_MS // PHASES))
        blocks = (integral[boundaries[:, 1:]] - integral[boundaries[:, :-1]])
        blocks /= np.diff(boundaries, axis=1)[..., None]
        log = 10 * np.log10(blocks + floor)
        center = log.mean(axis=(1, 2), keepdims=True)
        outputs.append(np.clip(round_half_away(2 * (log - center)), -127, 127).astype(np.int8).reshape(-1, SIZE))
    return np.stack(outputs, axis=1)


def load_powers(wav, cache):
    name = wav.parent.name + "-continuous" if wav.stem == "continuous" else wav.stem
    saved = cache / (name + ".npy")
    if not saved.is_file():
        np.save(saved, powers(read_wav_pcm16(wav)))
    return np.load(saved)
