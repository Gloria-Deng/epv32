"""Integer features of the upper-band change near a spoken word's ending."""

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
from functools import lru_cache
from math import gcd
import json
from pathlib import Path

import numpy as np

from kws_data import CLIP_SAMPLES, FRAME_HOP, FRAME_LEN, SAMPLE_RATE, TARGET_CLASS, round_half_away
from kws_temporal import PHASE_CENTRES


FFT_SIZE = 512
WINDOW_MS = 1000
ENDING = "ending"
GLIDE = "glide"
FRICATION = "frication"
FRICATION_FAST = "frication_fast"
LANDMARK = "landmark"
SUFFIX_WAV_BATCH = 8


@lru_cache(maxsize=4)
def bands(layout=ENDING):
    hz = np.fft.rfftfreq(FFT_SIZE, 1 / SAMPLE_RATE)
    limits = ((200, 2200), (2800, 7500)) if layout == ENDING else (
        (200, 1300), (1300, 2800), (2800, 4500), (4500, 7500))
    if layout in (FRICATION, FRICATION_FAST, LANDMARK):
        limits = ((200, 1100), (1100, 2800), (3200, 5300), (5300, 7500))
    return tuple((hz >= start) & (hz < stop) for start, stop in limits), np.hanning(FRAME_LEN)


def band_levels(frames, layout=ENDING):
    masks, window = bands(layout)
    powers = np.abs(np.fft.rfft(frames * (32768 * window), FFT_SIZE)) ** 2
    return np.log10(1 + np.stack([powers[:, mask].sum(1) for mask in masks], axis=1)) * 10


@lru_cache(maxsize=4)
def positions(layout):
    offsets = (-3, -2, -1, 0, 2, 3, 4) if layout == ENDING else (-7, -6, -4, -3, -1, 0, 2, 3, 4)
    if layout == FRICATION:
        offsets = tuple(range(-4, 5))
    elif layout == LANDMARK:
        centres = np.arange(36, 65, 4)
        return (centres[:, None] + np.arange(-8, 2)) * (FRAME_HOP // 2)
    elif layout == FRICATION_FAST:
        centres = np.arange(35, 57, 3)
        return (centres[:, None] + np.arange(-4, 5)) * (FRAME_HOP // 2)
    return (np.asarray(PHASE_CENTRES)[:, None] + offsets) * FRAME_HOP


def timed_levels(pcm, ends, layout=ENDING):
    start = (np.asarray(ends, dtype=np.int64) - WINDOW_MS) * SAMPLE_RATE // 1000
    wanted = start[:, None, None] + positions(layout)
    unique, inverse = np.unique(wanted, return_inverse=True)
    frames = np.lib.stride_tricks.sliding_window_view(pcm, FRAME_LEN)
    blocks = np.array_split(unique, (len(unique) + 1023) // 1024)
    levels = np.concatenate([band_levels(frames[part], layout) for part in blocks])
    return describe(levels[inverse].reshape(*wanted.shape, levels.shape[-1]), layout)


def descriptors(levels):
    low, high = levels[..., 0], levels[..., 1]
    ratio = high - low
    early_ratio = np.mean(ratio[..., :4], axis=-1)
    late_ratio = np.max(ratio[..., 4:], axis=-1)
    early_high = np.mean(high[..., :4], axis=-1)
    late_high = np.max(high[..., 4:], axis=-1)
    late_low = np.mean(low[..., 4:], axis=-1)
    return np.stack((late_ratio - early_ratio, late_high - early_high, late_ratio, late_high - late_low), axis=-1)


def glide_descriptors(levels):
    low, mid, high, upper = np.moveaxis(levels, -1, 0)
    vowel = mid - low
    consonant = np.maximum(high, upper) - np.maximum(low, mid)
    early_vowel = vowel[..., :2].mean(axis=-1)
    middle_vowel = vowel[..., 2:6].mean(axis=-1)
    middle_noise = consonant[..., 2:6].mean(axis=-1)
    end_noise = consonant[..., 6:].max(axis=-1)
    end_shape = (upper[..., 6:] - high[..., 6:]).max(axis=-1)
    return np.stack((middle_vowel - early_vowel, end_noise - middle_noise, end_noise, end_shape), axis=-1)


def frication_descriptors(levels):
    low, mid, high, upper = np.moveaxis(levels, -1, 0)
    vowel = np.maximum(low, mid)
    balance = np.maximum(high, upper) - vowel
    tail = np.minimum(balance[..., 4:-1], balance[..., 5:])
    strongest = tail.argmax(axis=-1)[..., None]
    support = np.take_along_axis(tail, strongest, axis=-1)[..., 0]
    tail_vowel = (vowel[..., 4:-1] + vowel[..., 5:]) / 2
    drop = vowel[..., :3].mean(axis=-1) - np.take_along_axis(tail_vowel, strongest, axis=-1)[..., 0]
    contrast = upper - high
    shape = (contrast[..., 4:-1] + contrast[..., 5:]) / 2
    shape = np.take_along_axis(shape, strongest, axis=-1)[..., 0]
    return np.stack((support - balance[..., :3].mean(axis=-1), support, drop, shape), axis=-1)


def landmark_descriptors(levels):
    low, mid, high, upper = np.moveaxis(levels, -1, 0)
    vowel = np.maximum(low, mid)
    tilt = mid - low
    sibilance = np.maximum(high, upper) - vowel
    early_tilt = tilt[..., :3].mean(axis=-1)
    late_tilt = tilt[..., 4:7].mean(axis=-1)
    early_balance = sibilance[..., 2:6].mean(axis=-1)
    final_balance = np.minimum(sibilance[..., -2], sibilance[..., -1])
    preceding_vowel = vowel[..., 3:7].max(axis=-1)
    final_vowel = vowel[..., -2:].mean(axis=-1)
    return np.stack((early_tilt - late_tilt, final_balance - early_balance,
                     preceding_vowel - final_vowel, final_balance), axis=-1)


def describe(levels, layout):
    descriptor = {ENDING: descriptors, GLIDE: glide_descriptors, FRICATION: frication_descriptors,
                  FRICATION_FAST: frication_descriptors, LANDMARK: landmark_descriptors}[layout]
    values = descriptor(levels)
    return np.clip(round_half_away(values / 2), -127, 127).astype(np.int8)


def suffix_score(features, weights, bias, shift):
    weights = np.asarray(weights)
    values = features.astype(np.int32) @ weights.T + bias
    if weights.ndim == 2:
        values = values.min(axis=-1)
    return values.max(axis=-1) >> shift


@lru_cache(maxsize=4)
def window_frames(layout):
    relative = positions(layout)
    unique, inverse = np.unique(relative, return_inverse=True)
    return unique[:, None] + np.arange(FRAME_LEN), inverse.reshape(relative.shape)


def window_suffix(pcm, layout=ENDING):
    frames, order = window_frames(layout)
    return describe(band_levels(pcm[frames], layout)[order], layout)


class StreamingSuffix:

    def __init__(self, hop_samples, layout=ENDING):
        self.layout = layout
        frame_indices, self._order = window_frames(layout)
        starts = frame_indices[:, 0]
        self._first = int(starts[0])
        self._last = int(starts[-1])
        self._step = int(starts[1] - starts[0])
        self.frames_per_window = len(starts)
        self.fft_frames = 0
        self.band_reductions = 0
        self._repeat = hop_samples * (self._step // gcd(hop_samples, self._step))
        self._overlap = max(0, self.frames_per_window - self._repeat // self._step)
        self.wav_batch_size = 1 if self._overlap else SUFFIX_WAV_BATCH
        self._tails = {}

        masks, window = bands(layout)
        self._window = 32768 * window
        self._bands = []
        for mask in masks:
            bins = np.flatnonzero(mask)
            self._bands.append(slice(bins[0], bins[-1] + 1))
        first_bin = self._bands[0].start
        self._batch_band = slice(first_bin, self._bands[-1].stop)
        self._batch_bands = tuple(slice(band.start - first_bin, band.stop - first_bin)
                                  for band in self._bands)
        self._batch_fft_input = None
        self._frames = np.zeros((self.frames_per_window, FFT_SIZE))

        self._powers = np.empty((self.frames_per_window, FFT_SIZE // 2 + 1), order="F")
        self._levels = np.empty((self.frames_per_window, len(masks)))

    def features(self, end_sample, pcm):
        pcm = np.asarray(pcm)
        if len(pcm) < self._last + FRAME_LEN:
            self._tails.clear()
            return window_suffix(pcm, self.layout)

        start = end_sample - len(pcm)
        phase = start % self._step
        previous = self._tails.get(phase)
        reused = 0
        if previous is not None and start - previous[0] == self._repeat and len(pcm) == previous[1]:
            reused = self._overlap
            self._levels[:reused] = previous[2]

        count = self.frames_per_window - reused
        frames = self._frame_view(pcm, reused)
        np.multiply(frames, self._window, out=self._frames[:count, :FRAME_LEN])
        spectrum = np.fft.rfft(self._frames[:count], n=FFT_SIZE)
        levels = self._levels[reused:]
        for index, band in enumerate(self._bands):
            powers = self._powers[:count, band]
            np.abs(spectrum[:, band], out=powers)
            np.square(powers, out=powers)
            if count == 1:


                levels[0, index] = np.add.accumulate(powers[0])[-1]
            else:
                powers.sum(axis=1, out=levels[:, index])
        levels += 1
        np.log10(levels, out=levels)
        levels *= 10

        if self._overlap:
            self._tails[phase] = (start, len(pcm), self._levels[-self._overlap:].copy())
        self.fft_frames += count
        self.band_reductions += count * len(self._bands)
        return describe(self._levels[self._order], self.layout)

    def _frame_view(self, pcm, skip=0):
        return np.lib.stride_tricks.as_strided(
            pcm[self._first + skip * self._step:],
            shape=(self.frames_per_window - skip, FRAME_LEN),
            strides=(self._step * pcm.strides[0], pcm.strides[0]), writeable=False)

    def batch_features(self, windows):
        if self._overlap or len(windows) == 1 or any(len(pcm) < self._last + FRAME_LEN for _, pcm in windows):
            return [self.features(end, pcm) for end, pcm in windows]
        count = len(windows) * self.frames_per_window
        if self._batch_fft_input is None or len(self._batch_fft_input) < count:
            width = self._batch_band.stop - self._batch_band.start
            self._batch_fft_input = np.zeros((count, FFT_SIZE))
            self._batch_power_rows = np.empty((count, width))
            self._batch_power_bins = np.empty((count, width), order="F")
            self._batch_levels = np.empty((count, len(self._bands)))

        fft_input = self._batch_fft_input[:count]

        frames = fft_input[:, :FRAME_LEN].reshape(len(windows), self.frames_per_window, FRAME_LEN)
        for destination, (_, pcm) in zip(frames, windows):
            np.multiply(self._frame_view(pcm), self._window, out=destination)
        spectrum = np.fft.rfft(fft_input, n=FFT_SIZE)
        rows = self._batch_power_rows[:count]
        np.abs(spectrum[:, self._batch_band], out=rows)
        np.square(rows, out=rows)

        powers = self._batch_power_bins[:count]
        np.copyto(powers, rows)
        levels = self._batch_levels[:count]
        for index, band in enumerate(self._batch_bands):
            powers[:, band].sum(axis=1, out=levels[:, index])
        levels += 1
        np.log10(levels, out=levels)
        levels *= 10

        self.fft_frames += count
        self.band_reductions += count * len(self._bands)
        return describe(levels.reshape(len(windows), self.frames_per_window, len(self._bands))[:, self._order],
                        self.layout)


def apply_suffix(logits, features, model):
    local = suffix_score(features, model["weights"], model["bias"], model["shift"])
    residual = (local - model["residual_centre"]) >> model["residual_shift"]
    if "correction_range" in model:
        residual = np.clip(residual, *model["correction_range"])
    if "margin_range" in model:
        lo, hi = model["margin_range"]
        margin = target_margin(logits)
        residual = np.where((margin >= lo) & (margin <= hi), residual, 0)
    result = logits.copy()
    result[:, TARGET_CLASS] = np.clip(logits[:, TARGET_CLASS].astype(np.int32) + residual, -128, 127)
    return result


def target_margin(logits):
    other = np.delete(logits, TARGET_CLASS, axis=1).max(axis=1)
    return logits[:, TARGET_CLASS].astype(np.int32) - other


def load_suffix(directory):
    path = Path(directory) / "suffix_model.json"
    if not path.is_file():
        return None
    model = json.loads(path.read_text(encoding="utf-8"))
    model["weights"] = np.asarray(model["weights"], dtype=np.int32)
    return model


def export_suffix(model, header):
    weights = np.asarray(model["weights"], dtype=np.int8).reshape(-1, 4)
    packed = [f"0x{int.from_bytes(row.tobytes(), 'little'):08x}u" for row in weights]
    bias = np.asarray(model["bias"]).reshape(-1)
    constants = dict(packed_weights=packed[0], bias=bias[0], shift=model["shift"],
                     centre=model["residual_centre"], residual_shift=model["residual_shift"])
    if len(packed) == 2:
        constants.update(second_weights=packed[1], second_bias=bias[1])
    if "correction_range" in model:
        constants["min_correction"], constants["max_correction"] = model["correction_range"]
    if "margin_range" in model:
        constants["min_margin"], constants["max_margin"] = model["margin_range"]
    lines = [f"#define KWS_SUFFIX_{name.upper()} ({value})" for name, value in constants.items()]
    header.write_text("\n".join(lines) + "\n", encoding="ascii")
