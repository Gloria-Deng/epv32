"""Time the four suffix feature stages on the first 512 WAV windows."""

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import fft

repo = Path(__file__).resolve().parents[3]
sys.path.extend((str(repo / "tools"), str(repo / "02_验证与工具/flow/pynq_z2")))
from kws_stream import pcm_windows
from kws_suffix import FRICATION_FAST, StreamingSuffix, bands, describe, window_frames


def main(wav, batch_size=8):
    masks, hann = bands(FRICATION_FAST)
    frames, order = window_frames(FRICATION_FAST)
    window = 32768 * hann
    values = np.zeros((4, 4))
    unequal_spectra = np.zeros(4, dtype=np.int64)
    unequal_bytes = np.zeros(4, dtype=np.int64)
    seen = 0
    worst = np.zeros(4)
    stream = StreamingSuffix(4000, FRICATION_FAST)
    source = islice(pcm_windows(wav), 512)
    pool = ThreadPoolExecutor(max_workers=1)

    def split_numpy(x, n):
        mid = len(x) // 2
        first = pool.submit(np.fft.rfft, x[:mid], n)
        second = np.fft.rfft(x[mid:], n)
        return np.concatenate((first.result(), second))

    methods = (np.fft.rfft, lambda x, n: fft.rfft(x, n, workers=1),
               lambda x, n: fft.rfft(x, n, workers=2), split_numpy)
    for method in methods:
        method(np.zeros((batch_size * len(frames), 400)), 512)
    while rows := list(islice(source, batch_size)):
        outputs = [None] * len(methods)
        for index in (range(4) if seen // batch_size % 2 == 0 else reversed(range(4))):
            start = perf_counter()
            inputs = np.stack([stream._frame_view(pcm) for _, pcm in rows]).reshape(-1, 400) * window
            after_windows = perf_counter()
            fft_out = methods[index](inputs, 512)
            after_fft = perf_counter()
            powers = np.abs(fft_out) ** 2
            levels = np.log10(1 + np.stack([powers[:, mask].sum(axis=1) for mask in masks], axis=1)) * 10
            after_bands = perf_counter()
            encoded = describe(levels.reshape(len(rows), len(frames), 4)[:, order], FRICATION_FAST)
            values[index] += np.diff([start, after_windows, after_fft, after_bands, perf_counter()])
            outputs[index] = fft_out, encoded
        reference = outputs[0]
        for index, (fft_out, encoded) in enumerate(outputs[1:], start=1):
            unequal_spectra[index] += np.count_nonzero(fft_out != reference[0])
            unequal_bytes[index] += np.count_nonzero(encoded != reference[1])
            worst[index] = max(worst[index], np.abs(fft_out - reference[0]).max())
        seen += len(rows)
    pool.shutdown()
    for index, label in enumerate(("numpy", "scipy_1_worker", "scipy_2_workers", "numpy_2_workers")):
        print(label, "windows", seen, "input_fft_bands_describe_ms", (values[index] * 1000 / seen).tolist(),
              "spectral_values_different", unequal_spectra[index], "max_spectral_error", worst[index],
              "suffix_bytes_different", unequal_bytes[index])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    main(parser.parse_args().wav)
