"""Time exact-layout alternatives for the batched WAV suffix frontend."""

import argparse
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.extend((str(ROOT / "tools"), str(ROOT / "02_验证与工具/flow/pynq_z2")))
from kws_data import FRAME_LEN, SAMPLE_RATE
from kws_stream import pcm_windows
from kws_suffix import FFT_SIZE, FRICATION_FAST, StreamingSuffix, bands, describe, window_frames


@dataclass
class Sample:
    stages_ns: tuple
    spectrum: np.ndarray
    levels: np.ndarray


class Frontend:
    def __init__(self, layout, batch):
        self.masks, window = bands(layout)
        self.window = 32768 * window
        self.layout = layout
        self.stream = StreamingSuffix(SAMPLE_RATE // 4, layout)
        self.frame_count = len(window_frames(layout)[0])
        count = batch * self.frame_count
        indices = [np.flatnonzero(mask) for mask in self.masks]
        self.bands = [slice(rows[0], rows[-1]+1) for rows in indices]
        low, high = self.bands[0].start, self.bands[-1].stop
        self.active = slice(low, high)
        self.local = [slice(band.start-low, band.stop-low) for band in self.bands]
        self.padded = np.zeros((count, FFT_SIZE))
        self.power_columns = np.empty((count, high-low), order="F")
        self.power_rows = np.empty((count, high-low))
        self.levels = np.empty((count, len(self.bands)))
        _, self.order = window_frames(layout)

    def measure(self, rows, mode):
        began = perf_counter_ns()
        count = len(rows)*self.frame_count
        if mode == "reference":
            gathered = np.stack([self.stream._frame_view(pcm) for _, pcm in rows]).reshape(count, FRAME_LEN)
            inputs = gathered*self.window
        else:
            inputs = self.padded[:count]
            batches = inputs[:, :FRAME_LEN].reshape(len(rows), self.frame_count, FRAME_LEN)
            for destination, (_, pcm) in zip(batches, rows):
                np.multiply(self.stream._frame_view(pcm), self.window, out=destination)
        ready = perf_counter_ns()
        spectrum = np.fft.rfft(inputs, FFT_SIZE)
        transformed = perf_counter_ns()
        if mode == "reference":
            powers = np.abs(spectrum)**2
            level = np.log10(1+np.stack([powers[:, mask].sum(1) for mask in self.masks], axis=1))*10
        else:
            powers = self.power_columns[:count]
            portion = spectrum[:, self.active]
            if mode == "columns":
                np.abs(portion, out=powers)
                np.square(powers, out=powers)
            elif mode == "rows":
                row_powers = self.power_rows[:count]
                np.abs(portion, out=row_powers)
                np.square(row_powers, out=row_powers)
                np.copyto(powers, row_powers)
            else:
                np.copyto(powers, np.abs(portion)**2)
            level = self.levels[:count]
            for index, band in enumerate(self.local):
                powers[:, band].sum(axis=1, out=level[:, index])
            level += 1
            np.log10(level, out=level)
            level *= 10
        reduced = perf_counter_ns()
        encoded = describe(level.reshape(len(rows), self.frame_count, len(self.bands))[:, self.order], self.layout)
        finished = perf_counter_ns()
        durations = ready-began, transformed-ready, reduced-transformed, finished-reduced
        return Sample(durations, spectrum, level.copy()), encoded

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    parser.add_argument("--layout", default=FRICATION_FAST)
    parser.add_argument("--windows", type=int, default=512)
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()
    frontend = Frontend(args.layout, args.batch)
    methods = ("reference", "columns", "rows", "copy")
    rows = pcm_windows(args.wav, 250, 1000)
    durations = {mode: [] for mode in methods}
    counts = {name: np.zeros(3, dtype=np.int64) for name in methods}
    seen = 0
    print(f"NumPy={np.__version__} layout={args.layout} batch={args.batch}", flush=True)
    np.fft.rfft(np.zeros((args.batch*frontend.frame_count, FFT_SIZE)))
    limited = islice(rows, args.windows)
    while batch := list(islice(limited, args.batch)):
        measured = {}
        for mode in methods if seen // args.batch % 2 == 0 else reversed(methods):
            info, encoded = frontend.measure(batch, mode)
            measured[mode] = info, encoded
            durations[mode].extend([np.asarray(info.stages_ns)/(1e6*len(batch))] * len(batch))
        ref, values = measured["reference"]
        for mode in methods[1:]:
            candidate, predictions = measured[mode]
            counts[mode] += (np.count_nonzero(candidate.spectrum != ref.spectrum),
                             np.count_nonzero(candidate.levels != ref.levels),
                             np.count_nonzero(values != predictions))
        seen += len(batch)
    for mode in methods:
        time = np.asarray(durations[mode])
        mean = time.mean(axis=0)
        print(mode, "windows", seen, "input_fft_bands_describe_ms", mean.round(5).tolist(),
              "mean_ms", round(float(mean.sum()), 5), "p95_ms", round(float(np.percentile(time.sum(1), 95)), 5),
              "spectrum_levels_bytes_different", counts[mode].tolist(), flush=True)


if __name__ == "__main__":
    main()
