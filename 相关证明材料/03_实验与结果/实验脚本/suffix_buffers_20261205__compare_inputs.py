"""Compare fixed-point suffix bytes with the preceding streaming implementation."""

import argparse
from contextlib import closing
from importlib.util import module_from_spec, spec_from_file_location
from itertools import islice
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.extend((str(ROOT/"tools"), str(ROOT/"02_验证与工具/flow/pynq_z2")))
from kws_data import SAMPLE_RATE
from kws_stream import pcm_windows
from kws_suffix import ENDING, FRICATION, FRICATION_FAST, GLIDE, SUFFIX_WAV_BATCH, StreamingSuffix


def compare(path, legacy, layout, hop_ms, input_ms, limit, batch_size):
    samples = SAMPLE_RATE*hop_ms//1000
    frontends = (legacy.StreamingSuffix(samples, layout), StreamingSuffix(samples, layout))
    elapsed = [[], []]
    count = compared = group = 0
    with closing(pcm_windows(path, hop_ms, input_ms)) as rows:
        limited = islice(rows, limit or None)
        while windows := list(islice(limited, batch_size if count else 1)):
            values = [None, None]
            for index in ((0, 1) if group % 2 == 0 else (1, 0)):
                started = perf_counter_ns()
                values[index] = frontends[index].batch_features(windows)
                elapsed[index].extend([(perf_counter_ns()-started)/(1e6*len(windows))]*len(windows))
            for (end, _), before, after in zip(windows, *values, strict=True):
                if not np.array_equal(before, after):
                    raise ValueError(f"{path.name}: {layout} differs at window end {end} samples")
                compared += before.nbytes
            count += len(windows)
            group += 1
    work_done = [(front.fft_frames, front.band_reductions) for front in frontends]
    if len(set(work_done)) != 1:
        raise ValueError(f"{path.name}: FFT or band reduction count differs: {work_done}")
    value = [
        dict(total_ms=round(sum(times), 3), first_ms=round(times[0], 3) if times else None,
             p95_ms=round(float(np.percentile(times[1:] or times, 95)), 5) if times else None)
        for times in elapsed
    ]
    print(path.name, "layout", layout, "hop_ms", hop_ms, "input_ms", input_ms, "batch", batch_size,
          "windows", count, "compared_bytes", compared, "fft_frames", work_done[0][0],
          "band_reductions", work_done[0][1], "before", value[0], "after", value[1], flush=True)
    return count, compared


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path, nargs="+")
    parser.add_argument("--legacy", type=Path, required=True, help="kws_suffix.py from the preceding package")
    parser.add_argument("--layout", choices=(ENDING, GLIDE, FRICATION, FRICATION_FAST), default=FRICATION_FAST)
    parser.add_argument("--hop-ms", type=int, default=250)
    parser.add_argument("--input-ms", type=int, default=1000)
    parser.add_argument("--windows", type=int, default=0)
    parser.add_argument("--batch", type=int, default=SUFFIX_WAV_BATCH)
    parser.add_argument("--all-layouts", action="store_true", help="also check each layout with six hop lengths")
    args = parser.parse_args()
    spec = spec_from_file_location("kws_suffix_before", args.legacy)
    legacy = module_from_spec(spec)
    spec.loader.exec_module(legacy)
    totals = np.zeros(2, dtype=np.int64)
    for path in args.wav:
        totals += compare(path, legacy, args.layout, args.hop_ms, args.input_ms, args.windows, args.batch)
    if args.all_layouts:
        for layout in (ENDING, GLIDE, FRICATION, FRICATION_FAST):
            for hop in (15, 125, 240, 250, 400, 1000):
                totals += compare(args.wav[0], legacy, layout, hop, 1000, 512, 7)
    print("total_windows", int(totals[0]), "identical_suffix_bytes", int(totals[1]), flush=True)


if __name__ == "__main__":
    main()
