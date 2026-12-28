"""Compare spectral projections or feature reuse on successive windows of a WAV."""

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
from contextlib import closing
from itertools import islice
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "02_验证与工具/板卡构建"))
from kws_data import FRAMES, MEL_BINS, SAMPLE_RATE, StreamingLogMel, features_from_pcm
from kws_stream import DEFAULT_HOP_MS, pcm_windows


def compare_suffix(args):
    from kws_suffix import SUFFIX_WAV_BATCH, StreamingSuffix, bands, positions, window_frames, window_suffix

    hop_samples = SAMPLE_RATE * args.hop_ms // 1000
    batch_size = args.suffix_batch or SUFFIX_WAV_BATCH
    elapsed = [[], []]
    compared = count = 0
    batch_index = 0
    with closing(pcm_windows(args.wav, args.hop_ms, args.input_ms)) as source:
        limited = islice(source, args.windows or None)
        while windows := list(islice(limited, batch_size if count else 1)):
            outputs = [None, None]
            for reuse in (0, 1) if batch_index % 2 == 0 else (1, 0):
                if not count:
                    bands.cache_clear()
                    positions.cache_clear()
                    window_frames.cache_clear()
                    np.fft.rfft(np.zeros(512))
                start = perf_counter_ns()
                if reuse:
                    if not count:
                        stream = StreamingSuffix(hop_samples, args.compare_suffix)
                    output = stream.batch_features(windows)
                else:
                    output = [window_suffix(pcm, args.compare_suffix) for _, pcm in windows]
                elapsed[reuse].extend([(perf_counter_ns() - start) / (1e6 * len(windows))] * len(windows))
                outputs[reuse] = output
            for offset, (old, new) in enumerate(zip(*outputs)):
                if old.tobytes() != new.tobytes():
                    raise RuntimeError(f"Suffix bytes differ at window {count + offset}, "
                                       f"end sample {windows[offset][0]}")
                compared += old.nbytes
            count += len(windows)
            batch_index += 1

    reference_frames = count * stream.frames_per_window
    for name, fft_frames, band_reductions, times in zip(
            ("reference", "stream"), (reference_frames, stream.fft_frames),
            (reference_frames * len(bands(args.compare_suffix)[0]), stream.band_reductions), elapsed):
        warm = times[1:]
        mean, median, p95 = ((np.mean(warm), np.median(warm), np.percentile(warm, 95))
                             if warm else (float("nan"),) * 3)
        print(f"layout={args.compare_suffix} hop_ms={args.hop_ms} input_ms={args.input_ms} "
              f"method={name} batch={batch_size if name == 'stream' else 1} "
              f"windows={count} compared_bytes={compared} fft_frames={fft_frames} "
              f"band_reductions={band_reductions} total_ms={sum(times):.4f} first_ms={times[0]:.4f} "
              f"warm_mean_ms={mean:.4f} warm_median_ms={median:.4f} warm_p95_ms={p95:.4f}", flush=True)


def compare_stream(args):
    hop_samples = SAMPLE_RATE * args.hop_ms // 1000
    for standard_mel in (False, True):
        for noise in (False, True):
            stream = StreamingLogMel(hop_samples, noise, standard_mel=standard_mel)
            elapsed = [[], []]
            with closing(pcm_windows(args.wav, args.hop_ms, args.input_ms)) as source:
                for index, (end, pcm) in enumerate(islice(source, args.windows)):
                    if index == 0:
                        features_from_pcm(pcm, noise, standard_mel=standard_mel)
                        StreamingLogMel(hop_samples, noise, standard_mel=standard_mel).features(end, pcm)
                    outputs = []
                    for reuse in (0, 1) if index % 2 == 0 else (1, 0):
                        start = perf_counter_ns()
                        outputs.append(stream.features(end, pcm) if reuse else
                                       features_from_pcm(pcm, noise, standard_mel=standard_mel))
                        elapsed[reuse].append((perf_counter_ns() - start) / 1e6)
                    if not np.array_equal(*outputs):
                        raise RuntimeError(f"Quantized feature differs at window {index}, "
                                           f"standard Mel {standard_mel}, noise reduction {noise}")
            count = len(elapsed[0])
            for reuse, fft_frames, times in zip((0, 1), (count * FRAMES, stream.fft_frames), elapsed):
                print(f"standard_mel={int(standard_mel)} noise_reduction={int(noise)} reuse={reuse} "
                      f"windows={count} compared_values={count * FRAMES * MEL_BINS} fft_frames={fft_frames} "
                      f"mean_ms={np.mean(times):.4f} median_ms={np.median(times):.4f} "
                      f"p95_ms={np.percentile(times, 95):.4f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    parser.add_argument("--windows", type=int, default=192)
    parser.add_argument("--compare-stream", action="store_true")
    parser.add_argument("--compare-suffix", choices=("ending", "glide", "frication", "frication_fast"),
                        help="Compare suffix bytes, processing an entire WAV with --windows 0")
    parser.add_argument("--suffix-batch", type=int, help="Number of WAV windows per suffix batch")
    parser.add_argument("--hop-ms", type=int, default=DEFAULT_HOP_MS)
    parser.add_argument("--input-ms", type=int, default=1000)
    args = parser.parse_args()
    if args.windows < 0 or (args.windows == 0 and not args.compare_suffix):
        parser.error("--windows must be positive, or zero to compare suffix features for the entire WAV")
    if args.suffix_batch is not None and args.suffix_batch < 1:
        parser.error("--suffix-batch must be positive")
    if args.compare_suffix:
        compare_suffix(args)
        return
    if args.compare_stream:
        compare_stream(args)
        return
    for noise in (False, True):
        elapsed = {False: [], True: []}
        for index, (_, pcm) in enumerate(islice(pcm_windows(args.wav, args.hop_ms, args.input_ms), args.windows)):
            if index == 0:
                for dense in (False, True):
                    features_from_pcm(pcm, noise, dense_filters=dense)
            order = (True, False) if index % 2 == 0 else (False, True)
            outputs = []
            for dense in order:
                start = perf_counter_ns()
                outputs.append(features_from_pcm(pcm, noise, dense_filters=dense))
                elapsed[dense].append((perf_counter_ns() - start) / 1e6)
            if not np.array_equal(*outputs):
                raise RuntimeError(f"Quantized feature differs at window {index}, noise reduction {noise}")
        for dense in (True, False):
            times = elapsed[dense]
            print(f"noise_reduction={int(noise)} dense={int(dense)} windows={len(times)} "
                  f"mean_ms={np.mean(times):.4f} median_ms={np.median(times):.4f} "
                  f"p95_ms={np.percentile(times, 95):.4f}", flush=True)


if __name__ == "__main__":
    main()
