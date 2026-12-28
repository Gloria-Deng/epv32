"""Compare the continuous WAV reader with full-recording PCM and measure either reader."""

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
from contextlib import closing
from pathlib import Path
import sys
from time import perf_counter
import tracemalloc

import numpy as np

from kws_data import (
    CLIP_SAMPLES, SAMPLE_RATE, features_from_pcm, features_from_wav, open_pcm_wav, read_wav_pcm16, wav_pcm_blocks,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "02_验证与工具/板卡构建"))
from kws_stream import pcm_windows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    parser.add_argument("--reader", choices=("compare", "stream", "whole"), default="compare")
    parser.add_argument("--hop-ms", type=int, default=250)
    parser.add_argument("--input-ms", type=int, default=1000)
    args = parser.parse_args()
    hop = SAMPLE_RATE * args.hop_ms // 1000
    width = SAMPLE_RATE * args.input_ms // 1000
    with open_pcm_wav(args.wav) as audio:
        rate = audio.getframerate()
        print(f"source_hz={rate} channels={audio.getnchannels()} bytes_per_sample={audio.getsampwidth()} "
              f"duration_s={audio.getnframes() / rate:.3f}")
    if rate != SAMPLE_RATE:

        import scipy.signal

    tracemalloc.start()
    started = perf_counter()
    if args.reader != "stream":
        whole = read_wav_pcm16(args.wav)
    if args.reader == "whole":
        windows = max(0, (len(whole) - CLIP_SAMPLES) // hop + 1)
    else:
        windows = 0
        with closing(pcm_windows(args.wav, args.hop_ms, args.input_ms)) as source:
            for end, pcm in source:
                if args.reader == "compare" and not np.array_equal(pcm, whole[end - width:end]):
                    raise ValueError(f"Window ending at sample {end} differs")
                windows += 1

    if args.reader == "compare":
        expected = max(0, (len(whole) - CLIP_SAMPLES) // hop + 1)
        if windows != expected:
            raise ValueError(f"Got {windows} windows, expected {expected}")
        cursor = 0
        with open_pcm_wav(args.wav) as audio:
            for block in wav_pcm_blocks(audio):
                if not np.array_equal(block, whole[cursor:cursor + len(block)]):
                    raise ValueError(f"PCM differs in block starting at {cursor}")
                cursor += len(block)
        if cursor != len(whole) or not np.array_equal(features_from_wav(args.wav), features_from_pcm(whole)):
            raise ValueError("Sample count or single-file features differ")
        print(f"equal_pcm_samples={cursor} equal_windows={windows} single_file_features=equal")
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    print(f"reader={args.reader} windows={windows} elapsed_s={perf_counter() - started:.3f} "
          f"peak_traced_mib={peak / (1024 ** 2):.3f}")


if __name__ == "__main__":
    main()
