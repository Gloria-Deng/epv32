"""Render time-aligned AMI array beams with and without directional suppression."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import sys
import wave

import numpy as np

REPORT = Path(__file__).resolve().parent
ROOT = REPORT.parents[2]
sys.path.insert(0,str(ROOT/"tools"))

from download_ami_array import CHANNELS, filename
from kws_data import SAMPLE_RATE, decode_pcm, open_pcm_wav

FFT = 512
STEP = FFT//2
RADIUS_M = 0.10
SOUND_M_PER_S = 343.0
AZIMUTHS = (0,90,180,270)
VIEWS = tuple(f"{mode}_{angle}" for mode in ("steer","focus") for angle in AZIMUTHS) + ("blend",)


def steering():
    angles = (np.asarray(CHANNELS)-1)*2*np.pi/8
    direction = np.radians(np.asarray(AZIMUTHS))
    delays = (RADIUS_M*SAMPLE_RATE/SOUND_M_PER_S)*np.cos(direction[:,None]-angles)
    hz = np.fft.rfftfreq(FFT)
    return np.exp(-2j*np.pi*delays[...,None]*hz)/len(CHANNELS)


def filter_directions(spectrum, weights, ramp):
    beams = np.einsum("ncf,bcf->bnf", spectrum, weights)
    power = np.abs(beams)**2
    strongest = power.max(axis=0)
    ratio = np.divide(power, np.maximum(strongest, 1e-12))
    mask = 1 - ramp * (1 - np.maximum(np.sqrt(ratio), .4))
    # Put every direction back on the reference microphone's time axis before blending.
    reference_phase = np.conjugate(weights[:,0] * len(CHANNELS))
    emphasis = ratio**3
    blend = (beams*reference_phase[:,None,:]*emphasis).sum(axis=0)
    blend /= np.maximum(emphasis.sum(axis=0), 1e-12)
    return np.concatenate((beams,beams*mask,blend[None]))


def write_pcm(writer, array):
    pcm = np.rint(array*32768).clip(-32768,32767).astype("<i2")
    writer.writeframesraw(pcm.tobytes())


def render(paths, outputs):
    directions = [VIEWS.index(mode) for mode in outputs]
    window = np.sqrt(np.hanning(FFT + 1)[:-1])
    weights = steering()
    frequencies = np.fft.rfftfreq(FFT, 1 / SAMPLE_RATE)
    ramp = np.clip((frequencies - 550) / (2200 - 550), 0, 1)
    carry = np.zeros((len(outputs), STEP))
    with ExitStack() as scope:
        sources = [scope.enter_context(open_pcm_wav(path)) for path in paths]
        nframes = [source.getnframes() for source in sources]
        if any(source.getnchannels() != 1 or source.getframerate() != SAMPLE_RATE for source in sources):
            raise ValueError(f"{paths[0].name}: expected original 16 kHz AMI array channels")
        if len(set(nframes)) != 1:
            raise ValueError(f"{paths[0].name}: unsynchronized recording lengths {nframes}")
        total = nframes[0]
        frame_count = (total + STEP - 1) // STEP + 1
        streams = [scope.enter_context(wave.open(str(path.with_suffix(".part")), "wb"))
                   for path in outputs.values()]
        for stream in streams:
            stream.setnchannels(1)
            stream.setsampwidth(2)
            stream.setframerate(SAMPLE_RATE)
        for start in range(0, frame_count, 320):
            first = (start - 1) * STEP
            frames = min(frame_count - start, 320)
            length = (frames - 1) * STEP + FFT
            low = max(0, first)
            high = min(total, first + length)
            signal = np.zeros((len(paths), length), dtype=np.float32)
            for index, source in enumerate(sources):
                source.setpos(low)
                signal[index, low-first:high-first] = decode_pcm(
                    source.readframes(high-low), 1, source.getsampwidth()
                )
            pieces = np.lib.stride_tricks.sliding_window_view(signal, FFT, axis=1)[:, ::STEP]
            spectrum = np.fft.rfft(pieces.swapaxes(0, 1) * window, axis=-1)
            beams = filter_directions(spectrum, weights, ramp)
            time = np.fft.irfft(beams[directions], n=FFT, axis=-1) * window
            block = time[..., :STEP].copy()
            block[:, 1:] += time[:, :-1, STEP:]
            block[:, 0] += carry
            carry = time[:, -1, STEP:]
            cut_left = STEP if start == 0 else 0
            count = min(block.shape[1] * STEP, total - start * STEP + STEP)
            for writer, pcm in zip(streams, block.reshape(len(outputs), -1), strict=True):
                write_pcm(writer,pcm[cut_left:count])
    for path in outputs.values():
        temp=path.with_suffix(".part")
        with wave.open(str(temp),"rb") as source:
            if source.getnframes()!=total:
                raise ValueError(f"{path.name}: processed audio changed length")
        temp.replace(path)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("paths","groups","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--split",choices=("development","test"),required=True)
    parser.add_argument("--views", choices=VIEWS, nargs="+", default=VIEWS)
    args=parser.parse_args()
    manifest=json.loads(args.paths.read_text(encoding="utf-8"))
    meetings=json.loads(args.groups.read_text(encoding="utf-8"))[args.split]
    args.out.mkdir(exist_ok=True,parents=True)
    for meeting in meetings:
        paths=[Path(manifest[filename(meeting,ch)]) for ch in CHANNELS]
        outputs = {name: args.out / f"{meeting}.{name}.wav" for name in args.views}
        if not all(path.is_file() for path in outputs.values()):
            render(paths,outputs)
        print(meeting,"processed",len(outputs),flush=True)


if __name__=="__main__":
    main()

