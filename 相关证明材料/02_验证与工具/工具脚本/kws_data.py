#!/usr/bin/env python3
"""Speech Commands provenance, deterministic features, and tiny ZIP reader."""
from __future__ import annotations

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
import binascii
import datetime
from functools import lru_cache
import hashlib
import io
import json
from math import gcd
import os
from pathlib import Path
import struct
import sys
import urllib.request
import wave
import zlib

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "02_验证与工具/流程脚本"))
from atomic_json import write_json_atomic

DATASET_NAME = "Speech Commands v0.02"
DATASET_URL = "https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz"
TEST_SET_URL = "https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_test_set_v0.02.tar.gz"
MINI_URL = "https://storage.googleapis.com/download.tensorflow.org/data/mini_speech_commands.zip"
PAPER_URL = "https://arxiv.org/abs/1804.03209"
LICENSE_NAME = "CC BY 4.0"
LICENSE_URL = "https://creativecommons.org/licenses/by/4.0/"
TUTORIAL_URL = "https://www.tensorflow.org/tutorials/audio/simple_audio"
SPLIT_REFERENCE_URL = "https://raw.githubusercontent.com/tensorflow/datasets/master/tensorflow_datasets/datasets/speech_commands/speech_commands_dataset_builder.py"
ATTRIBUTION = "Speech Commands by Pete Warden / Google Brain, licensed CC BY 4.0; source and license links recorded in this manifest."

KEYWORDS = ["down", "go", "left", "no", "off", "on", "right", "stop", "up", "yes"]
CLASSES = KEYWORDS + ["silence", "unknown"]
MINI_CLASSES = ["down", "go", "left", "no", "right", "stop", "up", "yes"]
TARGET_CLASS = CLASSES.index("yes")

SAMPLE_RATE = 16000
CLIP_SAMPLES = 16000
FRAME_LEN = 400
FRAME_HOP = 480
FRAMES = 32
MEL_BINS = 16
INPUT_SCALE = 4.0 / 127.0
SEED = 0x4B575331


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0).isoformat()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def round_half_away(x):
    a = np.asarray(np.float64(x))
    return np.sign(a) * np.floor(np.abs(a) + 0.5)


def canonical_label(word: str) -> int:
    if word in KEYWORDS:
        return CLASSES.index(word)
    if word in ("_silence_", "_background_noise_"):
        return CLASSES.index("silence")
    return CLASSES.index("unknown")


class _PcmWaveReader(wave.Wave_read):

    def _read_fmt_chunk(self, chunk):
        header = chunk.read(16)
        if len(header) != 16:
            raise EOFError
        tag, channels, _, _, frame_bytes, bits = struct.unpack("<HHIIHH", header)
        if tag == 0xFFFE:
            extension = chunk.read(24)
            if len(extension) != 24:
                raise wave.Error("incomplete WAVE_FORMAT_EXTENSIBLE header")
            size, valid_bits, _, subtype = struct.unpack("<HHI16s", extension)
            if subtype == bytes.fromhex("0300000000001000800000aa00389b71"):
                raise wave.Error("floating-point WAV is unsupported; use integer PCM")
            if subtype != bytes.fromhex("0100000000001000800000aa00389b71"):
                raise wave.Error("unsupported WAVE_FORMAT_EXTENSIBLE subtype; use integer PCM")
            if (size < 22 or bits not in (16, 24, 32) or not 1 <= valid_bits <= bits
                    or frame_bytes != channels * (bits // 8)):
                raise wave.Error("invalid or unsupported WAVE_FORMAT_EXTENSIBLE PCM layout")


            header = struct.pack("<H", wave.WAVE_FORMAT_PCM) + header[2:]
        elif tag == 3:
            raise wave.Error("floating-point WAV is unsupported; use integer PCM")
        super()._read_fmt_chunk(io.BytesIO(header))


def open_pcm_wav(path: str | Path | io.BufferedIOBase) -> wave.Wave_read:
    return _PcmWaveReader(str(path) if isinstance(path, (str, Path)) else path)


def decode_pcm(raw, channels, width):
    if width == 2:
        x = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    elif width == 1:
        x = (np.frombuffer(raw, dtype=np.uint8).astype(np.float64) - 128.0) / 128.0
    elif width == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        v = np.where(v & 0x800000, v - 0x1000000, v)
        x = v.astype(np.float64) / 8388608.0
    elif width == 4:
        x = np.frombuffer(raw, dtype="<i4").astype(np.float64) / 2147483648.0
    else:
        raise ValueError("unsupported PCM sample width: %d" % width)
    if channels > 1:
        x = x.reshape(-1, channels).mean(axis=1)
    return x


def read_wav_pcm16(path: str | Path) -> np.ndarray:
    with open_pcm_wav(path) as audio:
        rate = audio.getframerate()
        x = decode_pcm(audio.readframes(audio.getnframes()), audio.getnchannels(), audio.getsampwidth())
    if rate != SAMPLE_RATE:
        from scipy.signal import resample_poly
        g = gcd(rate, SAMPLE_RATE)
        x = resample_poly(x, SAMPLE_RATE // g, rate // g)
    return x


def wav_pcm_blocks(audio):
    rate, width, channels = audio.getframerate(), audio.getsampwidth(), audio.getnchannels()
    if rate == SAMPLE_RATE:
        while raw := audio.readframes(rate):
            yield decode_pcm(raw, channels, width)
        return

    from scipy.signal import firwin, resample_poly

    common = gcd(rate, SAMPLE_RATE)
    up, down = SAMPLE_RATE // common, rate // common
    half_length = 10 * max(up, down)
    taps = firwin(2 * half_length + 1, 1.0 / max(up, down), window=("kaiser", 5.0))


    padding = ((half_length + up * down - 1) // (up * down)) * down
    total = audio.getnframes()
    for start in range(0, total, rate):
        stop = min(start + rate, total)
        left, right = max(0, start - padding), min(total, stop + padding)
        audio.setpos(left)
        pcm = decode_pcm(audio.readframes(right - left), channels, width)
        if left + len(pcm) <= start:
            break
        converted = resample_poly(pcm, up, down, window=taps)
        offset = (start - left) * up // down
        count = ((stop - start) * up + down - 1) // down
        yield converted[offset:offset + count]
        if len(pcm) < right - left:
            break


EXTENDED_BANDS = "extended"
RETAINED_BANDS = "retained"
SHORT_REPLY_FRAMES = "short-reply"
RETAINED_SHORT_REPLY = "retained-short-reply"
REPLY_LAYOUTS = (SHORT_REPLY_FRAMES, RETAINED_SHORT_REPLY)


@lru_cache(maxsize=4)
def feature_constants(standard_mel=False):
    starts = np.arange(FRAMES) * FRAME_HOP
    if standard_mel in REPLY_LAYOUTS:
        starts = np.r_[np.arange(0, 501, 50), np.arange(530, 931, 20)] * (SAMPLE_RATE // 1000)
    frame_indices = starts[:, None] + np.arange(FRAME_LEN)
    window = 0.54 - 0.46 * np.cos(2.0 * np.pi * np.arange(FRAME_LEN) / FRAME_LEN)

    def hz_to_mel(f):
        return 2595.0 * np.log10(1.0 + np.asarray(f, dtype=np.float64) / 700.0)

    mel = np.linspace(hz_to_mel(20.0), hz_to_mel(4000.0), MEL_BINS + 2)
    if standard_mel == EXTENDED_BANDS:
        edges = np.concatenate((mel[:14], (2600.0, 3800.0, 5400.0, 7600.0)))
    elif standard_mel and standard_mel not in (RETAINED_BANDS, *REPLY_LAYOUTS):
        edges = 700.0 * (np.power(10.0, mel / 2595.0) - 1.0)
    else:
        edges = mel
    hz = np.linspace(0.0, SAMPLE_RATE / 2.0, 257)

    filters = np.zeros((len(hz), MEL_BINS), dtype=np.float64)
    for m in range(MEL_BINS):
        left, center, right = edges[m:m + 3]
        filters[:, m] = np.maximum(0.0, np.minimum((hz - left) / (center - left),
                                                   (right - hz) / (right - center)))
    if standard_mel in (RETAINED_BANDS, RETAINED_SHORT_REPLY):


        extra = (1800.0, 2400.0, 3300.0, 4500.0, 6100.0, 7600.0)
        for m in range(4):
            left, center, right = extra[m:m + 3]
            upper = np.maximum(0.0, np.minimum((hz-left)/(center-left), (right-hz)/(right-center)))
            index = MEL_BINS - 4 + m
            filters[:, index] += (0.22 * filters[:, index].sum() / upper.sum()) * upper
    return frame_indices, window, filters


@lru_cache(maxsize=4)
def compact_feature_filters(standard_mel=False):
    _, _, filters = feature_constants(standard_mel)
    active = np.flatnonzero(np.any(filters, axis=1))
    return slice(active[0], active[-1] + 1)


def features_from_pcm(pcm: np.ndarray, noise_reduction: bool = False, *,
                      dense_filters: bool = False, standard_mel: bool | str = False) -> np.ndarray:
    x = np.asarray(pcm, dtype=np.float64)
    if x.size < CLIP_SAMPLES:
        x = np.pad(x, (0, CLIP_SAMPLES - x.size))
    else:
        x = x[:CLIP_SAMPLES]
    frame_indices, window, filters = feature_constants(standard_mel)
    spec = np.abs(np.fft.rfft(x[frame_indices] * window, n=512))
    active = slice(None) if dense_filters else compact_feature_filters(standard_mel)
    mel = spec[:, active] @ filters[active]
    return _quantized_logmel(mel, noise_reduction)


def _quantized_logmel(mel, noise_reduction):
    logmel = np.log(np.maximum(mel, 1e-6))
    if noise_reduction:

        floor = np.percentile(mel, 25, axis=0) + 0.015
        relative = np.log1p(mel / floor)
        logmel = 0.85 * relative + 0.15 * logmel
    divisor = 1.25 if noise_reduction else 2.0
    norm = np.clip((logmel - logmel.mean()) / divisor, -4.0, 4.0)
    q = round_half_away(norm / INPUT_SCALE)
    return np.clip(q, -127, 127).astype(np.int8)


class StreamingLogMel:

    def __init__(self, hop_samples, noise_reduction=False, *, standard_mel=False):
        self.noise_reduction = noise_reduction
        self.standard_mel = standard_mel
        self.repeat_samples = hop_samples * (FRAME_HOP // gcd(hop_samples, FRAME_HOP))
        self.overlap_frames = max(0, FRAMES - self.repeat_samples // FRAME_HOP)
        self._short_reply = standard_mel in REPLY_LAYOUTS
        if self._short_reply:
            self.overlap_frames = 0
            self._reply_frame, self._window, filters = feature_constants(standard_mel)
            self._active = compact_feature_filters(standard_mel)
            self._filters = filters[self._active]
            self._reply_cache = {}
        self.fft_frames = 0
        self._tails = {}
        if self.overlap_frames:
            _, self._window, filters = feature_constants(standard_mel)
            self._active = compact_feature_filters(standard_mel)
            self._filters = filters[self._active]

            self._spectra = np.empty((FRAMES, filters.shape[0]))[:, self._active]

    def features(self, end_sample, pcm):
        if self._short_reply and len(pcm) == CLIP_SAMPLES:
            return self._short_reply_features(end_sample, pcm)
        if not self.overlap_frames or len(pcm) != CLIP_SAMPLES:
            self._tails.clear()
            if self._short_reply:
                self._reply_cache.clear()
            self.fft_frames += FRAMES
            return features_from_pcm(pcm, self.noise_reduction, standard_mel=self.standard_mel)


        phase = (end_sample - CLIP_SAMPLES) % FRAME_HOP
        previous = self._tails.get(phase)
        reused = 0
        if previous is not None and end_sample - previous[0] == self.repeat_samples:
            reused = self.overlap_frames
            self._spectra[:reused] = previous[1]

        pcm = np.asarray(pcm, dtype=np.float64)

        intervals = pcm[:FRAMES * FRAME_HOP].reshape(FRAMES, FRAME_HOP)
        frames = intervals[reused:, :FRAME_LEN] * self._window
        fft = np.fft.rfft(frames, n=512)
        np.abs(fft[:, self._active], out=self._spectra[reused:])
        self._tails[phase] = (end_sample, self._spectra[-self.overlap_frames:].copy())
        self.fft_frames += FRAMES - reused
        return _quantized_logmel(self._spectra @ self._filters, self.noise_reduction)

    def _short_reply_features(self, end_sample, pcm):

        oldest = end_sample - CLIP_SAMPLES
        starts = self._reply_frame[:, 0] + oldest
        cache = {time: frame for time, frame in self._reply_cache.items()
                 if oldest <= time < end_sample}
        missing = [index for index, time in enumerate(starts) if time not in cache]
        if missing:
            pcm = np.asarray(pcm, dtype=np.float64)
            fft = np.fft.rfft(pcm[self._reply_frame[missing]] * self._window, n=512)
            magnitudes = np.abs(fft[:, self._active])
            cache.update(zip(starts[missing], magnitudes, strict=True))
        self._reply_cache = cache
        self.fft_frames += len(missing)
        spectrum = np.stack([cache[time] for time in starts])
        return _quantized_logmel(spectrum @ self._filters, self.noise_reduction)


def features_from_wav(path: str | Path | io.BufferedIOBase) -> np.ndarray:
    with open_pcm_wav(path) as audio:
        first = next(wav_pcm_blocks(audio), np.empty(0, dtype=np.float64))
    return features_from_pcm(first)


VALIDATION_BACKGROUND = "running_tap.wav"


def mix_background(pcm, background, start, snr_db):
    speech = np.zeros(CLIP_SAMPLES, dtype=np.float64)
    length = min(len(pcm), CLIP_SAMPLES)
    speech[:length] = pcm[:length]
    noise = background[start:start + CLIP_SAMPLES]
    noise_power = np.mean(noise**2)
    speech_power = np.mean(speech**2)
    if noise_power > 0 and speech_power > 0:
        speech += noise * np.sqrt(speech_power / noise_power) * 10 ** (-snr_db / 20)
    return np.clip(speech, -1.0, 32767 / 32768)


def _http_range(url: str, start: int, end: int) -> bytes:
    if start < 0 or end < start:
        raise ValueError("bad HTTP range")
    req = urllib.request.Request(url, headers={
        "Range": "bytes=%d-%d" % (start, end),
        "User-Agent": "EPV32-KWS-functional-demo/1.0",
    })
    with urllib.request.urlopen(req, timeout=60) as r:
        if r.status != 206:
            raise RuntimeError("server ignored Range for %s (status=%s)" % (url, r.status))
        data = r.read(end - start + 1)
    if len(data) != end - start + 1:
        raise RuntimeError("short Range read: wanted %d, got %d" % (end - start + 1, len(data)))
    return data


def _zip_central_directory(url: str):
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "EPV32-KWS/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        size = int(r.headers["Content-Length"])
    tail_start = max(0, size - 65557)
    tail = _http_range(url, tail_start, size - 1)
    pos = tail.rfind(b"PK\x05\x06")
    if pos < 0:
        raise RuntimeError("ZIP end-of-central-directory not found")
    _, disk, cd_disk, n_disk, n_total, cd_size, cd_off, comment_len = struct.unpack_from(
        "<4s4H2IH", tail, pos)
    if disk or cd_disk or n_disk != n_total or comment_len != len(tail) - pos - 22:
        raise RuntimeError("multi-disk or malformed ZIP is not supported")
    cd = _http_range(url, cd_off, cd_off + cd_size - 1)
    members = []
    p = 0
    while p < len(cd):
        if cd[p:p + 4] != b"PK\x01\x02":
            raise RuntimeError("bad ZIP central-directory signature at %d" % p)
        fields = struct.unpack_from("<4s6H3I5H2I", cd, p)
        made, need, flags, method, mtime, mdate, crc, csize, usize, nlen, xlen, clen, \
            disk_no, iattr, eattr, local_off = fields[1:]
        name = cd[p + 46:p + 46 + nlen].decode("utf-8")
        members.append({
            "name": name, "flags": flags, "method": method, "crc": crc,
            "compressed_size": csize, "uncompressed_size": usize,
            "local_offset": local_off,
        })
        p += 46 + nlen + xlen + clen
    if len(members) != n_total:
        raise RuntimeError("central-directory member count mismatch")
    return size, members


def _zip_member(url: str, member: dict) -> bytes:
    off = member["local_offset"]
    hdr = _http_range(url, off, off + 29)
    if hdr[:4] != b"PK\x03\x04":
        raise RuntimeError("bad local ZIP header for " + member["name"])
    _, _, flags, method, _, _, _, _, _, nlen, xlen = struct.unpack("<4s5H3I2H", hdr)


    csize = member["compressed_size"]
    start = off + 30 + nlen + xlen
    packed = _http_range(url, start, start + csize - 1)
    if method == 8:
        data = zlib.decompress(packed, -15)
    elif method == 0:
        data = packed
    else:
        raise RuntimeError("unsupported ZIP compression method %d" % method)
    if len(data) != member["uncompressed_size"] or (binascii.crc32(data) & 0xFFFFFFFF) != member["crc"]:
        raise RuntimeError("ZIP member size/CRC mismatch for " + member["name"])
    if flags & 0x1:
        raise RuntimeError("encrypted ZIP member is not allowed")
    return data


def fetch_samples(out_dir: str | Path, per_class: int = 2) -> Path:
    if per_class != 2:
        raise ValueError("the reproducible smoke set is fixed at two WAVs per class")
    out = Path(out_dir)
    wav_dir = out / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "manifest.json"
    if manifest_path.is_file():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        rows = old.get("samples", [])
        if len(rows) == len(MINI_CLASSES) * per_class and all(
                (out / r["path"]).is_file()
                and (out / r["path"]).read_bytes()[:4] == b"RIFF"
                and sha256_file(out / r["path"]) == r["sha256"]
                for r in rows):
            print("KWS_SAMPLES_OK existing=%d source=range-only" % len(rows))
            old["split_reference_url"] = SPLIT_REFERENCE_URL
            write_json_atomic(str(manifest_path), old)
            return manifest_path

    _, members = _zip_central_directory(MINI_URL)
    by_class = {c: [] for c in MINI_CLASSES}
    for m in members:
        parts = Path(m["name"]).parts
        if ("__MACOSX" in parts or Path(m["name"]).name.startswith("._")
                or not m["name"].endswith(".wav") or len(parts) < 2):
            continue
        word = parts[-2]
        if word in by_class:
            by_class[word].append(m)
    rows = []
    for word in MINI_CLASSES:
        chosen = sorted(by_class[word], key=lambda m: m["name"])[:per_class]
        if len(chosen) != per_class:
            raise RuntimeError("not enough mini Speech Commands WAVs for %s" % word)
        for m in chosen:
            data = _zip_member(MINI_URL, m)
            rel = Path("wavs") / word / Path(m["name"]).name
            dst = out / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(data)
            rows.append({
                "path": rel.as_posix(), "source_member": m["name"],
                "label": word, "class_index": CLASSES.index(word),
                "bytes": len(data), "sha256": sha256_bytes(data),
                "source_url": MINI_URL,
                "range_start": m["local_offset"],
                "compressed_bytes": m["compressed_size"],
                "uncompressed_bytes": m["uncompressed_size"],
            })
    for stale in wav_dir.rglob("._*.wav"):
        stale.unlink()
    manifest = {
        "schema": "epv32.kws.samples.v1", "created_utc": utc_now(),
        "dataset": DATASET_NAME, "source_url": MINI_URL,
        "canonical_dataset_url": DATASET_URL, "paper_url": PAPER_URL,
        "split_reference_url": SPLIT_REFERENCE_URL,
        "license": LICENSE_NAME, "license_url": LICENSE_URL,
        "attribution": ATTRIBUTION,
        "selection": "first two lexicographic WAV members in each of eight mini classes; unchanged WAV bytes",
        "split": "functional-smoke-only; mini derived subset, not canonical validation_list/testing_list membership",
        "download_method": "HTTP Range: ZIP central directory plus selected local members only; full ZIP not downloaded",
        "sample_rate": SAMPLE_RATE, "channels": 1, "pcm_bits": 16,
        "preprocessing": {
            "clip_samples": CLIP_SAMPLES, "frame_length": FRAME_LEN, "frame_hop": FRAME_HOP,
            "frames": FRAMES, "window": "periodic Hamming", "fft": 512,
            "mel_bins": MEL_BINS, "mel_low_hz": 20, "mel_high_hz": 4000,
            "filter_response_hz": [62.5, 2125],
            "filter_response_note": "The feature calculation uses the nominal mel edges directly on the FFT Hz grid. "
                                    "Using a true 4 kHz upper edge requires retraining the released models.",
            "log_floor": 1e-6, "normalization": "(ln(mel_energy)-clip_mean)/2, clip[-4,4]",
            "input_scale": INPUT_SCALE, "input_zero_point": 0,
        },
        "classes_present": MINI_CLASSES,
        "classes_without_smoke_audio": [c for c in CLASSES if c not in MINI_CLASSES],
        "samples": rows,
    }
    write_json_atomic(str(manifest_path), manifest)
    print("KWS_SAMPLES_OK fetched=%d bytes=%d source=range-only" %
          (len(rows), sum(r["bytes"] for r in rows)))
    return manifest_path


def load_samples(manifest_path: str | Path):
    path = Path(manifest_path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    feats, labels, rows = [], [], []
    for row in manifest["samples"]:
        wav = path.parent / row["path"]
        feats.append(features_from_wav(wav))
        labels.append(int(row["class_index"]))
        rows.append(dict(row, resolved_path=str(wav.resolve())))
    return np.stack(feats), np.asarray(labels, dtype=np.int64), manifest, rows


def collect_split(root: str | Path, split: str, test_root: str | Path | None = None):
    root = Path(root)
    if split == "test":
        if test_root:
            files = sorted(Path(test_root).rglob("*.wav"))
        else:
            held_out = (root / "testing_list.txt").read_text(encoding="utf-8").splitlines()
            files = [root / rel for rel in sorted(held_out) if rel]
        return [(p, canonical_label(p.parent.name)) for p in files]
    val_list = set((root / "validation_list.txt").read_text(encoding="utf-8").splitlines())
    test_list = set((root / "testing_list.txt").read_text(encoding="utf-8").splitlines())
    rows = []
    for p in sorted(root.rglob("*.wav")):
        rel = p.relative_to(root).as_posix()
        word = p.parent.name
        if word == "_background_noise_":
            use_val = (split == "valid" and p.name == VALIDATION_BACKGROUND)
            use_train = (split == "train" and p.name != VALIDATION_BACKGROUND)
            if not (use_val or use_train):
                continue
            pcm = read_wav_pcm16(p)
            for start in range(0, len(pcm) - CLIP_SAMPLES + 1, CLIP_SAMPLES // 2):
                rows.append(((p, start), CLASSES.index("silence")))
            continue
        if rel in test_list:
            continue
        if split == "valid" and rel not in val_list:
            continue
        if split == "train" and rel in val_list:
            continue
        rows.append((p, canonical_label(word)))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(ROOT / "results" / "bench" / "kws" / "samples"))
    a = ap.parse_args()
    fetch_samples(a.out)


if __name__ == "__main__":
    main()
