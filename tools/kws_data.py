#!/usr/bin/env python3
"""Speech Commands provenance, deterministic features, and tiny ZIP reader.

The local demo never downloads the 2.43 GB v0.02 archive.  It uses HTTP Range
requests against the official mini Speech Commands ZIP and keeps only two
unchanged WAV members per available class.  Those members are functional-smoke
inputs, not an official train/validation/test split.
"""
from __future__ import annotations

import argparse
import binascii
import datetime
import hashlib
import io
import json
import os
from pathlib import Path
import struct
import sys
import urllib.request
import wave
import zlib

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "flow"))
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


def read_wav_pcm16(path: str | Path) -> np.ndarray:
    """Decode PCM WAV to mono float64, resampling to 16 kHz when needed."""
    with wave.open(str(path), "rb") as wf:
        channels = wf.getnchannels()
        width = wf.getsampwidth()
        rate = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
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
    if rate != SAMPLE_RATE:
        from scipy.signal import resample_poly
        from math import gcd
        g = gcd(rate, SAMPLE_RATE)
        x = resample_poly(x, SAMPLE_RATE // g, rate // g)
    return x


def features_from_pcm(pcm: np.ndarray) -> np.ndarray:
    """Return [32,16] int8 log-mel features with a fixed, dataset-free scale.

    16 kHz mono; 25 ms periodic-Hamming windows, 30 ms hop, 512-point FFT;
    16 triangular HTK mel filters over 20..4000 Hz; ln(max(E,1e-6)); per-clip
    mean subtraction and division by 2; clip to [-4,4]; symmetric int8 scale
    4/127.  Exactly 32 complete frames are used (the possible 33rd is dropped).
    """
    x = np.asarray(pcm, dtype=np.float64)
    if x.size < CLIP_SAMPLES:
        x = np.pad(x, (0, CLIP_SAMPLES - x.size))
    else:
        x = x[:CLIP_SAMPLES]
    starts = np.arange(FRAMES, dtype=np.int64) * FRAME_HOP
    frames = np.stack([x[s:s + FRAME_LEN] for s in starts])
    window = 0.54 - 0.46 * np.cos(2.0 * np.pi * np.arange(FRAME_LEN) / FRAME_LEN)
    spec = np.abs(np.fft.rfft(frames * window, n=512))

    def hz_to_mel(f):
        return 2595.0 * np.log10(1.0 + np.asarray(f, dtype=np.float64) / 700.0)

    mel = np.linspace(hz_to_mel(20.0), hz_to_mel(4000.0), MEL_BINS + 2)
    hz = np.linspace(0.0, SAMPLE_RATE / 2.0, spec.shape[1])
    filters = np.zeros((spec.shape[1], MEL_BINS), dtype=np.float64)
    for m in range(MEL_BINS):
        left, center, right = mel[m:m + 3]
        filters[:, m] = np.maximum(0.0, np.minimum((hz - left) / (center - left),
                                                   (right - hz) / (right - center)))
    logmel = np.log(np.maximum(spec @ filters, 1e-6))
    norm = np.clip((logmel - logmel.mean()) / 2.0, -4.0, 4.0)
    q = round_half_away(norm / INPUT_SCALE)
    return np.clip(q, -127, 127).astype(np.int8)


def features_from_wav(path: str | Path) -> np.ndarray:
    return features_from_pcm(read_wav_pcm16(path))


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
    # Data-descriptor ZIPs (the official mini archive uses flag bit 3) put zero
    # sizes in the local header.  The central directory is authoritative.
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
    """Fetch a fixed, tiny subset using only ZIP directory/member ranges."""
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
    """Collect canonical v0.02 paths for the remote-only training/eval path."""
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
            use_val = (split == "valid" and p.name == "running_tap.wav")
            use_train = (split == "train" and p.name != "running_tap.wav")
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
