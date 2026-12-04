"""EPV32 telemetry v1: 70-byte CRC-protected UART frames and strict JSON I/O.

Wire integers are little endian. Payload is 60 bytes; frame is
<2sBBHH 8-byte header><60-byte payload><H CRC16>. CRC is CCITT-FALSE
(poly 0x1021, init 0xffff) over version, flags, seq, length and payload.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

MAGIC = b"\xd3\x9a"
VERSION = 1
HEADER = struct.Struct("<2sBBHH")
PAYLOAD = struct.Struct("<BBH9I4i4B")
FRAME_SIZE = HEADER.size + PAYLOAD.size + 2
assert FRAME_SIZE == 70
METRIC_BITS = {
    "cycles": 0, "instret": 1, "epv_mem_cycles": 2, "mac_ops": 3,
    "stall_cycles": 4, "active_lanes": 5, "total_lanes": 6, "top1": 7,
    "logits": 8, "power_mw": 9,
}
U32 = list(METRIC_BITS)[:-2] + ["power_mw"]
JSON_SCHEMA = "epv32-telemetry-v1"


class TelemetryError(ValueError):
    pass


def crc16(data: bytes) -> int:
    crc = 0xFFFF
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
    return crc


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def provenance(path: str | Path) -> dict:
    resolved = str(Path(path).resolve())
    return {"path": resolved, "sha256": sha256_file(resolved)}


def _integer(value: object, name: str, lo: int, hi: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not lo <= value <= hi:
        raise TelemetryError(f"{name}: integer outside {lo}..{hi}")
    return value


@dataclass(frozen=True)
class Frame:
    mode: int
    layer: int
    seq: int
    metrics: dict
    hardware_live: bool = False
    synthetic: bool = False
    activity_valid: bool = False


def encode(frame: Frame) -> bytes:
    _integer(frame.mode, "mode", 0, 2)  # 0 scalar, 1 EPV, 2 trap
    _integer(frame.layer, "layer", 0, 255)
    _integer(frame.seq, "seq", 0, 65535)
    mask = 0
    for name, bit in METRIC_BITS.items():
        if name in frame.metrics:
            if frame.metrics[name] is None:
                raise TelemetryError(f"{name}: use omission for unavailable, not null")
            mask |= 1 << bit
    unknown = set(frame.metrics) - set(METRIC_BITS)
    if unknown:
        raise TelemetryError(f"unknown metrics: {sorted(unknown)}")
    values = []
    for name in U32:
        values.append(_integer(frame.metrics.get(name, 0), name, 0, 0xFFFFFFFF))
    top1 = frame.metrics.get("top1", 0)
    _integer(top1, "top1", 0, 0xFFFFFFFF)
    logits = frame.metrics.get("logits", [0, 0, 0, 0])
    if not isinstance(logits, (list, tuple)) or len(logits) != 4:
        raise TelemetryError("logits: expected exactly four signed int32 values")
    for value in logits:
        _integer(value, "logits", -0x80000000, 0x7FFFFFFF)
    if "active_lanes" in frame.metrics and "total_lanes" in frame.metrics:
        if frame.metrics["active_lanes"] > frame.metrics["total_lanes"]:
            raise TelemetryError("active_lanes exceeds total_lanes")
    if "stall_cycles" in frame.metrics and "cycles" in frame.metrics:
        if frame.metrics["stall_cycles"] > frame.metrics["cycles"]:
            raise TelemetryError("stall_cycles exceeds cycles")
    payload = PAYLOAD.pack(frame.mode, frame.layer, mask, *values,
                           *logits, int(frame.hardware_live), int(frame.synthetic),
                           int(frame.activity_valid), 0)
    body = struct.pack("<BBHH", VERSION, 0, frame.seq, len(payload)) + payload
    return MAGIC + body + struct.pack("<H", crc16(body))


def decode(data: bytes) -> Frame:
    if len(data) != FRAME_SIZE:
        raise TelemetryError(f"truncated frame: {len(data)} != {FRAME_SIZE}")
    magic, version, flags, seq, length = HEADER.unpack(data[:HEADER.size])
    payload = data[HEADER.size:HEADER.size + PAYLOAD.size]
    checksum = struct.unpack_from("<H", data, HEADER.size + PAYLOAD.size)[0]
    if magic != MAGIC or version != VERSION or flags != 0 or length != PAYLOAD.size:
        raise TelemetryError("bad magic/version/flags/length")
    if crc16(data[2:68]) != checksum:
        raise TelemetryError("bad checksum")
    fields = PAYLOAD.unpack(payload)
    mode, layer, mask = fields[:3]
    metrics = {}
    for index, name in enumerate(U32):
        if mask & (1 << METRIC_BITS[name]):
            metrics[name] = fields[3 + index]
    if mask & (1 << METRIC_BITS["logits"]):
        metrics["logits"] = list(fields[12:16])
    if mask & ~((1 << len(METRIC_BITS)) - 1) or fields[-1] != 0:
        raise TelemetryError("reserved payload bits set")
    live, synthetic, activity = fields[-4:-1]
    if any(value not in (0, 1) for value in (live, synthetic, activity)):
        raise TelemetryError("invalid provenance flags")
    return Frame(mode, layer, seq, metrics, bool(live), bool(synthetic), bool(activity))


class StreamDecoder:
    """Incremental framing. feed() retains partial frames; finish() rejects truncation.

    Resume checkpoints retain only next_seq. In allow_resync mode, already-seen
    frames are skipped, but any unseen gap still fails (no silent loss).
    """
    def __init__(self, next_seq: int = 0, allow_resync: bool = False):
        _integer(next_seq, "next_seq", 0, 65535)
        self.next_seq = next_seq
        self.allow_resync = allow_resync
        self.buffer = bytearray()
        self.skipped = 0
        self.frames: list[Frame] = []

    def feed(self, chunk: bytes) -> list[Frame]:
        self.buffer.extend(chunk)
        accepted = []
        while True:
            index = self.buffer.find(MAGIC)
            if index < 0:
                if len(self.buffer) > 1:
                    del self.buffer[:-1]
                break
            if index:
                del self.buffer[:index]
            if len(self.buffer) < FRAME_SIZE:
                break
            raw = bytes(self.buffer[:FRAME_SIZE])
            # A damaged length/version must not cause desynchronization.
            if raw[2] != VERSION or raw[3] != 0 or struct.unpack_from("<H", raw, 6)[0] != PAYLOAD.size:
                raise TelemetryError("bad frame header")
            try:
                frame = decode(raw)
            except TelemetryError as exc:
                raise TelemetryError(f"seq={struct.unpack_from('<H', raw, 4)[0]}: {exc}") from exc
            del self.buffer[:FRAME_SIZE]
            expected_distance = (frame.seq - self.next_seq) & 0xFFFF
            if self.allow_resync and expected_distance > 0x8000:
                self.skipped += 1
                continue
            if frame.seq != self.next_seq:
                kind = "duplicate/out-of-order" if expected_distance > 0x8000 else "gap"
                raise TelemetryError(f"{kind} sequence: expected {self.next_seq}, got {frame.seq}")
            self.next_seq = (self.next_seq + 1) & 0xFFFF
            self.frames.append(frame)
            accepted.append(frame)
        return accepted

    def finish(self) -> None:
        if self.buffer:
            raise TelemetryError(f"truncated frame at EOF ({len(self.buffer)} bytes buffered)")

    def checkpoint(self) -> dict:
        return {"schema": "epv32-stream-state-v1", "next_seq": self.next_seq,
                "frame_size": FRAME_SIZE, "codec_version": VERSION}


def decode_stream(data: bytes, next_seq: int = 0, allow_resync: bool = False) -> list[Frame]:
    decoder = StreamDecoder(next_seq, allow_resync)
    frames = decoder.feed(data)
    decoder.finish()
    return frames


def record_for(frame: Frame, source: dict) -> dict:
    return {"seq": frame.seq, "mode": frame.mode, "layer": frame.layer,
            "metrics": dict(frame.metrics), "hardware_live": frame.hardware_live,
            "synthetic": frame.synthetic, "activity_valid": frame.activity_valid}


def write_json_atomic(path: str | Path, value: object) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
    os.replace(temporary, path)


def validate_provenance(source: object) -> dict:
    if not isinstance(source, dict) or set(source) != {"path", "sha256"}:
        raise TelemetryError("provenance must contain exactly path and sha256")
    if not isinstance(source["path"], str) or not Path(source["path"]).is_file():
        raise TelemetryError("provenance path is not a local file")
    if not isinstance(source["sha256"], str) or len(source["sha256"]) != 64:
        raise TelemetryError("invalid provenance sha256")
    actual = sha256_file(source["path"])
    if actual != source["sha256"].lower():
        raise TelemetryError("provenance sha256 mismatch")
    return {"path": str(Path(source["path"]).resolve()), "sha256": actual}


def load_json(path: str | Path, expected_schema: str = JSON_SCHEMA) -> dict:
    """Reject missing/stale provenance and non-finite/extra metric values."""
    with open(path, encoding="utf-8") as stream:
        doc = json.load(stream, parse_constant=lambda value: (_ for _ in ()).throw(
            TelemetryError(f"non-finite JSON value {value}")))
    if not isinstance(doc, dict) or doc.get("schema") != expected_schema:
        raise TelemetryError("wrong JSON schema")
    if not isinstance(doc.get("synthetic"), bool) or not isinstance(doc.get("hardware_live"), bool):
        raise TelemetryError("missing explicit synthetic/hardware_live flags")
    validate_provenance(doc.get("source"))
    if expected_schema == JSON_SCHEMA:
        if not isinstance(doc.get("records"), list):
            raise TelemetryError("records must be a list")
        previous = None
        for record in doc["records"]:
            if not isinstance(record, dict) or set(record) != {
                    "seq", "mode", "layer", "metrics", "hardware_live", "synthetic", "activity_valid"}:
                raise TelemetryError("record has missing/extra fields")
            _integer(record["seq"], "record.seq", 0, 65535)
            _integer(record["mode"], "record.mode", 0, 2)
            _integer(record["layer"], "record.layer", 0, 255)
            if any(not isinstance(record[key], bool) for key in
                   ("hardware_live", "synthetic", "activity_valid")):
                raise TelemetryError("record provenance flags must be boolean")
            if record["hardware_live"] and not doc["hardware_live"]:
                raise TelemetryError("record claims hardware-live under a non-live document")
            if record["hardware_live"] and record["synthetic"]:
                raise TelemetryError("hardware-live record cannot be synthetic")
            metrics = record["metrics"]
            if not isinstance(metrics, dict) or set(metrics) - set(METRIC_BITS):
                raise TelemetryError("invalid metrics object")
            # Re-encoding validates every value, range and cross-field invariant.
            encode(Frame(record["mode"], record["layer"], record["seq"], metrics,
                         record["hardware_live"], record["synthetic"], record["activity_valid"]))
            if previous is not None and record["seq"] != (previous + 1) & 0xFFFF:
                raise TelemetryError("duplicate/out-of-order/gap in JSON records")
            previous = record["seq"]
        expected_synthetic = (all(record["synthetic"] for record in doc["records"])
                              if doc["records"] else False)
        if doc["synthetic"] != expected_synthetic:
            raise TelemetryError("document synthetic flag disagrees with records")
        if doc["hardware_live"] != any(record["hardware_live"] for record in doc["records"]):
            raise TelemetryError("document hardware_live flag disagrees with records")
    return doc


def load_activity(path: str | Path) -> dict:
    doc = load_json(path, "epv-vrf-activity-v1")
    if "ir_source" in doc:
        validate_provenance(doc["ir_source"])
    if not isinstance(doc.get("layers"), list):
        raise TelemetryError("activity.layers must be a list")
    for layer in doc["layers"]:
        if not isinstance(layer, dict) or set(layer) != {"layer", "name", "registers"}:
            raise TelemetryError("invalid activity layer")
        _integer(layer["layer"], "activity.layer", 0, 255)
        if not isinstance(layer["name"], str) or not isinstance(layer["registers"], list):
            raise TelemetryError("invalid activity name/registers")
        for reg in layer["registers"]:
            if not isinstance(reg, dict) or set(reg) != {"reg", "lanes"}:
                raise TelemetryError("invalid activity register")
            _integer(reg["reg"], "activity.reg", 0, 31)
            if not isinstance(reg["lanes"], list) or len(reg["lanes"]) != 16:
                raise TelemetryError("activity needs 16 int8 lanes")
            for lane in reg["lanes"]:
                _integer(lane, "activity.lane", -128, 127)
    return doc


def records_json(frames: Iterable[Frame], source: dict) -> dict:
    frames = list(frames)
    return {"schema": JSON_SCHEMA, "source": source,
            "synthetic": bool(frames) and all(frame.synthetic for frame in frames),
            "hardware_live": any(frame.hardware_live for frame in frames),
            "records": [record_for(frame, source) for frame in frames]}
