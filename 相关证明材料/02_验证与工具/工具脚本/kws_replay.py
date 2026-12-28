#!/usr/bin/env python3
"""Host-side prerecorded WAV replay for EPV32 KWS."""
from __future__ import annotations

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
import json
from pathlib import Path
import struct
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "02_验证与工具/流程脚本"))
from atomic_json import write_json_atomic
from kws_data import CLASSES, TARGET_CLASS, features_from_wav, sha256_file, utc_now

ACT = 32 * 16


def crc16_ccitt(data: bytes) -> int:
    crc = 0xFFFF
    for b in data:
        crc ^= b << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
    return crc


def build_frame(features, label: int = 255) -> bytes:
    payload = features.astype("int8", copy=False).tobytes(order="C")
    if len(payload) != ACT:
        raise ValueError("feature payload must be exactly 512 bytes")
    body = struct.pack("<HB", ACT, label & 0xFF) + payload
    return b"KWS1" + body + struct.pack("<H", crc16_ccitt(body))


def external_led(port: str, on: bool):
    try:
        import serial
    except ImportError as e:
        raise SystemExit("--led-com needs pyserial; EPV32 has no on-chip GPIO/LED") from e
    with serial.Serial(port, 115200, timeout=0) as led:
        led.dtr = bool(on)
        led.rts = not bool(on)
        time.sleep(0.25)
        led.dtr = False
        led.rts = False


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("wav", nargs="+")
    ap.add_argument("--label", type=int, default=255)
    ap.add_argument("--port", help="EPV32 UART COM port; omit for --dry-run")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--led-com", help="separate external USB-UART LED adapter COM port")
    ap.add_argument("--play", action="store_true", help="audibly replay WAV on Windows before inference")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "results" / "bench" / "kws" / "replay_frame.bin"))
    a = ap.parse_args()
    if not a.dry_run and not a.port:
        ap.error("choose --port or --dry-run")
    try:
        import serial
    except ImportError:
        serial = None
    port = serial.Serial(a.port, a.baud, timeout=5) if a.port else None
    rows = []
    try:
        for wav in a.wav:
            if a.play:
                import winsound
                winsound.PlaySound(str(wav), winsound.SND_FILENAME | winsound.SND_SYNC)
            feat = features_from_wav(wav)
            frame = build_frame(feat, a.label)
            if a.dry_run:
                Path(a.out).write_bytes(frame)
            else:
                port.write(frame)
                port.flush()
                line = port.readline().decode("ascii", "replace").strip()
                print(line or "KWS_REPLAY no response")
                if "target=1" in line and a.led_com:
                    external_led(a.led_com, True)
            rows.append({"wav": str(Path(wav).resolve()), "sha256": sha256_file(wav),
                         "frame_bytes": len(frame), "label": a.label,
                         "frame_sha256": __import__("hashlib").sha256(frame).hexdigest()})
    finally:
        if port:
            port.close()
    meta = {"created_utc": utc_now(), "mode": "prerecorded-only", "microphone": False,
            "protocol": "KWS1|u16le length|u8 label|512 int8|CRC16-CCITT",
            "target_class": CLASSES[TARGET_CLASS], "led": "external DTR/RTS adapter only",
            "samples": rows}
    write_json_atomic(str(Path(a.out).with_suffix(".json")), meta)
    print("KWS_REPLAY_HOST_OK clips=%d dry_run=%s" % (len(rows), a.dry_run))


if __name__ == "__main__":
    main()
