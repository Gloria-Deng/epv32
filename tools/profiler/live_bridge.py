"""Serial/replay bridge and same-origin dashboard server (stdlib only).

Serial support requires the optional pyserial package. Replay and serving do
not. A hardware-live claim requires the explicit --hardware-live switch.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from codec import (Frame, JSON_SCHEMA, StreamDecoder, TelemetryError, encode,
                   load_activity, load_json, provenance, record_for,
                   records_json, write_json_atomic)

DASHBOARD = Path(__file__).with_name("dashboard.html")


class Bridge:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.decoder = StreamDecoder(allow_resync=args.allow_resync)
        if args.resume:
            state_path = Path(args.resume)
            if state_path.is_file():
                state = json.loads(state_path.read_text(encoding="utf-8"))
            elif Path(args.json).is_file():
                raise TelemetryError("published records exist but resume checkpoint is missing")
            else:
                state = self.decoder.checkpoint()
                write_json_atomic(state_path, state)
            if state.get("schema") != "epv32-stream-state-v1":
                raise TelemetryError("invalid resume checkpoint")
            self.decoder.next_seq = state["next_seq"]
        self.source_path = (Path(args.input) if args.command == "replay" else
                            Path(args.raw_log or args.json).with_suffix(".bin"))
        self.records: list[Frame] = []
        if args.resume and Path(args.json).is_file():
            previous = load_json(args.json)
            for record in previous["records"]:
                self.records.append(Frame(record["mode"], record["layer"], record["seq"],
                                          record["metrics"], record["hardware_live"],
                                          record["synthetic"], record["activity_valid"]))
            if self.records and self.decoder.next_seq != (self.records[-1].seq + 1) & 0xFFFF:
                raise TelemetryError("resume checkpoint disagrees with published records")
        self.error: str | None = None
        self.input_done = False
        self.skipped = 0
        self.received = 0

    def checkpoint(self) -> None:
        if self.args.resume:
            write_json_atomic(self.args.resume, self.decoder.checkpoint())

    def publish(self) -> None:
        source = provenance(self.source_path)
        frames = []
        for frame in self.records:
            if self.args.command == "serial":
                if frame.hardware_live and not self.args.hardware_live:
                    raise TelemetryError("embedded live flag requires --hardware-live")
                if frame.synthetic and self.args.hardware_live:
                    raise TelemetryError("serial input marked synthetic; refusing live claim")
                frame = dataclasses.replace(frame, hardware_live=self.args.hardware_live)
            frames.append(frame)
        write_json_atomic(self.args.json, records_json(frames, source))

    def consume(self, chunk: bytes) -> None:
        self.received += len(chunk)
        try:
            accepted = self.decoder.feed(chunk)
        except TelemetryError as exc:
            self.error = str(exc)
            self.publish()
            self.checkpoint()
            raise
        self.records.extend(accepted)
        self.skipped = self.decoder.skipped
        self.publish()
        self.checkpoint()

    def replay(self) -> None:
        path = Path(self.args.input)
        if path.suffix.lower() == ".json":
            doc = load_json(path)
            if doc["records"] and not self.args.resume:
                self.decoder.next_seq = doc["records"][0]["seq"]
            # Provenance was verified before any frame becomes visible.
            for record in doc["records"]:
                frame = Frame(record["mode"], record["layer"], record["seq"],
                              record["metrics"], record["hardware_live"],
                              record["synthetic"], record["activity_valid"])
                self.consume(encode(frame))
                if self.args.rate:
                    time.sleep(1.0 / self.args.rate)
        else:
            data = path.read_bytes()
            # Stream small chunks to exercise fragmentation on every replay.
            for offset in range(0, len(data), self.args.chunk_size):
                self.consume(data[offset:offset + self.args.chunk_size])
                if self.args.rate:
                    time.sleep(1.0 / self.args.rate / ((len(data) + 69) // 70))
        if not self.args.resume:
            self.decoder.finish()
        self.input_done = True
        self.publish()
        print(f"replay accepted={len(self.records)} skipped={self.skipped} bytes={self.received}")

    def serial(self) -> None:
        try:
            import serial
        except ImportError as exc:
            raise SystemExit("serial mode requires pyserial: python -m pip install pyserial") from exc
        mode = "ab" if self.args.resume else "wb"
        with serial.Serial(self.args.device_port, self.args.baud, timeout=0.2) as port, \
                open(self.source_path, mode, buffering=0) as log:
            deadline = time.monotonic() + self.args.duration if self.args.duration else None
            self.input_done = self.args.once
            while not self.input_done:
                chunk = port.read(4096)
                if chunk:
                    log.write(chunk)
                    self.consume(chunk)
                if deadline and time.monotonic() >= deadline:
                    break
                if self.args.once and chunk:
                    break
            self.decoder.finish()
            self.input_done = True
            self.publish()


class DashboardHandler(BaseHTTPRequestHandler):
    bridge: Bridge
    activity_path: Path

    def log_message(self, fmt: str, *args) -> None:
        pass

    def send_bytes(self, code: int, content: bytes, content_type: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        try:
            if path in ("/", "/dashboard.html"):
                self.send_bytes(200, DASHBOARD.read_bytes(), "text/html; charset=utf-8")
            elif path == "/api/records":
                # Strict verification on every read: stale files never render.
                doc = load_json(self.bridge.args.json)
                self.send_bytes(200, json.dumps(doc, allow_nan=False).encode(),
                                "application/json; charset=utf-8")
            elif path == "/api/activity":
                doc = load_activity(self.activity_path)
                self.send_bytes(200, json.dumps(doc, allow_nan=False).encode(),
                                "application/json; charset=utf-8")
            elif path == "/api/status":
                status = {"frames": len(self.bridge.records), "bytes": self.bridge.received,
                          "skipped": self.bridge.skipped, "done": self.bridge.input_done,
                          "error": self.bridge.error,
                          "hardware_live_claim": self.bridge.args.hardware_live}
                self.send_bytes(200, json.dumps(status).encode(), "application/json")
            else:
                self.send_bytes(404, b"not found\n", "text/plain")
        except (OSError, ValueError, KeyError) as exc:
            self.send_bytes(422, json.dumps({"error": str(exc)}).encode(),
                            "application/json; charset=utf-8")


def serve(bridge: Bridge, activity: Path) -> None:
    DashboardHandler.bridge = bridge
    DashboardHandler.activity_path = activity.resolve()
    server = ThreadingHTTPServer((bridge.args.host, bridge.args.port), DashboardHandler)
    print(f"dashboard: http://{bridge.args.host}:{bridge.args.port}/ (Ctrl-C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def main() -> None:
    if "--selftest" in sys.argv[1:]:
        from selftest import main as run_selftest
        forwarded = [arg for arg in sys.argv[1:] if arg != "--selftest"]
        sys.argv = [sys.argv[0], *forwarded]
        raise SystemExit(run_selftest())
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("replay", "serial"):
        command = sub.add_parser(name)
        command.add_argument("--json", type=Path, required=True)
        command.add_argument("--activity", type=Path, required=True)
        command.add_argument("--resume", type=Path, help="next_seq checkpoint JSON")
        command.add_argument("--allow-resync", action="store_true",
                             help="on replay restart, skip only already-seen sequence prefix")
        command.add_argument("--serve", action="store_true")
        command.add_argument("--host", default="127.0.0.1")
        command.add_argument("--port", type=int, default=8765)
        command.add_argument("--raw-log", type=Path, help="stable serial byte log/provenance")
        command.add_argument("--hardware-live", action="store_true",
                             help="explicitly attest serial data came from hardware")
        if name == "replay":
            command.add_argument("input", type=Path)
            command.add_argument("--rate", type=float, default=0.0, help="frames per second")
            command.add_argument("--chunk-size", type=int, default=7)
        else:
            command.add_argument("--port-device", dest="device_port", required=True)
            command.add_argument("--baud", type=int, default=115200)
            command.add_argument("--duration", type=float, default=0.0)
            command.add_argument("--once", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be 1..65535")
    bridge = Bridge(args)
    if args.command == "replay":
        bridge.replay()
    else:
        bridge.serial()
    if args.serve:
        serve(bridge, args.activity)
    elif bridge.error:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
