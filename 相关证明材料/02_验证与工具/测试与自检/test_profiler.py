"""Focused, dependency-free tests for EPV32 telemetry and provenance gates."""
from __future__ import annotations

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
import copy
import json
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[2]
TOOLS = ROOT / "02_验证与工具" / "性能分析Profiler"
sys.path.insert(0, str(TOOLS))
from codec import (FRAME_SIZE, Frame, StreamDecoder, TelemetryError, decode,
                   decode_stream, encode, load_activity, load_json, provenance,
                   records_json, sha256_file, write_json_atomic)
from fixture import generate, synthetic_frames
from live_bridge import Bridge, DashboardHandler
from http.server import ThreadingHTTPServer


class CodecTests(unittest.TestCase):
    def setUp(self):
        self.frames = synthetic_frames(3)
        self.raw = b"".join(map(encode, self.frames))

    def test_known_crc_and_round_trip(self):
        from codec import crc16
        self.assertEqual(crc16(b"123456789"), 0x29B1)
        self.assertEqual(len(self.raw), 3 * FRAME_SIZE)
        self.assertEqual(decode_stream(self.raw), self.frames)
        self.assertEqual(decode(encode(self.frames[0])).metrics, self.frames[0].metrics)

    def test_every_split_and_every_truncation(self):
        for split in range(len(self.raw) + 1):
            decoder = StreamDecoder()
            decoder.feed(self.raw[:split])
            decoder.feed(self.raw[split:])
            decoder.finish()
            self.assertEqual(decoder.frames, self.frames)
        for length in range(1, FRAME_SIZE):
            decoder = StreamDecoder()
            decoder.feed(self.raw[:length])
            with self.assertRaisesRegex(TelemetryError, "truncated"):
                decoder.finish()
        decoder = StreamDecoder()
        decoder.feed(self.raw[:FRAME_SIZE + 9])
        with self.assertRaisesRegex(TelemetryError, "truncated"):
            decoder.finish()

    def test_bad_checksum_payload_and_header(self):
        for offset in (20, 69):
            damaged = bytearray(encode(self.frames[0]))
            damaged[offset] ^= 1
            with self.assertRaisesRegex(TelemetryError, "checksum"):
                decode(bytes(damaged))
        for offset in (0, 2, 3, 6):
            damaged = bytearray(encode(self.frames[0]))
            damaged[offset] ^= 1
            with self.assertRaises(TelemetryError):
                decode_stream(bytes(damaged))

    def test_duplicate_out_of_order_and_gap_rejected(self):
        cases = (((0, 0, 2), 0, "duplicate"), ((1, 0), 1, "out-of-order"),
                 ((0, 2, 3), 0, "gap"))
        for seqs, next_seq, pattern in cases:
            stream = b"".join(encode(Frame(1, 1, seq, {"cycles": seq + 1})) for seq in seqs)
            with self.assertRaisesRegex(TelemetryError, pattern):
                decode_stream(stream, next_seq=next_seq)

    def test_resume_partial_and_restart(self):
        decoder = StreamDecoder()
        decoder.feed(self.raw[:FRAME_SIZE + 13])
        state = decoder.checkpoint()
        self.assertEqual(state["next_seq"], 1)
        resumed = StreamDecoder(state["next_seq"])
        resumed.feed(self.raw[FRAME_SIZE:])
        resumed.finish()
        self.assertEqual(resumed.frames, self.frames[1:])
        restarted = StreamDecoder(state["next_seq"], allow_resync=True)
        restarted.feed(self.raw)
        restarted.finish()
        self.assertEqual(restarted.frames, self.frames[1:])
        self.assertEqual(restarted.skipped, 1)

        with self.assertRaisesRegex(TelemetryError, "gap"):
            decode_stream(encode(self.frames[2]), 1, allow_resync=True)

    def test_zero_mask_never_hallucinates_counters(self):
        frame = Frame(0, 7, 42, {})
        decoded = decode(encode(frame))
        self.assertEqual(decoded.metrics, {})
        with self.assertRaises(TelemetryError):
            encode(Frame(0, 1, 0, {"cycles": None}))
        with self.assertRaises(TelemetryError):
            encode(Frame(0, 1, 0, {"cycles": -1}))
        with self.assertRaises(TelemetryError):
            encode(Frame(1, 1, 0, {"cycles": 5, "stall_cycles": 6}))

    def test_sequence_wrap(self):
        frames = [Frame(1, 1, seq, {"cycles": 1}) for seq in (65534, 65535, 0, 1)]
        self.assertEqual(decode_stream(b"".join(map(encode, frames)), next_seq=65534), frames)


class ProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.dir = Path(self.temp.name)
        self.binary = self.dir / "fixture.bin"
        generate(self.binary, self.dir / "records.json", self.dir / "activity.json", 3)
        self.doc = load_json(self.dir / "records.json")

    def test_fixture_is_deterministic_and_strict(self):
        digest = sha256_file(self.binary)
        generate(self.binary, self.dir / "records2.json", self.dir / "activity2.json", 3)
        self.assertEqual(digest, sha256_file(self.binary))
        self.assertEqual(self.doc["source"]["sha256"], digest)
        self.assertFalse(self.doc["hardware_live"])
        self.assertTrue(self.doc["synthetic"])
        load_activity(self.dir / "activity.json")

    def test_reject_stale_missing_path_and_missing_provenance(self):
        for mutate in ("stale", "missing", "absent"):
            doc = copy.deepcopy(self.doc)
            if mutate == "stale":
                doc["source"]["sha256"] = "0" * 64
            elif mutate == "missing":
                doc["source"]["path"] = str(self.dir / "nope.bin")
            else:
                del doc["source"]
            path = self.dir / (mutate + ".json")
            write_json_atomic(path, doc)
            with self.assertRaises(TelemetryError):
                load_json(path)

    def test_reject_sequence_extra_metric_and_nonfinite(self):
        for mutate in ("sequence", "extra", "nan", "unprovenanced"):
            doc = copy.deepcopy(self.doc)
            if mutate == "sequence":
                doc["records"][1]["seq"] = doc["records"][0]["seq"]
            elif mutate == "extra":
                doc["records"][0]["metrics"]["imagined"] = 99
            elif mutate == "nan":
                doc["records"][0]["metrics"]["cycles"] = float("nan")
            else:
                del doc["records"][0]["metrics"]
                del doc["source"]
            path = self.dir / (mutate + ".json")
            if mutate == "nan":
                path.write_text(json.dumps(doc), encoding="utf-8")
            else:
                write_json_atomic(path, doc)
            with self.assertRaises((TelemetryError, ValueError)):
                load_json(path)

    def test_real_autotile_ir_static_map(self):
        ir = ROOT / "03_实验与结果/结构化记录/opt__autotile__models__kws_smoke.json"
        if not ir.is_file():
            self.skipTest("AutoTile fixture not present")
        generate(self.binary, self.dir / "ir_records.json", self.dir / "ir_activity.json", 2, ir=ir)
        doc = load_activity(self.dir / "ir_activity.json")
        self.assertFalse(doc["hardware_live"])
        self.assertEqual(doc["source_kind"], "autotile-ir-static")
        self.assertEqual(doc["ir_source"]["sha256"], sha256_file(ir))
        self.assertTrue(doc["layers"])
        doc["ir_source"]["sha256"] = "0" * 64
        write_json_atomic(self.dir / "stale_ir.json", doc)
        with self.assertRaisesRegex(TelemetryError, "sha256"):
            load_activity(self.dir / "stale_ir.json")


class BridgeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.dir = Path(self.temp.name)
        self.binary = self.dir / "fixture.bin"
        generate(self.binary, self.dir / "input.json", self.dir / "activity.json", 3)

    def args(self, command="replay"):
        return argparse.Namespace(command=command, allow_resync=False, resume=None,
                                  raw_log=None, json=self.dir / "output.json",
                                  hardware_live=False, input=self.binary, rate=0,
                                  chunk_size=7, host="127.0.0.1", port=0)

    def test_bridge_replay_and_http_provenance_gate(self):
        bridge = Bridge(self.args())
        bridge.replay()
        self.assertEqual(len(bridge.records), 3)
        DashboardHandler.bridge = bridge
        DashboardHandler.activity_path = (self.dir / "activity.json").resolve()
        server = ThreadingHTTPServer(("127.0.0.1", 0), DashboardHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            base = f"http://127.0.0.1:{server.server_port}"
            with urlopen(base + "/dashboard.html") as response:
                self.assertEqual(response.status, 200)
                self.assertIn(b"Every number has a", response.read())
            with urlopen(base + "/api/records") as response:
                self.assertEqual(len(json.load(response)["records"]), 3)
            self.binary.write_bytes(self.binary.read_bytes() + b"tamper")
            with self.assertRaises(Exception) as raised:
                urlopen(base + "/api/records")
            self.assertEqual(raised.exception.code, 422)
        finally:
            server.shutdown()
            server.server_close()
            thread.join()

    def test_replay_rejects_bad_input_and_publishes_error(self):
        data = bytearray(self.binary.read_bytes())
        data[10] ^= 1
        self.binary.write_bytes(data)
        bridge = Bridge(self.args())
        with self.assertRaisesRegex(TelemetryError, "checksum"):
            bridge.replay()
        self.assertIn("checksum", bridge.error)
        self.assertEqual(load_json(self.dir / "output.json")["records"], [])

    def test_json_fragment_replay_and_resume_history(self):
        args = self.args()
        args.input = self.dir / "input.json"
        bridge = Bridge(args)
        bridge.replay()
        self.assertEqual([frame.seq for frame in bridge.records], [0, 1, 2])
        args.resume = self.dir / "state.json"
        args.allow_resync = True


        args.resume.write_text(json.dumps(bridge.decoder.checkpoint()), encoding="utf-8")
        resumed = Bridge(args)
        resumed.replay()
        self.assertEqual([frame.seq for frame in resumed.records], [0, 1, 2])
        self.assertEqual(resumed.skipped, 3)
        self.assertEqual(len(load_json(args.json)["records"]), 3)

    def test_binary_resume_continues_without_duplicates(self):
        args = self.args()
        args.resume = self.dir / "state.json"
        first = Bridge(args)
        first.replay()
        args.allow_resync = True
        resumed = Bridge(args)
        resumed.replay()
        self.assertEqual([frame.seq for frame in resumed.records], [0, 1, 2])
        self.assertEqual(resumed.skipped, 3)

    def test_empty_metric_mask_is_not_a_zero_measurement(self):
        args = self.args()
        args.input = self.dir / "empty_metrics.json"
        doc = copy.deepcopy(load_json(self.dir / "input.json"))
        doc["records"] = [doc["records"][0]]
        doc["records"][0]["seq"] = 0
        doc["records"][0]["metrics"] = {}
        write_json_atomic(args.input, doc)
        bridge = Bridge(args)
        bridge.replay()
        self.assertEqual(bridge.records[0].metrics, {})
        self.assertEqual(load_json(args.json)["records"][0]["metrics"], {})

    def test_json_replay_verifies_provenance_first(self):
        path = self.dir / "input.json"
        doc = json.loads(path.read_text(encoding="utf-8"))
        doc["source"]["sha256"] = "0" * 64
        path.write_text(json.dumps(doc), encoding="utf-8")
        args = self.args()
        args.input = path
        with self.assertRaisesRegex(TelemetryError, "sha256"):
            Bridge(args).replay()


class DashboardTests(unittest.TestCase):
    def test_single_file_no_external_dependencies_and_js_syntax(self):
        html = (TOOLS / "dashboard.html").read_text(encoding="utf-8")
        self.assertNotIn("<script src=", html)
        self.assertNotIn("http://", html)
        self.assertNotIn("https://", html)
        self.assertNotIn("innerHTML", html)
        script = html.split("<script>", 1)[1].split("</script>", 1)[0]
        node = subprocess.run(["node", "--check", "-"], input=script, text=True,
                              capture_output=True)
        if node.returncode:
            self.fail(node.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
