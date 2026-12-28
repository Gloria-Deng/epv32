"""Run the endpoint and original trigger on EPV32, with audio features on PYNQ ARM."""

import argparse
import json
from pathlib import Path
import struct
from time import perf_counter

import numpy as np

from demo_worker import infer_keyword
from endpoint_int8 import propose_events
from kws_data import TARGET_CLASS, StreamingLogMel, features_from_pcm
from merge_reply_events import merge
from pynq import Clocks, MMIO, Overlay
from run_epv32 import ContinuousPort, SHARED_FIRMWARE_ID, load_firmware
from stream_features import command_windows, endpoint_stream

KWS_REPLY = 18
KWS_VERIFY = 19


def score_endpoints(port, features):
    rows = features.reshape(-1, 64)
    pieces = []
    cycles = 0
    for offset in range(0, len(rows), 8):
        request = rows[offset:offset + 8]
        port.submit(request.tobytes().ljust(512, b"\0"), {}, KWS_REPLY, 0x7fffffff)
        values = port.input_words[0x208 // 4:0x22c // 4]
        cycles += int(values[0])
        pieces.append(np.array(values[1:1 + len(request)], dtype=np.uint32).view(np.int32))
    return np.concatenate(pieces).reshape(len(features), 3).max(axis=1), cycles


def verify_keyword(port, features):
    port.submit(features, {}, KWS_VERIFY, 0x7fffffff)
    cycles, *words = port.input_words[0x208 // 4:0x218 // 4].tolist()
    return struct.unpack("<12b", struct.pack("<3I", *words)), cycles


def replay(wav, port, choice, raw_result):
    counts = dict(endpoint_cycles=0, keyword_cycles=0, trigger_cycles=0)
    started = perf_counter()

    def score(features):
        value, spent = score_endpoints(port, features)
        counts["endpoint_cycles"] += spent
        return value

    times, margins, energy = endpoint_stream(wav, score)
    endpoint_seconds = perf_counter() - started
    coarse = times[times % 250 == 0]
    peaks, strength, _ = propose_events(times, margins, ())
    proposals = peaks[strength >= choice["add_at"]]
    relevant = set(proposals)
    frontend = StreamingLogMel(4000, True)
    original, accepted, scores, coarse_scores = [], [], [], []
    for sample, pcm in command_windows(wav, np.union1d(coarse, proposals)):
        time = sample // 16
        if time % 250 == 0:
            features = frontend.features(sample, pcm).tobytes()
            reply = infer_keyword(port, features, False, event_trigger=True, reset_event=time == 1000)
            raw = reply["scores"]
            counts["keyword_cycles"] += reply["cycles"]
            counts["trigger_cycles"] += reply["event_cycles"]
            coarse_scores.append(raw)
            if reply["event_fired"]:
                original.append(time)
        else:
            raw, cycles = verify_keyword(port, features_from_pcm(pcm, True).tobytes())
            counts["keyword_cycles"] += cycles
        if time in relevant:
            scores.append(raw)
            other = max(raw[:TARGET_CLASS] + raw[TARGET_CLASS + 1:])
            if raw[TARGET_CLASS] - other >= choice["agree_at"]:
                accepted.append(time)
    original = np.array(original, dtype=np.int64)
    _, _, support = propose_events(times, margins, original)
    out, suppressed = merge(original[support >= choice["keep_at"]], accepted, energy)
    np.savez_compressed(raw_result, times=times, margins=margins, coarse=coarse, coarse_scores=coarse_scores,
                        proposals=proposals, proposal_scores=scores)
    return dict(original_ms=original.tolist(), merged_ms=out.tolist(), suppressed=suppressed, windows=len(coarse),
                endpoints=len(times), proposal_count=len(proposals), admitted_count=len(accepted), **counts,
                endpoint_seconds=endpoint_seconds, board_seconds=perf_counter() - started)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--wav", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--scores", type=Path, required=True)
    args = p.parse_args()
    folder = args.folder
    overlay = Overlay(str(folder / "epv32_pynq.bit"))
    mapping = overlay.mem_dict.get("epv_input") or overlay.ip_dict["epv_input"]
    port = MMIO(mapping["phys_addr"], mapping["addr_range"], device=overlay.device)
    if port.read(0x248) != SHARED_FIRMWARE_ID:
        raise RuntimeError("Reply replay requires the shared PYNQ overlay")
    load_firmware(overlay.epv_control, port, (folder / "reply.bin").read_bytes())
    choice = json.loads((folder / "selection.json").read_text(encoding="utf-8"))
    result = replay(args.wav, ContinuousPort(overlay.epv_control, port), choice, args.scores)
    result["clock_mhz"] = Clocks.fclk0_mhz
    args.out.write_text(json.dumps(result, ensure_ascii=True) + "\n", encoding="utf-8")
    print(f"Reply replay {result['windows']} windows, {result['endpoints']} endpoints, "
          f"{len(result['original_ms'])} original / {len(result['merged_ms'])} joined", flush=True)


if __name__ == "__main__":
    main()
