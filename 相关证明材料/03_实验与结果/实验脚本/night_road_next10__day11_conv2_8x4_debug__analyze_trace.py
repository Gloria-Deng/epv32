#!/usr/bin/env python3
"""Explain the first 8x4 divergence from the captured VMAC and layer results."""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def words(value: int) -> list[int]:
    return [(value >> (32 * i)) & 0xFFFFFFFF for i in range(4)]


def s32(value: int) -> int:
    return value if value < 2**31 else value - 2**32


def s8(value: int) -> int:
    return value if value < 128 else value - 256


def main() -> None:
    baseline = json.loads((HERE / "baseline/layers.json").read_text(encoding="utf-8"))
    candidate = json.loads((HERE / "candidate/layers.json").read_text(encoding="utf-8"))
    comparison = json.loads((HERE / "comparison.json").read_text(encoding="utf-8"))
    events = []
    for line in (HERE / "candidate/svb_trace.csv").read_text(encoding="utf-8").splitlines():
        if line.startswith("V,"):
            _, active, pc, activation, old, weight, result = line.split(",")
            events.append((pc, int(activation, 16), int(old, 16), int(weight, 16), int(result, 16)))
    if len(events) < 4 * 9 * 16:
        raise RuntimeError("VMAC trace does not cover four q iterations")
    events = events[:4 * 9 * 16]

    bias = [s32(value) for value in words(events[0][2])]
    reference = {(pixel, lane): bias[lane] for pixel in range(16, 32) for lane in range(4)}
    first_input = None
    first_mac = None
    first_state = {}
    for q in range(4):
        for tap in range(9):
            ky, kx = divmod(tap, 3)
            for offset, pixel in enumerate(range(16, 32)):
                pc, activation, old, weight, result = events[q * 9 * 16 + tap * 16 + offset]
                dy, dx = divmod(pixel, 8)
                iy, ix = ky + dy, kx + dx
                expected_activation = sum(
                    (baseline["l1"][(iy * 10 + ix) * 16 + q * 4 + lane] & 0xFF) << (8 * lane)
                    for lane in range(4))
                if activation != expected_activation and first_input is None:
                    first_input = {"q": q, "tap": tap, "pixel": pixel, "pc": pc,
                                   "actual": activation, "expected": expected_activation}
                old_words, weight_words, result_words = words(old), words(weight), words(result)
                calculated = []
                for lane in range(4):
                    dot = sum(s8((activation >> (8 * k)) & 0xFF) *
                              s8((weight >> (8 * (lane * 4 + k))) & 0xFF) for k in range(4))
                    calculated.append((s32(old_words[lane]) + dot) & 0xFFFFFFFF)
                if calculated != result_words and first_mac is None:
                    first_mac = {"q": q, "tap": tap, "pixel": pixel, "pc": pc}
                for lane in range(4):
                    if pixel not in first_state and s32(old_words[lane]) != reference[pixel, lane]:
                        first_state[pixel] = {
                            "q": q, "tap": tap, "channel": lane, "pc": pc,
                            "actual_old": s32(old_words[lane]),
                            "expected_old": reference[pixel, lane]}
                    reference[pixel, lane] = s32(
                        (reference[pixel, lane] +
                         sum(s8((activation >> (8 * k)) & 0xFF) *
                             s8((weight >> (8 * (lane * 4 + k))) & 0xFF) for k in range(4))) & 0xFFFFFFFF)

    p16 = first_state[16]
    p31 = first_state[31]
    p31_after_q0 = reference[31, 0]  # overwritten below by a dedicated replay
    # Replay only q0 for p31 to prove that p16 inherited p31's final value.
    p31_q0 = bias[0]
    for tap in range(9):
        _, activation, _, weight, _ = events[tap * 16 + 15]
        p31_q0 = s32((p31_q0 + sum(s8((activation >> (8 * k)) & 0xFF) *
                                      s8((weight >> (8 * k)) & 0xFF) for k in range(4))) & 0xFFFFFFFF)

    generated = (HERE / "candidate_original.c").read_text(encoding="utf-8").splitlines()
    def snippet(first: int, last: int) -> dict:
        return {"first_line": first, "last_line": last,
                "text": "\n".join(generated[first - 1:last])}

    report = {
        "input_sha256": comparison["input_sha256"],
        "trace_events_checked": len(events),
        "first_input_mismatch": first_input,
        "first_mac_arithmetic_mismatch": first_mac,
        "first_state_divergence": first_state,
        "p16_inherited_p31_q0_final": {
            "p16_actual_old": p16["actual_old"], "p31_q0_final": p31_q0,
            "equal": p16["actual_old"] == p31_q0},
        "p31_slot14_first_bad_reload": p31,
        "generated_code": {
            "q_loop_and_tap0_weight_spill": snippet(476, 511),
            "p16_first_use_without_reload": snippet(511, 530),
            "p31_slot14_reload": snippet(568, 573),
            "fixed_registers": {"weight": 16, "multiplier": 17, "bias": 18},
            "spill_slots": {"p31": 14, "p16": 15, "bytes": 256, "tail_bytes": 16},
        },
        "layer_comparison": comparison["comparisons"],
        "score_values": comparison["score_values"],
        "conclusion": (
            "The static allocator models one pass through the q loop but not its back edge. "
            "At q=1 tap=0, p16 is used from v15 although v15 physically holds p31 from the previous q. "
            "The generated SVB(v16,224) before the weight reload overwrites p31's slot14 with the weight vector. "
            "Inputs and VMAC arithmetic are correct; the first error is loop-carried register/spill state."
        ),
    }
    (HERE / "root_cause.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in
                      ("trace_events_checked", "first_input_mismatch", "first_mac_arithmetic_mismatch",
                       "first_state_divergence", "p16_inherited_p31_q0_final", "conclusion")},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
