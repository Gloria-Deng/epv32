"""Deterministic SYNTHETIC fixture generator; not a hardware measurement."""
from __future__ import annotations

import argparse
from pathlib import Path

from codec import Frame, decode, encode, provenance, records_json, sha256_bytes, write_json_atomic


def synthetic_frames(count: int, start_seq: int = 0) -> list[Frame]:
    frames = []
    for index in range(count):
        seq = (start_seq + index) & 0xFFFF
        mode = (0, 1, 2)[index % 3]
        layer = index // 3 + 1
        cycles = 1000 + index * 317
        instret = 700 + index * 83
        epv_mem = 0 if mode != 1 else 120 + index * 7
        mac = 0 if mode != 1 else 4096 * (index + 1)
        active = 0 if mode == 0 else 16
        frames.append(Frame(
            mode=mode, layer=layer, seq=seq, hardware_live=False, synthetic=True,
            activity_valid=True,
            metrics={"cycles": cycles, "instret": instret, "epv_mem_cycles": epv_mem,
                     "mac_ops": mac, "stall_cycles": 40 + index * 3,
                     "active_lanes": active, "total_lanes": 16, "top1": index % 4,
                     "logits": [11 + index, -7, 3, -1 - index],
                     "power_mw": 250 + mode * 80 + index * 5}))
    return frames


def ir_activity(ir_path: Path, stream_path: Path) -> dict:
    """Static AutoTile weights as lane occupancy, explicitly NOT execution activity.

    No repository VCD exists. This fallback imports a real IR fixture's layer
    topology and signed weights, preserving its separate path+sha256 provenance.
    """
    import sys
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root))
    from tools.autotile.parser import load_model
    model = load_model(str(ir_path), str(root))
    layers = []
    for index, layer in enumerate(model.graph.layers):
        weights = layer.weights
        registers = []
        for reg in range(min(8, (len(weights) + 15) // 16)):
            values = weights[reg * 16:(reg + 1) * 16]
            values += [0] * (16 - len(values))
            registers.append({"reg": reg, "lanes": values})
        layers.append({"layer": index + 1, "name": layer.name, "registers": registers})
    return {"schema": "epv-vrf-activity-v1", "source": provenance(stream_path),
            "ir_source": provenance(ir_path), "synthetic": False, "hardware_live": False,
            "status": "STATIC AUTOTILE IR WEIGHT MAP; NOT MEASURED VRF ACTIVITY",
            "source_kind": "autotile-ir-static", "layers": layers}


def generate(binary: Path, output: Path, activity: Path, count: int,
             start_seq: int = 0, ir: Path | None = None) -> dict:
    frames = synthetic_frames(count, start_seq)
    stream = b"".join(encode(frame) for frame in frames)
    binary.parent.mkdir(parents=True, exist_ok=True)
    binary.write_bytes(stream)
    source = provenance(binary)
    # Exercise the actual decoder before publishing evidence.
    decoded = [decode(stream[offset:offset + 70]) for offset in range(0, len(stream), 70)]
    if decoded != frames:
        raise RuntimeError("fixture codec round-trip failed")
    doc = records_json(frames, source)
    write_json_atomic(output, doc)
    if ir:
        activity_doc = ir_activity(ir, binary)
    else:
        # Explicitly synthetic activity, shaped like a 16-lane VRF snapshot.
        registers = [{"reg": reg, "lanes": [((seq + reg * 3 + lane * 7) % 255) - 128
                                             for lane in range(16)]}
                     for seq, reg in enumerate(range(8))]
        layers = [{"layer": index % 3 + 1, "name": f"synthetic_layer_{index % 3 + 1}",
                   "registers": registers} for index in range(count)]
        activity_doc = {"schema": "epv-vrf-activity-v1", "source": source,
                        "synthetic": True, "hardware_live": False,
                        "status": "SYNTHETIC FIXTURE; NOT MEASURED", "source_kind": "synthetic",
                        "layers": layers}
    write_json_atomic(activity, activity_doc)
    return {"frames": len(frames), "bytes": len(stream), "sha256": sha256_bytes(stream),
            "json": str(output.resolve()), "activity": str(activity.resolve())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="binary stream")
    parser.add_argument("--json", type=Path, required=True, help="strict replay JSON")
    parser.add_argument("--activity", type=Path, required=True, help="VRF activity JSON")
    parser.add_argument("--frames", type=int, default=12)
    parser.add_argument("--start-seq", type=int, default=0)
    parser.add_argument("--ir", type=Path, help="existing AutoTile model JSON (static map)")
    args = parser.parse_args()
    if not 1 <= args.frames <= 65536 or not 0 <= args.start_seq <= 65535:
        parser.error("frames must be 1..65536 and start-seq must be 0..65535")
    result = generate(args.output, args.json, args.activity, args.frames, args.start_seq, args.ir)
    print(f"SYNTHETIC: {result['frames']} frames, {result['bytes']} bytes, sha256={result['sha256']}")


if __name__ == "__main__":
    main()
