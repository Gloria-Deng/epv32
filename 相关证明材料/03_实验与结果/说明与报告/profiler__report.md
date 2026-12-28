# EPV32 real-time profiler

## Reproduce (from repository root)

```bash
# Checks CRC, every byte split, truncation, bad sequence, resume, provenance and JS syntax.
python 02_验证与工具/tools/profiler/live_bridge.py --selftest

# Deterministic fixture: SYNTHETIC, not a board measurement.
python 02_验证与工具/tools/profiler/fixture.py --output 03_实验与结果/results/profiler/synthetic.bin --json 03_实验与结果/results/profiler/fixture.json --activity 03_实验与结果/results/profiler/activity.json --frames 12

# Replay and serve the dashboard; open http://127.0.0.1:8765/ (Ctrl-C stops).
python 02_验证与工具/tools/profiler/live_bridge.py replay 03_实验与结果/results/profiler/synthetic.bin --json 03_实验与结果/results/profiler/live.json --activity 03_实验与结果/results/profiler/activity.json --serve

# Strict JSON replay (source path and SHA-256 are rechecked before display).
python 02_验证与工具/tools/profiler/live_bridge.py replay 03_实验与结果/results/profiler/fixture.json --json 03_实验与结果/results/profiler/live.json --activity 03_实验与结果/results/profiler/activity.json --serve

# Optional real serial input. pyserial is needed ONLY for this mode.
python -m pip install pyserial
python 02_验证与工具/tools/profiler/live_bridge.py serial --port-device COM5 --baud 115200 --raw-log 03_实验与结果/results/profiler/uart.bin --json 03_实验与结果/results/profiler/live.json --activity 03_实验与结果/results/profiler/activity.json --hardware-live --serve
```

Do not open `dashboard.html` through `file://`: the same-origin bridge supplies `/api/records` and `/api/activity`, and rejects stale provenance with HTTP 422. The page then clears itself. There are no CDNs, frameworks, fonts or remote assets.

### Synthetic sample (clearly not measured)

`03_实验与结果/results/profiler/synthetic.bin` is 12 × 70 = 840 bytes; SHA-256 `edcf921b1b4ff64baa35e920e5952bb4420d3d0174762f5c88f644d3e4b6259d`. It alternates scalar/EPV/trap. Frame 1 is **SYNTHETIC**: `seq=0, mode=0, layer=1, cycles=1000, instret=700, epv_mem_cycles=0, mac_ops=0, stall_cycles=40, active_lanes=0, total_lanes=16, top1=0, logits=[11,-7,3,-1], power_mw=250`; `hardware_live=false`. These are test values, not performance or power claims.

## Wire and evidence contract

Telemetry v1 is little-endian: `D3 9A | version=1 | flags=0 | seq:u16 | length=60 | payload[60] | CRC16-CCITT-FALSE:u16`. CRC covers bytes 2–67; the check value for `123456789` is `0x29B1`. The payload begins with mode (`0=scalar, 1=EPV, 2=trap`), layer and a 10-bit valid-metric mask. Unsigned counters and power are u32; four logits are signed int32. The last three payload bytes explicitly encode hardware-live, synthetic and activity-valid flags. Unavailable metrics are omitted, never replaced by zero. Python and `01_设计源码/sw/demo/telemetry_fmt.h` use the same offsets and CRC.

The bridge accepts arbitrary fragments, rejects bad checksums/headers, truncation at EOF, duplicate/out-of-order sequences and unseen gaps. `--resume state.json` stores the next expected u16 sequence; `--allow-resync` permits only an already-seen prefix when replay restarts. Replay input can be binary or strict JSON.

Strict telemetry JSON uses schema `epv32-telemetry-v1` and carries `source.path` plus `source.sha256` for the exact binary. Every displayed metric belongs to a record under that verified source envelope. Every request re-hashes the file; records and derived ratios fail closed on missing provenance, changed bytes, non-finite values or sequence discontinuity.

## VRF activity JSON

Schema `epv-vrf-activity-v1` requires the same explicit `hardware_live` and `synthetic` booleans, verified `source.path`/`source.sha256`, and:

```json
{
  "schema": "epv-vrf-activity-v1",
  "source": {"path": "absolute/path/to/capture.bin", "sha256": "64 lowercase hex characters"},
  "hardware_live": false,
  "synthetic": true,
  "status": "SYNTHETIC FIXTURE; NOT MEASURED",
  "layers": [{"layer": 1, "name": "conv", "registers": [
    {"reg": 0, "lanes": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]}
  ]}]
}
```

Each register has exactly 16 signed-int8 lanes (`-128..127`), and register IDs are `0..31`. An optional `ir_source` separately identifies an AutoTile model. No VCD fixture was present in this worktree. `fixture.py --ir 03_实验与结果/results/opt/autotile/models/kws_smoke.json --output ... --json ... --activity ...` therefore imports the real IR topology/weights as a **static register map**, with `source_kind=autotile-ir-static` and `hardware_live=false`; it is not execution activity. A VCD/register-write trace importer remains future work.

The roofline x-axis is MAC operations per EPV memory-cycle and y-axis is MAC operations per core cycle. The memory roof assumes one operation per memory-cycle; the compute roof defaults to a **user-set model ceiling of 4 MAC/cycle**, not a measured maximum. Neither roof substitutes for missing telemetry.

## Verification status

`--selftest` passed 18 tests (0 skipped); details are in `selftest.json`. The selftest also contains an optional C/Python known-vector, CRC, encode/decode and fragmentation parity check; it reports `not_run` here because no host C compiler is installed. Dashboard verification: serve the synthetic replay, confirm the sequence ribbon and all five Canvas panels render, check `hardware-live false`, then alter the source binary and confirm the bridge returns HTTP 422 and the page clears to `UNVERIFIED`. Serial transport, firmware counter instrumentation, real power measurement and hardware-live VRF capture remain manual/integration work; no FPGA was burned and no RTL/main flow was changed.
