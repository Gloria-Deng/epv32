"""Entry point for `live_bridge.py --selftest` and pytest-compatible tests."""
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
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from codec import encode
from fixture import synthetic_frames
sys.path.insert(0, str(Path(__file__).resolve().parent / "tests"))
import test_profiler


def c_parity() -> dict:
    compiler = next((shutil.which(name) for name in ("cc", "gcc", "clang")
                     if shutil.which(name)), None)
    if not compiler:
        return {"status": "not_run", "reason": "no host C compiler installed"}
    raw = encode(synthetic_frames(2)[0])
    values = ",".join(f"0x{byte:02x}" for byte in raw)
    source = r'''#include <stdio.h>
#include <string.h>
#include "telemetry_fmt.h"
int main(void) {
  unsigned char expected[70]={VALUES};
  epv32_telemetry in={0},out={0}; unsigned char bytes[70];
  if(epv32_t_crc16((const unsigned char*)"123456789",9)!=0x29b1)return 1;
  if(epv32_t_decode(expected,70,&in))return 2;
  if(in.mode!=0||in.layer!=1||in.cycles!=1000||in.mac_ops!=0||in.power_mw!=250||in.logits[0]!=11||in.logits[3]!=-1)return 3;
  epv32_t_encode(bytes,0,&in);
  if(memcmp(bytes,expected,70))return 4;
  epv32_stream_decoder d; epv32_stream_init(&d,0,0);
  for(unsigned i=0;i<70;i++){int r=epv32_stream_feed(&d,expected+i,1,&out);if(i<69&&r!=0)return 5;if(i==69&&r!=1)return 6;}
  if(epv32_stream_finish(&d)||out.instret!=700)return 7;
  expected[20]^=1;if(epv32_t_decode(expected,70,&out)==0)return 8;
  puts("C/Python wire vector, CRC, encode/decode and byte fragmentation match");
  return 0;
}
'''.replace("VALUES", values)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "codec_test.c"
        exe = Path(directory) / ("codec_test.exe" if sys.platform == "win32" else "codec_test")
        path.write_text(source, encoding="utf-8")
        include = ROOT / "01_设计源码/固件运行库"
        built = subprocess.run([compiler, "-std=c11", "-Wall", "-Wextra", "-Werror",
                                "-I", str(include), str(path), "-o", str(exe)],
                               capture_output=True, text=True)
        if built.returncode:
            return {"status": "fail", "compiler": compiler, "stderr": built.stderr}
        ran = subprocess.run([str(exe)], capture_output=True, text=True)
        return {"status": "pass" if ran.returncode == 0 else "fail", "compiler": compiler,
                "stdout": ran.stdout.strip(), "returncode": ran.returncode}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path,
                        default=Path(__file__).resolve().parents[2] / "03_实验与结果/结构化记录/profiler__selftest.json")
    args = parser.parse_args()
    suite = unittest.defaultTestLoader.loadTestsFromModule(test_profiler)
    c_result = c_parity()
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    ok = result.wasSuccessful() and c_result["status"] != "fail"
    failures = [{"test": str(test), "detail": trace} for test, trace in result.failures + result.errors]
    report = {"schema": "epv32-profiler-selftest-v1", "ok": ok,
              "tests": result.testsRun, "failures": failures, "c_parity": c_result,
              "skipped": [str(test) for test, _ in result.skipped],
              "hardware_live": False, "fpga_burned": False,
              "covers": ["CRC", "all byte splits", "truncation", "duplicate sequence",
                         "out-of-order sequence", "gaps", "resume", "sequence wrap",
                         "zero-metric omission", "path+sha256 provenance", "stale source",
                         "missing provenance", "NaN/extra metrics", "replay HTTP gate",
                         "single-file dashboard JS syntax", "AutoTile static IR import"]}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"SELFTEST {'PASS' if ok else 'FAIL'}: {result.testsRun} tests, "
          f"{len(result.skipped)} skipped; C parity={c_result['status']}; report={args.report.resolve()}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
