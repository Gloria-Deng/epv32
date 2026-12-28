"""Repeat the 12x12 single-pass board evaluation with the shipped firmware."""
import argparse
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("E:/codexproject/epv32_cifar102_adaptation_20261205/all_sources.npz"))
    parser.add_argument("--out", type=Path, default=Path("E:/codexproject/epv32_day8_night_shared/board_batch_night12.csv"))
    parser.add_argument("--credential", type=Path)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    command = ["pwsh", "-NoProfile", "-File", str(ROOT / "02_验证与工具/tools/run_shared_inference.ps1"),
               "-HighResolution", "-SinglePass", "-OverlayDirectory", "03_实验与结果/results/pynq_z2/image_night12_wide_vrf_30mhz",
               "-ImageTestPath", str(args.input.resolve()), "-ImageResults", str(args.out.resolve())]
    if args.credential:
        command.extend(["-CredentialPath", str(args.credential.resolve())])
    raise SystemExit(subprocess.call(command, cwd=ROOT))
