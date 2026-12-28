"""Day-8 batch: rebuild the night 12x12 shared overlay with the widened RTL."""
import subprocess
import sys

from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[4])
PS1 = ROOT + r"\tools\build_shared_inference.ps1"

args = [
    "pwsh", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", PS1,
    "-OutputDirectory", "E:/codexproject/epv32_day8_night_shared",
    "-ImageHighBundle", "03_实验与结果/results/bench/image_cifar102_adaptation_20261205/vehicle_selected", "-ReuseClassifierInput",
    "-FuseConv2RequantRelu", "-PairConv2Chunks", "-WideConv2Tile", "four-rows",
]
sys.exit(subprocess.call(args, cwd=ROOT))
