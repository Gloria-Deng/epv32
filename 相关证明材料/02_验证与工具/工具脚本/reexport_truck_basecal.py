"""Re-export a trained truck-source model with the base model's calibration set."""

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
import argparse
from pathlib import Path

import numpy as np
import torch

from diagnose_cifar_transfer import raw_images
from train_cifar_multiview import quantize
from train_cifar_quadrants import QuadrantNet, export_candidate, split_indices
from train_cifar_transfer import pixels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--cifar", type=Path, required=True)
    parser.add_argument("--cifar102-train", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    raw, labels = raw_images(args.cifar)
    _, training = split_indices(len(labels))
    cifar = pixels(raw[training[:1536]], 12)
    builtin = pixels(raw[training[:24]], 12)
    del raw
    with np.load(args.cifar102_train) as stored:
        shift_raw = stored["images"]
    rng = np.random.default_rng(20261295)
    shift = pixels(shift_raw[rng.permutation(len(shift_raw))[:512]].transpose(0, 3, 1, 2), 12)
    calibration = torch.cat((cifar, shift))
    net = QuadrantNet(args.candidate / "model.pt", include_mean=True).to(memory_format=torch.channels_last)
    parameters, head = quantize(net, calibration)
    args.out.mkdir(parents=True, exist_ok=True)
    export_candidate(args.out, net, parameters, head, (builtin.numpy(), labels[training[:24]]))
    print(args.out)


if __name__ == "__main__":
    main()
