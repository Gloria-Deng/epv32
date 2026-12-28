"""Resolve the runtime selection stored beside each published overlay."""

# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
from dataclasses import asdict, dataclass
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class ReleaseConfig:
    name: str
    overlay_dir: Path
    input_size: int
    reference_model: Path
    prefer_resident: bool
    image_model: str
    configured: bool

    @classmethod
    def resolve(cls, overlay_dir, default_input_size=8, default_reference_model=None,
                default_prefer_resident=True):
        directory = Path(overlay_dir).resolve() if overlay_dir is not None else None
        metadata_path = directory / "weight_buffer.json" if directory is not None else None
        metadata = {}
        if metadata_path is not None and metadata_path.is_file():
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        reference = metadata.get("reference_model", default_reference_model)
        if reference is None:
            reference = ROOT / "03_实验与结果/results/bench/cifar_mean_20261204"
        reference_path = Path(reference)
        if not reference_path.is_absolute():
            reference_path = ROOT / reference_path
        input_size = int(metadata.get("input_size", default_input_size))
        return cls(
            name=metadata.get("target", directory.name if directory is not None else "default"),
            overlay_dir=directory,
            input_size=input_size,
            reference_model=reference_path.resolve(),
            prefer_resident=bool(metadata.get("prefer_resident", default_prefer_resident)),
            image_model=metadata.get("image_model", "image10" if input_size > 8 else "image"),
            configured=all(key in metadata for key in
                           ("input_size", "reference_model", "prefer_resident", "image_model")),
        )

    def as_dict(self):
        return asdict(self)


def load_release_config(overlay_dir, default_input_size=8, default_reference_model=None,
                        default_prefer_resident=True):
    return ReleaseConfig.resolve(
        overlay_dir, default_input_size, default_reference_model, default_prefer_resident).as_dict()


def resolve(overlay_dir, **defaults):
    return ReleaseConfig.resolve(overlay_dir, **defaults)
