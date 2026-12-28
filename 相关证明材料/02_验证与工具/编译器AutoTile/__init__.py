"""EPV-AutoTile source-to-source INT8 compiler for the project's real EPV ISA."""
# _compat_bootstrap
import sys as _sys
from pathlib import Path as _Path
_c = _Path(__file__).resolve().parent.parent / "工具脚本"
if str(_c) not in _sys.path: _sys.path.insert(0, str(_c))
import _compat as _compat_mod
_compat_mod.init()
from .ir import CompileError, Graph, Layer, Model, validate_graph
from .parser import load_model, model_to_dict
from .reference import forward, requant

__all__ = ["CompileError", "Graph", "Layer", "Model", "validate_graph", "load_model",
           "model_to_dict", "forward", "requant"]
