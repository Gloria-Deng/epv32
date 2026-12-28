"""兼容旧 tools/autotile/flow 包名的导入入口，不复制或移动任何材料。"""
import importlib.machinery
import importlib.util
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent


def _add_paths():
    for path in (
        HERE,
        BASE / "流程脚本",
        BASE / "参考模型",
        BASE / "板卡构建",
        BASE / "编译器AutoTile",
        BASE / "性能分析Profiler",
        BASE / "测试与自检",
    ):
        text = str(path)
        if text not in sys.path:
            sys.path.insert(0, text)


def _package(name, path):
    if name in sys.modules:
        return sys.modules[name]
    module = types.ModuleType(name)
    module.__path__ = [str(path)]
    module.__package__ = name
    module.__spec__ = importlib.machinery.ModuleSpec(name, None, is_package=True)
    module.__spec__.submodule_search_locations = [str(path)]
    sys.modules[name] = module
    return module


def init():
    _add_paths()
    _package("tools", HERE)
    _package("flow", BASE / "流程脚本")
    if "tools.autotile" not in sys.modules:
        autotile_dir = BASE / "编译器AutoTile"
        spec = importlib.util.spec_from_file_location(
            "tools.autotile",
            autotile_dir / "__init__.py",
            submodule_search_locations=[str(autotile_dir)],
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules["tools.autotile"] = module
        sys.modules.setdefault("autotile", module)
        spec.loader.exec_module(module)