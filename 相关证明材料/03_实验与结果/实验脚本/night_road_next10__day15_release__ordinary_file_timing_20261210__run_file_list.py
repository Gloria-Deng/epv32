"""Run the existing ordinary file entry with a UTF-8 list of input paths."""

from pathlib import Path
import runpy
import sys


if __name__ == "__main__":
    program = Path(sys.argv[1]).resolve()
    paths = Path(sys.argv[-1]).read_text(encoding="utf-8-sig").splitlines()
    sys.path.insert(0, str(program.parent))
    sys.argv = [str(program), *sys.argv[2:-1], *paths]
    runpy.run_path(str(program), run_name="__main__")
