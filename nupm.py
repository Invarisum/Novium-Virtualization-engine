"""Per-folder NUPM entry: `python nupm.py b|r|t|up|i ...` (tiny commands)."""
from __future__ import annotations
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _find_upm() -> Path:
    env = os.environ.get("NOVIUM_UPM_DIR")
    if env:
        candidate = Path(env).expanduser()
        if (candidate / "nupm" / "cli.py").is_file():
            return candidate
    for parent in (HERE, *HERE.parents):
        for candidate in (
            parent / "Novium Universal Package Manager",
            parent / "novium-upm",
        ):
            if (candidate / "nupm" / "cli.py").is_file():
                return candidate
    raise SystemExit(
        "NUPM not found. Set NOVIUM_UPM_DIR to the directory containing nupm/cli.py."
    )


UPM = _find_upm()


def main(argv=None) -> int:
    sys.path.insert(0, str(UPM))
    from nupm.cli import main as nupm_main

    return int(nupm_main(list(argv if argv is not None else sys.argv[1:])))


if __name__ == "__main__":
    raise SystemExit(main())
