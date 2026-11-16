"""Per-folder NUPM entry: `python nupm.py b|r|t|up|i ...` (tiny commands)."""
from __future__ import annotations
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
def _find_upm() -> Path:
    for p in [HERE, *HERE.parents]:
        c = p / "Novium Universal Package Manager"
        if (c / "nupm" / "cli.py").is_file():
            return c
    return Path(r"C:\Users\uchih\Novium software stack\Novium Universal Package Manager")
UPM = _find_upm()
def main(argv=None) -> int:
    sys.path.insert(0, str(UPM))
    from nupm.cli import main as nupm_main
    return int(nupm_main(list(argv if argv is not None else sys.argv[1:])))
if __name__ == "__main__":
    raise SystemExit(main())
