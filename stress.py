"""Per-folder stress entry: `python stress.py [tier] [extra...]` delegates to the Universal Stress Framework."""
from __future__ import annotations
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TF = ROOT / "Novium Test framework"
SUITE = "virt"

def main(argv: list[str] | None = None) -> int:
    import subprocess
    argv = list(argv if argv is not None else sys.argv[1:])
    tier = argv.pop(0) if argv and argv[0] in ("quick", "standard", "ruthless", "apocalypse") else "quick"
    cmd = [sys.executable, "-m", "novium_stress", "--tier", tier]
    if SUITE and "--only" not in argv:
        cmd += ["--only", SUITE]
    cmd += argv
    env = dict(os.environ)
    print(f"[stress:{SUITE or 'workspace'}] running: {' '.join(cmd)}  (cwd={TF})")
    try:
        return int(subprocess.run(cmd, cwd=TF, env=env).returncode)
    except Exception as exc:
        print(f"stress delegation failed: {exc}", file=sys.stderr)
        return 1

if __name__ == "__main__":
    raise SystemExit(main())
