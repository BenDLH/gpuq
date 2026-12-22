"""
Sets up gpuq's own venv: Python's standard library is all it needs, so no
packages are installed. A .pth file puts this folder on the venv's path,
which is what `python -m gpuq` and the bin/ launchers rely on.

  python bootstrap.py
"""

import subprocess
import sys
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"


def main() -> int:
    if sys.version_info < (3, 10):
        print("gpuq needs Python 3.10 or newer", file=sys.stderr)
        return 1
    if not (VENV / "Scripts" / "python.exe").exists() and not (VENV / "bin" / "python").exists():
        venv.EnvBuilder(with_pip=False).create(VENV)
    python = VENV / "Scripts" / "python.exe"
    if not python.exists():
        python = VENV / "bin" / "python"
    purelib = subprocess.run(
        [str(python), "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    (Path(purelib) / "gpuq.pth").write_text(f"{ROOT}\n", encoding="utf-8")
    print(f"gpuq is ready: {ROOT / 'bin' / 'gpuq.cmd'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
