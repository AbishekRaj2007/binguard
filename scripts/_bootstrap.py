"""Tiny helper imported by every script.

* puts ``src/`` on ``sys.path`` so ``import drybin`` works without installing
* if a required module is missing, re-runs the script inside ``.venv``
  (creating it with ``python tasks.py setup`` first if needed) instead of crashing
"""
from __future__ import annotations

import importlib.util
import os
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def venv_python() -> Path:
    if platform.system() == "Windows":
        return ROOT / ".venv" / "Scripts" / "python.exe"
    return ROOT / ".venv" / "bin" / "python"


def _missing(modules) -> list[str]:
    return [m for m in modules if importlib.util.find_spec(m) is None]


def ensure(modules=("numpy", "PIL", "torch", "executorch")) -> None:
    missing = _missing(modules)
    if not missing:
        return
    vpy = venv_python()
    in_venv = Path(sys.prefix).resolve() == (ROOT / ".venv").resolve()
    if os.environ.get("DRYBIN_BOOTSTRAPPED") or in_venv:
        # Already inside the venv but still missing modules: install them.
        print(f"[bootstrap] missing {missing} inside venv -> running setup", file=sys.stderr)
        subprocess.check_call([sys.executable, str(ROOT / "tasks.py"), "setup"])
        if _missing(modules):
            sys.exit(f"[bootstrap] still missing {_missing(modules)} after setup. "
                     "See README 'Troubleshooting'.")
        return
    if not vpy.exists():
        print(f"[bootstrap] missing {missing}; creating .venv with `tasks.py setup` ...",
              file=sys.stderr)
        subprocess.check_call([sys.executable, str(ROOT / "tasks.py"), "setup"])
    print(f"[bootstrap] re-running with {vpy}", file=sys.stderr)
    env = dict(os.environ, DRYBIN_BOOTSTRAPPED="1")
    sys.exit(subprocess.call([str(vpy), *sys.argv], env=env))
