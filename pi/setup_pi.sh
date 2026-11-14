#!/usr/bin/env bash
# Raspberry Pi 5 setup (64-bit Raspberry Pi OS, aarch64). Run from the repo root:
#     bash pi/setup_pi.sh            # online: pip install from requirements-pi.txt
#     bash pi/setup_pi.sh --offline  # no internet: install from ./wheels (see scripts/download_wheels.sh)
# Online install automatically falls back to ./wheels if PyPI is unreachable.
set -euo pipefail
cd "$(dirname "$0")/.."
MODE="${1:-auto}"

arch="$(uname -m)"
if [ "$arch" != "aarch64" ] && [ "$arch" != "arm64" ]; then
  echo "WARNING: this is '$arch', not aarch64. ExecuTorch needs 64-bit Raspberry Pi OS." >&2
  echo "         Check with: uname -m   (should print aarch64)" >&2
fi

PY=""
for c in python3.12 python3.11 python3.13 python3; do
  if command -v "$c" >/dev/null 2>&1; then
    v="$("$c" -c 'import sys;print(f"{sys.version_info[0]}.{sys.version_info[1]}")')"
    case "$v" in 3.11|3.12|3.13) PY="$c"; break;; esac
  fi
done
if [ -z "$PY" ]; then
  echo "Need Python 3.11-3.13 (Raspberry Pi OS Bookworm has 3.11, Trixie has 3.13)." >&2
  echo "Try: sudo apt update && sudo apt install -y python3 python3-venv python3-pip" >&2
  exit 1
fi
echo "Using $PY ($($PY --version))"

if [ ! -x .venv/bin/python ]; then
  "$PY" -m venv .venv || { echo "venv failed. Run: sudo apt install -y python3-venv" >&2; exit 1; }
fi
PIP=".venv/bin/python -m pip"

install_offline() {
  if [ ! -d wheels ] || [ -z "$(ls wheels/*.whl 2>/dev/null)" ]; then
    echo "No wheels/ folder. On a laptop with internet run: bash scripts/download_wheels.sh" >&2
    exit 1
  fi
  echo "Installing from ./wheels (offline)"
  $PIP install --no-index --find-links wheels -r requirements-pi.txt
}

if [ "$MODE" = "--offline" ]; then
  install_offline
else
  if $PIP install --upgrade pip && $PIP install -r requirements-pi.txt; then
    echo "Installed from PyPI"
  else
    echo "Online install failed -> trying offline wheels" >&2
    install_offline
  fi
fi

.venv/bin/python - <<'PYEOF'
import platform
from importlib.metadata import version
from executorch.runtime import Runtime
Runtime.get()
print("OK  executorch", version("executorch"), "| torch", version("torch"), "|", platform.machine())
PYEOF

# Optional: performance governor gives stable latency numbers (resets on reboot).
if [ -w /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor ] || command -v sudo >/dev/null; then
  echo "Tip: for stable timings run:  echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor"
fi
echo
echo "Setup done. Next:  .venv/bin/python tasks.py test  &&  .venv/bin/python tasks.py demo"
