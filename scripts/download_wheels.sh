#!/usr/bin/env bash
# Download every wheel the Raspberry Pi needs (Linux aarch64) into ./wheels,
# so `bash pi/setup_pi.sh --offline` works with NO internet on hackathon day.
# Runs on a laptop (macOS / Linux / WSL / Git-Bash) with internet:
#     bash scripts/download_wheels.sh              # Python 3.11 (Raspberry Pi OS Bookworm)
#     PY_VER=3.13 bash scripts/download_wheels.sh  # Raspberry Pi OS Trixie
# Then copy the whole repo (including wheels/, ~300 MB) to the Pi by USB stick or scp.
#
# Why two steps: `pip download --platform` evaluates dependency markers for the *laptop's* OS
# (e.g. it would want macOS-only coremltools). So we first resolve the exact dependency set for
# Linux aarch64 with `uv pip compile`, then download exactly those files with --no-deps.
set -euo pipefail
cd "$(dirname "$0")/.."
PY_VER="${PY_VER:-3.11}"
if [ -x .venv/bin/python ]; then PY=.venv/bin/python
elif [ -x .venv/Scripts/python.exe ]; then PY=.venv/Scripts/python.exe
else PY=python3; fi

if command -v uv >/dev/null 2>&1; then UV=uv
else
  "$PY" -m pip install --quiet uv
  UV="$PY -m uv"
fi

mkdir -p wheels
LOCK="wheels/requirements-pi-py${PY_VER}.lock.txt"
echo "== resolving requirements-pi.txt for Linux aarch64, Python $PY_VER"
$UV pip compile requirements-pi.txt requirements-slides.txt --python-platform aarch64-manylinux_2_28 \
    --python-version "$PY_VER" --no-header --no-annotate --quiet -o "$LOCK"

echo "== downloading $(grep -c '==' "$LOCK") pinned packages"
PLAT=(--extra-index-url https://download.pytorch.org/whl/cpu --python-version "$PY_VER" --implementation cp --abi "cp${PY_VER/./}" --abi abi3 --abi none
      --platform manylinux_2_28_aarch64 --platform manylinux_2_27_aarch64
      --platform manylinux_2_17_aarch64 --platform manylinux2014_aarch64 --platform any)
if ! "$PY" -m pip download --quiet --dest wheels --no-deps --only-binary=:all: "${PLAT[@]}" -r "$LOCK"; then
  echo "== some packages have no aarch64/pure wheel; fetching one by one (pure-Python sdists get built)"
  grep '==' "$LOCK" | sed 's/[[:space:]]*;.*//' | while read -r req; do
    "$PY" -m pip download --quiet --dest wheels --no-deps --only-binary=:all: "${PLAT[@]}" "$req" 2>/dev/null \
      || { echo "   building wheel for $req"; "$PY" -m pip wheel --quiet --no-deps -w wheels "$req"; }
  done
fi
echo
echo "$(ls wheels/*.whl | wc -l | tr -d ' ') wheels, $(du -sh wheels | cut -f1) in ./wheels"
echo "On the Pi:  bash pi/setup_pi.sh --offline"
