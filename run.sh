#!/usr/bin/env bash
# Dry-Bin Guard: macOS / Linux / Raspberry Pi wrapper around tasks.py
#   ./run.sh setup | test | export | demo | report | doctor | all
#   ./run.sh triage --images DIR --labels CSV --taxonomy taxonomies/wet_dry.json
set -euo pipefail
cd "$(dirname "$0")"
PY=""
if [ -x .venv/bin/python ]; then PY=.venv/bin/python
else
  for c in python3.12 python3.11 python3.13 python3 python; do
    if command -v "$c" >/dev/null 2>&1; then PY="$c"; break; fi
  done
fi
if [ -z "$PY" ]; then
  echo "Python 3 not found. macOS: brew install python@3.12 | Debian/Pi: sudo apt install python3 python3-venv" >&2
  exit 1
fi
exec "$PY" tasks.py "${@:-all}"
