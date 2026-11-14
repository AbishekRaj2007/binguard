#!/usr/bin/env bash
# Run in a terminal on the Pi HDMI desktop for the sample-image demonstration.
set -euo pipefail
cd "$(dirname "$0")/.."

if [ ! -x .venv/bin/python ]; then
  echo 'Missing .venv; run bash pi/setup_pi.sh first.' >&2
  exit 1
fi

.venv/bin/python tasks.py demo
printf '\nBINguard Raspberry Pi 5 sample results (Wet / Dry)\n'
.venv/bin/python - <<'PY'
import json
from pathlib import Path

for name in ('recommended', 'accurate', 'fast'):
    data = json.loads((Path('outputs/demo') / name / 'benchmark.json').read_text())
    acc = data['accuracy']
    print(f"{name:12} {acc['correct']:2}/{acc['total']} correct  "
          f"median {data['latency_ms']['median']:6.2f} ms  "
          f"peak RAM {data['memory_mb']['peak_rss']:5.1f} MB  "
          f"low confidence {acc['low_confidence']}")
print('Full report: outputs/demo/results.md')
print('Annotated images: outputs/demo/annotated/')
PY
