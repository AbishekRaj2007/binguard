#!/usr/bin/env bash
# Raspberry Pi stand-in: Debian Bookworm + Python 3.11 on linux/arm64 (same as Raspberry Pi OS Bookworm).
#
#   bash docker/smoke_test.sh            # online install via pi/setup_pi.sh (Dockerfile.pi)
#   bash docker/smoke_test.sh --offline  # NO network (--network none), installs only from ./wheels
#                                        # (run scripts/download_wheels.sh first)
#
# Runs the tests + demo inside the container and copies results to outputs/docker_arm64[_offline]/.
# Apple Silicon runs this natively; on x86 you need QEMU once:
#   docker run --privileged --rm tonistiigi/binfmt --install arm64
set -euo pipefail
cd "$(dirname "$0")/.."
IMAGE=python:3.11-slim-bookworm
RUN='.venv/bin/python tasks.py test && .venv/bin/python tasks.py demo && cp -r outputs/demo/. /out/ && echo "ARCH: $(uname -m)"'

if [ "${1:-}" = "--offline" ]; then
  [ -d wheels ] || { echo "No wheels/. Run: bash scripts/download_wheels.sh" >&2; exit 1; }
  OUT="$PWD/outputs/docker_arm64_offline"; mkdir -p "$OUT"
  docker run --rm --platform linux/arm64 --network none -v "$PWD:/src:ro" -v "$OUT:/out" "$IMAGE" bash -c "
    set -e; mkdir /app && tar -C /src --exclude=./.venv --exclude=./.git --exclude=./outputs -cf - . | tar -C /app -xf -
    cd /app && bash pi/setup_pi.sh --offline && $RUN"
else
  OUT="$PWD/outputs/docker_arm64"; mkdir -p "$OUT"
  docker build --platform linux/arm64 -f docker/Dockerfile.pi -t drybin-pi-smoke .
  docker run --rm --platform linux/arm64 -v "$OUT:/out" drybin-pi-smoke bash -c "$RUN"
fi
echo "Results: $OUT/results.md"
