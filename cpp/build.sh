#!/usr/bin/env bash
# Build cpp/build/drybin_runner against the ExecuTorch wheel installed in .venv (needs cmake + a C++ compiler).
#   macOS: brew install cmake        Raspberry Pi / Debian: sudo apt install -y cmake g++
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
command -v cmake >/dev/null || { echo "cmake not found (macOS: brew install cmake | Pi: sudo apt install -y cmake g++)" >&2; exit 1; }
ET_DIR=$($PY -c "import executorch, os; print(os.path.join(list(executorch.__path__)[0], 'lib', 'cmake', 'executorch'))")

configure() { rm -rf cpp/build; cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release -Dexecutorch_DIR="$ET_DIR" "$@"; }

if ! configure >/tmp/drybin_cmake.log 2>&1; then
  # macOS: Command Line Tools sometimes ship an SDK newer than their own linker understands
  # ("tapi error: unknown architecture arm64e.x1"). Retry with the older SDKs that are installed.
  ok=0
  if [ "$(uname)" = "Darwin" ] && [ -z "${SDKROOT:-}" ]; then
    for sdk in $(ls -d /Library/Developer/CommandLineTools/SDKs/MacOSX[0-9]*.*.sdk 2>/dev/null | sort -rV); do
      echo "default SDK failed; retrying with $(basename "$sdk")"
      if SDKROOT="$sdk" configure >/tmp/drybin_cmake.log 2>&1; then export SDKROOT="$sdk"; ok=1; break; fi
    done
  fi
  if [ "$ok" = 0 ]; then cat /tmp/drybin_cmake.log >&2; exit 1; fi
fi
cmake --build cpp/build -j
echo "built cpp/build/drybin_runner${SDKROOT:+ (SDK $(basename "$SDKROOT"))}"
