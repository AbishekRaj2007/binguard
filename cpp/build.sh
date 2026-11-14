#!/usr/bin/env bash
# Build cpp/build/drybin_runner against the ExecuTorch wheel installed in .venv (needs cmake + a C++ compiler).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
ET_DIR=$($PY -c "import executorch, os; print(os.path.join(list(executorch.__path__)[0], 'lib', 'cmake', 'executorch'))")
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release -Dexecutorch_DIR="$ET_DIR"
cmake --build cpp/build -j
echo "built cpp/build/drybin_runner"
