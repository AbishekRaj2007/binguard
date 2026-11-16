#!/usr/bin/env bash
# Run from the Mac checkout. Copies source and required assets without deleting Pi files.
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
host="${1:-sanjay@namma-ai-pi.local}"
dest="/home/sanjay/binguard"

ssh "$host" "mkdir -p '$dest'"
rsync -av \
  --exclude='/.git/' --exclude='/.venv/' --exclude='/.vscode/' \
  --exclude='/outputs/' --exclude='/feedback/' --exclude='/benchmarks/data/' \
  --exclude='node_modules/' --exclude='__pycache__/' --exclude='*.pyc' \
  --exclude='.DS_Store' --exclude='.env' --exclude='.env.*' \
  "$root/" "$host:$dest/"
printf 'Transferred Binguard to %s:%s\n' "$host" "$dest"
