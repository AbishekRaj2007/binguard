#!/usr/bin/env bash
# Launch inside the Raspberry Pi desktop's terminal emulator.
set -u
cd "$(dirname "$0")/.." || exit 1
bash pi/demo.sh
status=$?
printf '\nDemo exit status: %s. Press Enter to close this window.\n' "$status"
read -r _
exit "$status"
