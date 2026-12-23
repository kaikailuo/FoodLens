#!/usr/bin/env bash
# Dry run unless explicitly invoked with --send. Never put the secret on the command line.
set -euo pipefail
: "${L:?set L to the validation artifact directory}" "${DATA:?set DATA to the dataset root}"
if [[ $# -gt 1 || ( $# -eq 1 && $1 != --send ) ]]; then echo "Usage: bash scripts/run_loop_openlux.sh [--send]" >&2; exit 2; fi
python -m scripts.loop_panel --root "$L" --data "$DATA" "$@"
