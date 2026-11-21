#!/bin/bash
# Re-run a research script exactly as it was run originally: inside data/ (where its input CSVs live), with the old
# root-level module names (care_common, care_perm, ...) mapped onto the care_collect package.
#   research/run.sh research/2_early_baselines/compute_cascade.py
#   research/run.sh research/1_collection/care_largecheck.py --probe 3
# Outputs the script writes (CSV/JSON/PNG) land in data/; the copies kept next to each script are the reported ones.
set -e
[ -z "$1" ] && { echo "usage: research/run.sh <script.py> [args]"; exit 1; }
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SCRIPT="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"; shift
PY="${PYTHON:-/usr/local/bin/python3}"; command -v "$PY" >/dev/null || PY=python3
cd "$ROOT/data"
PYTHONPATH="$ROOT:$ROOT/research/compat:$(dirname "$SCRIPT")" exec "$PY" "$SCRIPT" "$@"
