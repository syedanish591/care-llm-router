#!/bin/bash
# A7: timing dry run on the reserved slice, then development collection (resumable). Unattended.
cd "$(dirname "$0")/../.." || exit 1
export OMP_NUM_THREADS=1
PY=/usr/local/bin/python3
if [ ! -s research/9_text/logs/dry_run_reserved.jsonl ] || [ "$(wc -l < research/9_text/logs/dry_run_reserved.jsonl)" -lt 30 ]; then
  echo "== $(date) timing dry run (reserved slice, no labels)"
  $PY research/9_text/collect_text.py --set reserved || { echo "STOP: dry run failed"; exit 1; }
fi
echo "== $(date) development collection"
$PY research/9_text/collect_text.py --set dev || { echo "STOP: dev collection failed"; exit 1; }
echo "== $(date) DEV_DONE"
