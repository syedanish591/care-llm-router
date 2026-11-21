#!/bin/bash
# Unattended fresh pipeline (Protocol rev 2, sections 6-9). Safe to re-run: collection resumes; certification and
# evaluation each run once. Order is enforced: collect all -> certify once -> commit the certificate -> evaluate once.
# Start it with:  nohup caffeinate -i research/6_frozen/run_fresh_pipeline.sh > research/6_frozen/logs/pipeline.log 2>&1 &
set -u
cd "$(dirname "$0")/../.." || exit 1
PY=/usr/local/bin/python3
export OMP_NUM_THREADS=1
echo "== $(date) session start"
$PY research/6_frozen/freeze_check.py --probe-only || { echo "STOP: session check failed (see research/6_frozen/logs)"; exit 1; }
$PY -u research/6_frozen/collect_fresh.py --set main || { echo "STOP: collection stopped (progress saved)"; exit 1; }
N_DONE=$(wc -l < research/6_frozen/fresh/rows.jsonl | tr -d ' ')
N_ALL=$(( $(wc -l < research/6_frozen/fresh/processing_order.csv | tr -d ' ') - 1 ))
if [ "$N_DONE" -lt "$N_ALL" ]; then echo "collected $N_DONE / $N_ALL; run again to continue"; exit 0; fi
if [ ! -f artifacts_v5f/care_thresholds.json ]; then
  echo "== $(date) single certification"
  $PY research/6_frozen/certify_fresh.py || { echo "STOP: certification failed"; exit 1; }
  git add artifacts_v5f/care_thresholds.json artifacts_v5f/care_thresholds_pre.json artifacts_v5f/train_report.json \
          research/6_frozen/results/T1_certificates.csv research/6_frozen/results/certify.json research/REGISTRY.md
  git commit -q -m "v5-frozen: single certification on the fresh calibration set

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_015u4uXBZouGGXcqva6bx3mv"
  git tag v5-certified
fi
C=$(git rev-list -n 1 v5-certified)
if [ ! -f research/6_frozen/results/T2_main.csv ]; then
  echo "== $(date) single test evaluation (certificate commit $C)"
  $PY research/6_frozen/evaluate_test.py --certificate-commit "$C" || { echo "STOP: evaluation failed"; exit 1; }
  git add research/6_frozen/results research/REGISTRY.md
  git commit -q -m "v5-frozen: single evaluation on the fresh test set

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_015u4uXBZouGGXcqva6bx3mv"
fi
$PY research/6_frozen/freeze_check.py --probe-only
echo "== $(date) PIPELINE_DONE"
