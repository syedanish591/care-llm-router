#!/bin/bash
# A7 steps 7-9, unattended and resumable: fresh collection -> single certification -> single test evaluation.
cd "$(dirname "$0")/../.." || exit 1
export OMP_NUM_THREADS=1
PY=/usr/local/bin/python3
ATTR="Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_015u4uXBZouGGXcqva6bx3mv"
[ -f research/9_text/FROZEN ] || { echo "STOP: not frozen"; exit 1; }
echo "== $(date) fresh text collection"
$PY research/9_text/collect_text.py --set main || { echo "STOP: collection failed"; exit 1; }
if [ ! -f artifacts_v5t/text_certificates.joblib ]; then
  echo "== $(date) single text certification"
  $PY research/9_text/certify_text.py || { echo "STOP: certification failed"; exit 1; }
  git add -f artifacts_v5t/text_thresholds.json artifacts_v5t/text_certificates.joblib research/9_text/results research/REGISTRY.md
  git commit -q -m "v5t: single certification of text answers on the fresh calibration set

$ATTR" && git tag v5t-certified
fi
C=$(git rev-list -n 1 v5t-certified)
if [ ! -f research/9_text/results/T2_text_main.csv ]; then
  echo "== $(date) single text test evaluation (certificate commit $C)"
  $PY research/9_text/evaluate_text.py --certificate-commit "$C" || { echo "STOP: evaluation failed"; exit 1; }
  git add research/9_text/results research/REGISTRY.md
  git commit -q -m "v5t: single evaluation of text answers on the fresh test set

$ATTR"
fi
echo "== $(date) TEXT_PIPELINE_DONE"
