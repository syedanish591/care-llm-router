#!/bin/bash
# Live view of the text-answer certification runs (read-only; closing this window does NOT stop anything).
cd "$(dirname "$0")/.." || exit 1
while true; do
  clear
  echo "CARE text-answer certification  -  $(date '+%H:%M:%S')"
  echo "(close this window any time; the work keeps running)"
  echo
  if pgrep -f run_dev.sh >/dev/null; then stage="1 of 2: development questions"; st="RUNNING"
  elif pgrep -f research/9_text/run_fresh.sh >/dev/null; then stage="2 of 2: fresh questions, then certification and test"; st="RUNNING"
  else stage="-"; st="NOT RUNNING"; fi
  echo "Status: $st    Stage: $stage"
  d=$(cat research/9_text/dev/dev_rows.jsonl 2>/dev/null | wc -l | tr -d ' ')
  f=$(cat research/9_text/fresh/rows.jsonl 2>/dev/null | wc -l | tr -d ' ')
  echo "Development questions: $d / 1200  ($(( d * 100 / 1200 ))%)"
  echo "Fresh questions:       $f / 2000  ($(( f * 100 / 2000 ))%)"
  if [ "$st" = "NOT RUNNING" ] && [ "$d" -lt 1200 ]; then echo; echo "  -> to resume: double-click 'Resume CARE text collection.command'"; fi
  echo; echo "Latest log lines:"
  if [ "$f" -gt 0 ]; then tail -3 research/9_text/logs/fresh.log 2>/dev/null; else tail -3 research/9_text/logs/dev.log 2>/dev/null; fi
  echo; pmset -g batt | sed -n 2p
  sleep 15
done
