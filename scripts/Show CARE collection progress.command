#!/bin/bash
# Live view of the fresh-data collection (read-only; closing this window does NOT stop the collection).
cd "$(dirname "$0")/.." || exit 1
while true; do
  clear
  echo "CARE fresh collection  -  $(date '+%H:%M:%S')   (close this window any time; the collection keeps running)"
  echo
  if pgrep -f run_fresh_pipeline.sh >/dev/null; then echo "Status: RUNNING"; else echo "Status: NOT RUNNING  ->  double-click 'Resume CARE fresh collection.command'"; fi
  n=$(cat research/6_frozen/fresh/rows.jsonl 2>/dev/null | wc -l | tr -d ' ')
  echo "Questions done: $n / 5000  ($(( n * 100 / 5000 ))%)"
  echo; echo "Latest log lines:"; tail -4 research/6_frozen/logs/pipeline.log
  echo; pmset -g batt | sed -n 2p
  sleep 15
done
