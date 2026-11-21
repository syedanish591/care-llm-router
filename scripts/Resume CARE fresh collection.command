#!/bin/bash
# Starts or resumes the frozen CARE fresh-data pipeline (collection -> one certification -> one evaluation).
# Safe to run again at any time: finished questions are skipped; certification and evaluation run once.
# Keep the Mac on power with the lid open while it runs (about 30 hours in total).
cd "$(dirname "$0")/.." || exit 1
if pgrep -f run_fresh_pipeline.sh >/dev/null; then echo "Already running. Progress:"; tail -3 research/6_frozen/logs/pipeline.log; read -p "Press Enter to close"; exit 0; fi
open -a Ollama 2>/dev/null; sleep 5
nohup caffeinate -i research/6_frozen/run_fresh_pipeline.sh >> research/6_frozen/logs/pipeline.log 2>&1 &
sleep 3; echo "Started. Progress is written to research/6_frozen/logs/pipeline.log"; tail -3 research/6_frozen/logs/pipeline.log
read -p "Press Enter to close (the pipeline keeps running)"
