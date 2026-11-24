#!/bin/bash
# Starts or resumes the frozen CARE fresh-data pipeline in the background (it keeps running if you close this window).
# Finished questions are skipped; certification and evaluation run only once. Keep the Mac on power, lid open.
cd "$(dirname "$0")/.." || exit 1
open -a Ollama 2>/dev/null; sleep 5
/usr/local/bin/python3 scripts/start_detached.py
echo "Watch progress with 'Show CARE collection progress.command'. You can close this window."
read -p "Press Enter to close"
