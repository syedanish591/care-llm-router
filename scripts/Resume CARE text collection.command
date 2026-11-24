#!/bin/bash
# Resume the text-answer development collection after a shutdown (safe to run twice; it continues where it stopped).
cd "$(dirname "$0")/.." || exit 1
/usr/local/bin/python3 scripts/start_text_detached.py dev
read -p "Press Enter to close"
