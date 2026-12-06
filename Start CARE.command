#!/bin/bash
# Start CARE on this Mac and open the chat page. The Groq key is typed hidden, used only by this run, never saved.
cd "$(dirname "$0")" || exit 1
PY=/usr/local/bin/python3
PORT="${CARE_PORT:-8000}"
URL="http://127.0.0.1:$PORT/"
LOG="logs/service_console.log"
# Model files: the certified v5 router (artifacts_v5f; loads the certified text component from artifacts_v5t).
# The earlier, uncertified v4 router is still available: CARE_ARTIFACTS=artifacts
export CARE_ARTIFACTS="${CARE_ARTIFACTS:-artifacts_v5f}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
mkdir -p logs
echo "=============================================="
echo "  CARE  -  local-first LLM router"
echo "=============================================="

# 1. Already running? Then just open the chat page.
if curl -s -m 2 "${URL}targets" >/dev/null 2>&1; then
  echo "CARE is already running at $URL"
  [ -z "$CARE_NO_BROWSER" ] && open "$URL"
  echo "Opened the chat page. (To restart CARE, close the Terminal window where it is running, then run this again.)"
  [ -z "$CARE_NO_BROWSER" ] && read -p "Press Enter to close this window"
  exit 0
fi

# 2. Ollama (the local small model) must be running.
if ! curl -s -m 2 http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
  echo "Ollama is not running - starting it..."
  open -a Ollama 2>/dev/null
  for i in $(seq 1 30); do curl -s -m 1 http://127.0.0.1:11434/api/tags >/dev/null 2>&1 && break; sleep 1; done
  if ! curl -s -m 2 http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
    echo "Could not reach Ollama. Open the Ollama app, then run this again."
    read -p "Press Enter to close"; exit 1
  fi
fi
echo "Ollama: OK"
echo "Router: $CARE_ARTIFACTS"

# 3. Groq key (optional).
if [ -z "$GROQ_API_KEY" ]; then
  read -s -p "Paste your Groq key and press Enter (or just press Enter to run local-only): " GROQ_API_KEY; echo
fi
if [ -n "$GROQ_API_KEY" ]; then export GROQ_API_KEY; echo "Large model: enabled";
else unset GROQ_API_KEY; echo "Large model: off (escalated questions are answered locally and marked uncertain)"; fi

# 4. Start the service; report clearly when it is ready (or why it failed).
echo "Starting CARE (loading the local model takes 10-60 seconds)..."
"$PY" -m uvicorn care_service.app:app --host 127.0.0.1 --port "$PORT" --workers 1 --log-level warning > "$LOG" 2>&1 &
SERVER=$!
trap 'echo; echo "Stopping CARE..."; kill $SERVER 2>/dev/null; wait $SERVER 2>/dev/null; exit 0' INT TERM HUP
for i in $(seq 1 180); do
  if ! kill -0 $SERVER 2>/dev/null; then
    echo; echo "CARE failed to start. Last lines of $LOG:"; tail -15 "$LOG"
    read -p "Press Enter to close"; exit 1
  fi
  curl -s -m 1 "${URL}targets" >/dev/null 2>&1 && break
  printf "."; sleep 1
done
echo
if ! curl -s -m 2 "${URL}targets" >/dev/null 2>&1; then
  echo "CARE is taking unusually long to start. See $LOG"; 
else
  echo "----------------------------------------------"
  echo "  CARE is READY:  $URL"
  echo "  The chat page is opening in your browser."
  echo "  Keep this window open. Press Ctrl+C (or close it) to stop CARE."
  echo "----------------------------------------------"
  [ -z "$CARE_NO_BROWSER" ] && open "$URL"
fi
wait $SERVER
echo "CARE stopped. Last lines of $LOG:"; tail -5 "$LOG"
read -p "Press Enter to close"
