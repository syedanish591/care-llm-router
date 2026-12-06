#!/bin/bash
# Live check: short factual questions at the 10% and 15% settings (certified router, real Phi-3-mini, no Groq key).
cd "$(dirname "$0")/../.." || exit 1
unset GROQ_API_KEY
mkdir -p /tmp/care_audit_logs
CARE_ARTIFACTS=artifacts_v5f CARE_LOG_DIR=/tmp/care_audit_logs CARE_LOG=/tmp/care_audit_logs/req3.jsonl \
  /usr/local/bin/python3 -m uvicorn care_service.app:app --host 127.0.0.1 --port 8011 --workers 1 --log-level warning \
  > /tmp/care_audit_logs/service3.log 2>&1 &
SERVER=$!
for i in $(seq 1 90); do curl -s -m 1 127.0.0.1:8011/targets >/dev/null && break; sleep 1; done
for t in 0.10 0.15; do
  for q in "What is the capital of Australia?" "Who wrote Hamlet?" "What is the capital of India"; do
    curl -s -m 150 127.0.0.1:8011/chat -H 'Content-Type: application/json' \
      -d "{\"message\":\"$q\",\"target\":$t,\"fast\":true}" | /usr/local/bin/python3 -c "
import sys, json
d = json.load(sys.stdin)
print('$t', '$q'[:32].ljust(32), d['details']['decision'], '|', d['reply'][:50], '|', [n[:75] for n in d['notes']])"
  done
done
curl -s -m 60 127.0.0.1:8011/chat -H 'Content-Type: application/json' -d '{"message":"What is 17*23?","target":0.15}' | \
  /usr/local/bin/python3 -c "import sys,json; d=json.load(sys.stdin); print('maths 0.15', d['details']['decision'], d['reply'], d['notes'])"
kill $SERVER
