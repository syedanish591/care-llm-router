#!/bin/bash
echo "Routing 14 test queries (about 2-3 minutes). Results appear line by line."
# Live CARE router test WITH Groq escalation. The key is typed hidden and used for this run only (not saved).
cd "$(dirname "$0")/.." || exit 1
read -s -p "Paste your Groq key (typing is hidden): " GROQ_API_KEY; echo
export GROQ_API_KEY
/usr/local/bin/python3 -u -m scripts.live_check --large 2>&1 | grep --line-buffered -v ResourceWarning | tee logs/router_groq_check.log | /usr/local/bin/python3 -u -c "
import sys, json
for l in sys.stdin:
    try: d = json.loads(l)
    except Exception: print(l.rstrip()); continue
    print('%-4s %-6s | %-28s | %-14s | answered by %-5s | answer: %-12s | %5.1fs | %s' % (d['target'], d['format'], d['lane'], d['decision'], d.get('answered_by'), str(d['answer'])[:12], d['timings'].get('total_s', 0), d.get('warning') or ''))"
unset GROQ_API_KEY
echo; read -p "Press Enter to close"
