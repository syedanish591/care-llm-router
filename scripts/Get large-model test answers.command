#!/bin/bash
# Fetch gpt-oss-120b answers for the fresh TEST questions (needed only for system accuracy). Resumable.
# The Groq key is typed hidden, used for this run only, and never saved or logged.
cd "$(dirname "$0")/.." || exit 1
read -s -p "Paste your Groq key (typing is hidden): " GROQ_API_KEY; echo
export GROQ_API_KEY
/usr/local/bin/python3 -u research/6_frozen/groq_test_answers.py 2>&1 | grep --line-buffered -v ResourceWarning
unset GROQ_API_KEY
echo; read -p "Press Enter to close"
