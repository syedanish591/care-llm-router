#!/bin/bash
# Retrain CARE with THIS Mac's scikit-learn (reads data/, writes artifacts/), then run every unit test.
# Needed after a scikit-learn upgrade, new training data, or a change to care_router/train.py.
cd "$(dirname "$0")/.." || exit 1
/usr/local/bin/python3 -m care_router.train && \
CARE_NO_AUTOAPP=1 /usr/local/bin/python3 -m unittest tests.test_router tests.test_service tests.test_monitor tests.test_collect_common -v
echo; read -p "Press Enter to close"
