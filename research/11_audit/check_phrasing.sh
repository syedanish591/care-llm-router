#!/bin/bash
# Live check: how phrasing changes the risk score (certified router, real Phi-3-mini, large model off: use_large=false).
cd "$(dirname "$0")/../.." || exit 1
CARE_ARTIFACTS=artifacts_v5f /usr/local/bin/python3 - <<'EOF'
from care_router import CareRouter
r = CareRouter.load()
r.warmup()
for q in ["who developed navidia", "Who developed Nvidia?", "Who founded Nvidia?",
          "amity university hyd", "Where is Amity University Hyderabad?", "In which city is Amity University Hyderabad located?"]:
    o = r.route(q, target=0.15, use_large=False)
    print("%-52s risk1=%.2f risk2=%s lane=%-28s -> %-14s | %s" % (q, o["risk_stage1"] or -1, o["risk_stage2"], o["lane"][:28],
          o["decision"], str(o["answer"])[:70].replace("\n", " ")))
EOF
