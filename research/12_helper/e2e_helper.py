"""Live check of the question helper and 'Keep on my computer' against a RUNNING CARE service (real Phi-3-mini).

    CARE_ARTIFACTS=artifacts_v5f python3 -m uvicorn care_service.app:app --host 127.0.0.1 --port 8011   # another shell
    python3 research/12_helper/e2e_helper.py http://127.0.0.1:8011 > research/12_helper/e2e_helper.jsonl

Each short message is sent twice: as typed (no_rewrite) and through the helper. Without a Groq key, a question CARE
would escalate comes back as decision fallback_small, so 'kept' vs 'would escalate' is still visible. Settings: Balanced
(15%), Fast replies on (the chat page defaults). These are ad-hoc phrasings written for this check, not dataset items."""
import json
import sys
import time

import requests

BASE = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8011").rstrip("/")
MSGS = ["amity university hyd", "who developed navidia", "capital of australia", "Who inventd the telefone?",
        "einstein birth year", "largest ocean", "who wrote harry poter", "tallest mountain in africa", "speed of light",
        "photosynthesis", "author of pride and prejudice", "currency of japan"]
if len(sys.argv) > 2 and sys.argv[2] == "more":
    MSGS = ["chemical symbol for gold", "first man on the moon", "longest river in the world", "who painted mona lisa",
            "capital of canada", "freezing point of water", "inventor of the light bulb", "smallest planet",
            "who discoverd gravity", "national animal of india", "largest desert", "author of hamlet",
            "who was the first prezident of the usa", "hardest natural substance", "language spoken in brazil",
            "founder of microsoft", "capital city of japan", "who wrote the odyssey", "planet with rings", "fastest land animal"]


def post(body):
    t = time.time()
    d = requests.post(BASE + "/chat", json=body, timeout=240).json()
    det = d.get("details") or {}
    return {"seconds": round(time.time() - t, 1), "interpreted_as": d.get("interpreted_as"), "reply": (d.get("reply") or "")[:100],
            "answered_by": d.get("answered_by"), "decision": det.get("decision"), "lane": det.get("lane"),
            "local_only": d.get("local_only"), "notes": d.get("notes"), "error": d.get("error")}


for m in MSGS:
    for mode in ("as_typed", "helper"):
        rec = post({"message": m, "target": 0.15, "fast": True, "no_rewrite": mode == "as_typed"})
        print(json.dumps(dict(message=m, mode=mode, **rec)), flush=True)
if len(sys.argv) > 2:
    sys.exit(0)
rec = post({"message": "Who discovered penicillin?", "target": 0.15, "fast": True, "local_only": True})
print(json.dumps(dict(message="Who discovered penicillin?", mode="local_only", **rec)), flush=True)
