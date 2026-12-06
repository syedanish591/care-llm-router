"""Live check of "Did you mean" against a RUNNING CARE service (real Phi-3-mini). Prints what the chat page would offer."""
import json, sys, time
import requests
BASE = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8011").rstrip("/")
MSGS = ["amity university hyd", "who developed navidia", "capital of australia", "Who inventd the telefone?",
        "einstein birth year", "largest ocean", "who wrote harry poter", "who discoverd gravity", "Who taught einstein physics?",
        "What is the capital of Australia?", "Who wrote Hamlet?", "who was the first prezident of the usa", "speed of light",
        "photosynthesis", "What is 17 * 23?", "Explain how gradient descent works", "tallest mountain in africa",
        "What is the capital of Australio", "Who founded Nvidia?", "Where is Hyderabad?", "Who painted the Mona Lisa?",
        "Who discovred Penicilin?", "When did Gandhi die?", "What is the capital of Brazl?"]
for m in MSGS:
    t = time.time()
    d = requests.post(BASE + "/suggest", json={"message": m}, timeout=60).json()
    print(json.dumps({"message": m, "suggestion": d.get("suggestion"), "busy": d.get("busy"), "s": round(time.time() - t, 2)}))
