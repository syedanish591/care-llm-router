"""Live check of the question helper with the real local model (no Groq). Prints what would be shown as 'Understood as'."""
import json, sys, time
sys.path.insert(0, ".")
from care_service.helper import QuestionHelper, needs_rewrite, unknown_words

MSGS = ["amity university hyd", "who developed navidia", "capital of australia", "Who inventd the telefone?",
        "boiling point of water in fahrenheit", "largest ocean", "who wrote harry poter", "einstein birth year",
        "What is the capital of Australia?", "Who wrote Hamlet?", "In which city is Amity University Hyderabad located?",
        "Explain how gradient descent works", "tallest mountain in africa", "speed of light", "photosynthesis"]
h = QuestionHelper()
for m in MSGS:
    t0 = time.time()
    need = needs_rewrite(m)
    out = h.rewrite(m) if need else None
    print(json.dumps({"message": m, "needs": need, "typos": unknown_words(m), "understood_as": out, "s": round(time.time() - t0, 2)}))
