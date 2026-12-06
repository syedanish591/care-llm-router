import sys, json
sys.path.insert(0, ".")
from care_service import helper
from care_service.helper import QuestionHelper, clean_rewrite
P2 = ("Rewrite the user's message as one clear, correctly spelled question. Keep the meaning and keep every name, "
      "fixing its spelling and writing out short forms. Do not add details that are not in the message. Do not answer it. "
      "Reply with the question only.\n\n"
      "Message: capital of france\nQuestion: What is the capital of France?\n\n"
      "Message: who inventd the telefone\nQuestion: Who invented the telephone?\n\n"
      "Message: who foundd microsfot\nQuestion: Who founded Microsoft?\n\n"
      "Message: oxford uni\nQuestion: What is the University of Oxford?\n\n"
      "Message: %s\nQuestion:")
msgs = sys.argv[1:]
for variant in ("old", "new"):
    if variant == "new":
        helper.PROMPT = P2
    h = QuestionHelper()
    for m in msgs:
        raw = h._call(m)
        print(variant, json.dumps({"m": m, "raw": raw, "clean": clean_rewrite(m, raw)}))
