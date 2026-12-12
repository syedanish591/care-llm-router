# Question helper: live check (6 Dec 2026)

Setup: CARE service with `artifacts_v5f`, real Phi-3-mini (Ollama 0.40.18), no Groq key (a question CARE would escalate
returns `fallback_small`), Balanced (15%), Fast replies on. Each message sent as typed (`no_rewrite`) and through the
helper. Messages are ad-hoc phrasings written for this check, not dataset items. Raw output: `e2e_helper.jsonl`
(12 messages, includes two messages that gave wrong answers in testing) and `e2e_helper_more.jsonl` (20 messages).

| | Messages | Route changed | Escalated → kept | Kept → escalated |
|---|---|---|---|---|
| Set 1 | 12 | 2 | 0 | 2 ("speed of light", "author of pride and prejudice") |
| Set 2 | 20 | 1 | 1 ("planet with rings") | 0 |
| Total | 32 | 3 | 1 | 2 |

- "amity university hyd" escalates either way: the restated "What is Amity University in Hyderabad?" gets
  "there is no widely known…" from Phi-3-mini. The local model does not know it.
- "who developed navidia": Phi-3-mini keeps "Navidia" or changes it to "NeoVim"; the meaning check rejects the latter,
  so the message is routed as typed.
- Added time when the helper runs: about 0.3 s per restatement (first call after loading up to 3 s).

Conclusion: the helper does not reduce escalations on these phrases, so `CARE_QUESTION_HELPER` defaults to 0 (off).
32 phrases is a small, non-random sample; this is a sanity check, not an estimate.

## Follow-up: suggestions instead of rewriting (6 Dec 2026)

The helper now only offers "Did you mean …" while typing; nothing is applied unless the user picks it, so it is on by
default (`CARE_SUGGEST=1`). Live check (`live_suggest.py`, `live_suggest.jsonl`, 17 messages, real Phi-3-mini):
- Offered for 10: the bare phrases and the misspelt questions ("Who inventd the telefone?" → "Who invented the telephone?",
  "who discoverd gravity" → "Who discovered gravity?"). 0.2–0.4 s each (1.0 s for the first, model warm-up).
- Not offered for clear questions, maths, explanations, or "Who taught einstein physics?" (the word list flags
  "einstein" but the model keeps it, so there is nothing to fix).
- Missed: "who wrote harry poter" ("poter" is in the system word list) and "who was the first prezident of the usa"
  (the model wrote out "usa", which the meaning check rejects); "who developed navidia" (the model cannot fix the name).

Update (6 Dec): capitalised words are now checked too (all-capital acronyms are skipped). Re-run on 24 messages
(`live_suggest.jsonl`): new suggestions "What is the capital of Australio" → "…Australia?", "Who discovred Penicilin?" →
"Who discovered Penicillin?", "What is the capital of Brazl?" → "…Brazil?". Real names missing from the word list
(Nvidia, Gandhi) are sent to the model but nothing is shown because it keeps them; clear questions get no suggestion.
