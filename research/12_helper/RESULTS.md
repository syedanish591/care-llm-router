# Question helper: live check (6 Dec 2026)

Setup: CARE service with `artifacts_v5f`, real Phi-3-mini (Ollama 0.40.18), no Groq key (a question CARE would escalate
returns `fallback_small`), Balanced (15%), Fast replies on. Each message sent as typed (`no_rewrite`) and through the
helper. Messages are ad-hoc phrasings written for this check, not dataset items. Raw output: `e2e_helper.jsonl`
(12 messages, includes the two from the user's screenshots) and `e2e_helper_more.jsonl` (20 messages).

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
