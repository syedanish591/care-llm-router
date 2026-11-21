"""care_collect: the small/large model calls, answer parsers and signal collectors that produced CARE's training data.

The router (care_router) reuses these exact functions at serving time, so features are computed the same way as
during calibration -- the error guarantee depends on that. Do not change decoding settings or parsers without
re-collecting the data and retraining.

  common    -- Ollama/Groq calls, log-prob features, answer parsers, graders, dataset/split loaders
  perm      -- option-permutation signal (multiple choice)          python3 -m care_collect.perm --probe 6
  optscore  -- one-token option probabilities (multiple choice)     python3 -m care_collect.optscore --probe 5
  selfcons  -- self-consistency samples (numeric / text)            python3 -m care_collect.selfcons --probe 20
  rtsignal  -- Rational Tuning's verification signal (baseline)     python3 -m care_collect.rtsignal --probe 5
  paths     -- project folder locations (data/, artifacts/, logs/)
"""
