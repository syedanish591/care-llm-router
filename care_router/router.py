"""CareRouter: decide per query whether the local small model's answer can be kept or must be escalated.

Decision rule (per answer format f, at target error alpha; thresholds come from Learn-then-Test calibration):
  1. if no certifiable threshold exists for f at alpha  -> skip the small model, ask the large model
  2. small model answers once (greedy); loop / empty / unparseable answer -> escalate
  3. stage-1 risk s1 from that single pass (+ similar-question history, + 1-token option scores for MC)
       s1 <= fast_keep      -> composite = -1 + s1
       s1 >= fast_escalate  -> composite =  2 + s1
       otherwise            -> run 3 extra passes, stage-2 risk s2, composite = s2
  4. keep the small answer iff composite <= threshold, else escalate to the large model
  5. if the large model is unavailable, return the small model's best answer flagged uncertain (fallback)

risk_calibrated (display only): P(small answer wrong) of the last stage computed, Platt-rescaled where training showed
that this lowers both calibration error and Brier score on held-out rows (otherwise the raw risk). It is a strictly
increasing function of the raw risk and is never used in any decision, so routing is identical with or without it.

Safety principle: any failure of the small-model side (Ollama down, a failed extra pass, an unsupported format,
an over-long prompt) ESCALATES, because escalation never weakens the guarantee. Only when the large model is also
unavailable does the router answer from the small model, and then it always sets uncertain=True.
"""
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor

import joblib
import numpy as np
import pandas as pd

from care_collect import common as cc

from . import config
from .progress import emit
from .clients import LargeModelClient, LargeModelUnavailable, SmallModelClient, SmallModelError
from .features import (CONF, KN, LET, MC_PAT, STAGE1, STAGE2, answer_type_of, build_prompt, composite, display_text,
                       embed, format_of, knn_features, looks_long_form, looks_quantitative, normalize_prompt, orig_index,
                       os_features, perm_features,
                       sc_features, text_agree_features, short_agree_features, text_entity_features, text_question_answer_features, text_normalize, text_stage1_features)

ANSWER_TYPES = ("numeric", "substring")


class RouteResult(dict):
    """Plain dict (JSON-serialisable) with attribute access."""
    __getattr__ = dict.get


class ArtifactError(RuntimeError):
    pass


class CareRouter(object):
    def __init__(self, artifact, thresholds, small=None, large=None, workers=None, text=None):
        self._check_artifacts(artifact, thresholds)
        self.art = artifact
        self.th = thresholds
        self.small = small or SmallModelClient()
        self.large = large or LargeModelClient()
        self.workers = workers or config.PARALLEL_SMALL_CALLS
        self.version = artifact.get("version", "?")
        self._train_emb = np.asarray(artifact["knn"]["train_emb"])
        self._train_wrong = np.asarray(artifact["knn"]["train_wrong"])
        # v5-frozen artifacts carry the configuration their certificate covers (Protocol rev 2); older ones do not.
        self.certified = artifact.get("certified_configuration") or {}
        if self.certified and config.ESCALATE_NOVEL and not self.certified.get("escalate_novel"):
            raise ArtifactError("novelty escalation (CARE_ESCALATE_NOVEL=1) is not covered by this artifact's certificate")
        # Certified text answers (amendment A7): {"bundle": text bundle, "th": served text thresholds}. Only used with a
        # certified v5 artifact; without it, text questions keep escalating as before.
        self.text = text if self.certified else None
        if self.text is not None:
            self._text_emb = np.asarray(self.text["bundle"]["knn"]["train_emb"])
            self._text_wrong = np.asarray(self.text["bundle"]["knn"]["train_wrong"])

    @staticmethod
    def _check_artifacts(art, th):
        for k in ("models", "stage1_features", "stage2_features", "knn"):
            if k not in art:
                raise ArtifactError("model artifact is missing '%s' -- retrain with care_router.train" % k)
        for f in ("mc", "nonmc"):
            if art["stage1_features"][f] != STAGE1[f] or art["stage2_features"][f] != STAGE2[f]:
                raise ArtifactError("feature lists in the artifact differ from this code version -- retrain")
        if th.get("version", art.get("version")) != art.get("version"):
            raise ArtifactError("thresholds (%s) and models (%s) come from different trainings" % (th.get("version"), art.get("version")))
        trained = art.get("sklearn_version")
        if trained:
            import sklearn
            if trained != sklearn.__version__:
                raise ArtifactError("artifacts were trained with scikit-learn %s but %s is installed -- retrain here"
                                    % (trained, sklearn.__version__))

    @classmethod
    def load(cls, artifact_dir=None, **kw):
        d = artifact_dir or config.ARTIFACT_DIR
        art = joblib.load(os.path.join(d, "care_model.joblib"))
        with open(os.path.join(d, "care_thresholds.json")) as fh:
            th = json.load(fh)
        if "text" not in kw and art.get("certified_configuration"):
            kw["text"] = cls.load_text(kw.pop("text_dir", None))
        kw.pop("text_dir", None)
        return cls(art, th, **kw)

    @staticmethod
    def load_text(text_dir=None):
        """Certified text component (A7) or None when it has not been certified yet."""
        td = text_dir or config.TEXT_ARTIFACT_DIR
        pb, pt = os.path.join(td, "text_bundle.joblib"), os.path.join(td, "text_thresholds.json")
        if not (os.path.exists(pb) and os.path.exists(pt)):
            return None
        B = joblib.load(pb)
        import sklearn
        if B.get("sklearn_version") and B["sklearn_version"] != sklearn.__version__:
            raise ArtifactError("text artifacts were trained with scikit-learn %s but %s is installed" % (B["sklearn_version"], sklearn.__version__))
        with open(pt) as fh:
            th = json.load(fh)
        return {"bundle": B["bundle"], "th": th}

    # ------------------------------------------------------------------ helpers
    def targets(self):
        return sorted(float(a) for a in self.th["thresholds"])

    def text_certified(self):
        return self.text is not None

    def text_targets(self):
        return sorted(float(a) for a in self.text["th"]["thresholds"]) if self.text is not None else []

    def _rule(self, target, fmtk, fast=False):
        if fmtk == "text":                                    # full-mode rule in both modes (A7 section 1; A10 text-only targets)
            for tk, v in self.text["th"]["thresholds"].items():
                if abs(float(tk) - target) <= 1e-9:
                    return dict(v["text"])
            keys = sorted(float(k) for k in self.text["th"]["thresholds"])
            if keys and target < keys[0] and config.TEXT_BELOW_MIN == "strictest":
                # Stricter than any text certificate (text: about 2% could be certified at 15% on development data): use
                # the strictest text certificate and report ITS target with the answer (res["certified_target"]).
                for tk, v in self.text["th"]["thresholds"].items():
                    if abs(float(tk) - keys[0]) <= 1e-9:
                        r = dict(v["text"]); r["certified_target"] = keys[0]
                        return r
            return {"skip_small_model": True, "threshold": None}     # not certified at this target: no guarantee, so escalate
        key = min(self.th["thresholds"], key=lambda a: abs(float(a) - target))
        if abs(float(key) - target) > 1e-9:
            raise ValueError("target %s is not calibrated for this format; choose one of %s" % (target, self.targets()))
        if fast and fmtk == "nonmc" and "thresholds_fast" in self.th:
            r = dict(self.th["thresholds_fast"][key]["nonmc"])
            r["fast_mode"] = True
            return r
        return self.th["thresholds"][key][fmtk]

    def _rule_uncovered(self, target):
        """Questions outside the certified populations (CARE_OUTSIDE_POPULATION=risk_check): the text risk check with the
        text threshold of the closest text target that is not looser than `target` (0.10 and 0.15 use 0.20). This is a
        risk check, NOT a guarantee: these questions are not exchangeable with the text calibration questions."""
        keys = sorted(float(k) for k in self.text["th"]["thresholds"])
        pick = [k for k in keys if k >= target - 1e-9]
        k = pick[0] if pick else keys[-1]
        for tk, v in self.text["th"]["thresholds"].items():
            if abs(float(tk) - k) <= 1e-9:
                r = dict(v["text"]); r["uncovered_rule_from_target"] = k
                return r
        return {"skip_small_model": True, "threshold": None}

    def _risk(self, stage, fmtk, feats):
        if fmtk == "text":
            b = self.text["bundle"]; cols = b["cfg"][stage]
            X = pd.DataFrame([{c: feats.get(c, np.nan) for c in cols}])[cols].astype(float)
            return float(b["models"][stage].predict_proba(X)[:, 1][0])
        cols = self.art["%s_features" % stage][fmtk]
        X = pd.DataFrame([{c: feats.get(c, np.nan) for c in cols}])[cols].astype(float)
        return float(self.art["models"][fmtk][stage].predict_proba(X)[:, 1][0])

    def _calibrated(self, stage, fmtk, r):
        """Display-only calibrated risk; None when the artifact has no calibrator (older trainings)."""
        cal = ((self.art.get("calibration") or {}).get(fmtk) or {}).get(stage)
        if not cal:
            return None
        p = min(max(r, 1e-6), 1 - 1e-6)
        return 1.0 / (1.0 + math.exp(-(cal["a"] * math.log(p / (1 - p)) + cal["b"])))

    def _knn(self, prompt, fmtk=None):
        if fmtk == "text":
            kn = self.text["bundle"]["knn"]
            v = knn_features(embed(kn, [prompt]), self._text_emb, self._text_wrong, k=kn["k"])[0]
            return dict(zip(KN, [float(x) for x in v]))
        E = embed(self.art["knn"], [prompt])
        v = knn_features(E, self._train_emb, self._train_wrong, k=self.art["knn"]["k"])[0]
        return dict(zip(KN, [float(x) for x in v]))

    def warmup(self):
        """Load Phi-3-mini into memory and probe log-prob support, so the first real query is not slow (~10 s)."""
        t0 = time.time()
        try:
            self.small.greedy("Reply with OK.")
            ok = True
        except SmallModelError:
            ok = False
        return {"small_model_ready": ok, "seconds": round(time.time() - t0, 2)}

    def health(self):
        return {"small_model": self.small.health(), "large_model_key": self.large.available(),
                "router_version": self.version, "targets": self.targets()}

    # ------------------------------------------------------------------ main entry point
    def route(self, query=None, question=None, options=None, target=None, answer_type=None,
              use_large=True, second_opinion=False, fast=False):
        """Route one query. Pass either `query` (a full prompt) or `question` (+ 4 `options` for multiple choice).
        Raises ValueError only for invalid input; model failures are reported inside the result."""
        t_start = time.time()
        if query is None and question is None:
            raise ValueError("pass query=... or question=...")
        if answer_type is not None and answer_type not in ANSWER_TYPES:
            raise ValueError("answer_type must be one of %s" % (ANSWER_TYPES,))
        prompt = normalize_prompt(query if query is not None else build_prompt(question, options))
        if not prompt:
            raise ValueError("empty query")
        target = config.DEFAULT_TARGET if target is None else float(target)
        if not any(abs(target - a) <= 1e-9 for a in self.targets() + self.text_targets()):       # validates the target
            raise ValueError("target %s is not calibrated; choose one of %s (text answers also: %s)" % (target, self.targets(), self.text_targets()))
        fmtk = format_of(prompt)
        res = RouteResult(format=fmtk, target=target, router_version=self.version, small_calls=0,
                          risk_stage1=None, risk_stage2=None, risk_calibrated=None, composite=None, threshold=None, lane=None,
                          decision=None, answered_by=None, answer=None, answer_text=None,
                          warning=None, uncertain=False, novel_query=None, similarity=None, timings={})
        if self.certified.get("ignore_answer_type_override"):
            answer_type = None                            # certified configuration: the prompt decides the answer type (R3)
        st = {"prompt": prompt, "fmtk": fmtk, "small_text": None,
              "fmt": "mc_letter" if fmtk == "mc" else (answer_type or answer_type_of(prompt))}
        # Serving population filter (audit 2026-12; research/11_audit/population_rules.py). A question with a digit is not
        # necessarily a calculation ("Which 1960s band ...?"); certified: outside both populations -> escalate;
        # uncertified (v4): answered as text instead of being parsed as a number.
        uncovered = None
        if fmtk == "nonmc" and st["fmt"] == "numeric" and answer_type is None and not looks_quantitative(prompt):
            st["fmt"] = "substring"                          # answered as text, never parsed as a number
            if self.certified:
                uncovered = "factual question containing a number"
        if self.certified.get("escalate_substring") and fmtk == "nonmc" and st["fmt"] == "substring":
            if self.text is None:
                res["lane"] = "skip_small (text-answer question: outside the certified population)"
                return self._escalate(res, st, use_large, second_opinion, t_start)
            if uncovered is None and looks_long_form(prompt):
                uncovered = "explanation or long-form request"
            fmtk = st["fmtk"] = res["format"] = "text"       # certified text answers (A7)
        if self.certified:
            res["covered"] = uncovered is None               # inside a certified population?
        if uncovered:
            res["outside_population"] = uncovered
            if config.OUTSIDE_POPULATION == "escalate":
                res["lane"] = "skip_small (%s: outside the certified populations)" % uncovered
                return self._escalate(res, st, use_large, second_opinion, t_start)

        if fmtk == "unsupported":
            res["lane"] = "skip_small (multiple choice not in the calibrated 4-option template)"
            return self._escalate(res, st, use_large, second_opinion, t_start)
        if len(prompt) > config.MAX_PROMPT_CHARS:
            res["lane"] = "skip_small (prompt too long for the small model)"
            return self._escalate(res, st, use_large, second_opinion, t_start)
        rule = self._rule_uncovered(target) if uncovered else self._rule(target, fmtk, fast=fast)
        res["threshold"] = rule.get("threshold")
        res["fast_mode"] = bool(rule.get("fast_mode"))
        if self.certified:
            res["certified_target"] = None if uncovered else rule.get("certified_target", target)
        if rule.get("skip_small_model") or rule.get("threshold") is None:
            res["lane"] = "skip_small (format not certifiable at this target)"
            return self._escalate(res, st, use_large, second_opinion, t_start)

        try:
            return self._route_small(res, st, rule, use_large, second_opinion, t_start)
        except SmallModelError as e:
            res["small_error"] = str(e)[:200]
            res["lane"] = (res["lane"] or "small") + " -> escalate (small model failed)"
            st["small_failed"] = True
            return self._escalate(res, st, use_large, second_opinion, t_start)

    def _route_small(self, res, st, rule, use_large, second_opinion, t_start):
        prompt, fmtk, fmt = st["prompt"], st["fmtk"], st["fmt"]
        # ---- pass 1: greedy answer + log-prob features
        t0 = time.time()
        res["small_calls"] += 1
        emit("answering")
        text, _lat, ex = self.small.greedy(prompt)
        res["timings"]["small_greedy_s"] = round(time.time() - t0, 3)
        st["small_text"] = text
        if ex.get("small_loop") or not str(text or "").strip():
            res["lane"] = "escalate (small model looped / empty answer)"
            return self._escalate(res, st, use_large, second_opinion, t_start)
        gkey = self.small.key(text, fmt)
        if gkey is None or (fmtk == "text" and not text_normalize(text)):
            res["lane"] = "escalate (unparseable small answer)"
            return self._escalate(res, st, use_large, second_opinion, t_start)

        feats = {c: ex.get(c, np.nan) for c in CONF}
        feats["ans_len"] = len(str(text))
        feats.update(self._knn(prompt, fmtk))
        res["similarity"] = round(float(feats["knn_sim_top"]), 4)
        nov = (self.text["bundle"].get("novelty") if fmtk == "text" else self.art.get("novelty")) or {}
        if fmtk == "text":
            feats.update(text_stage1_features(prompt, text))
            feats.update(text_question_answer_features(prompt, text))                      # A10
        if nov.get("knn_sim_top_p01") is not None:
            res["novel_query"] = bool(feats["knn_sim_top"] < nov["knn_sim_top_p01"])
        oi = -1
        if fmtk == "mc":
            oi = orig_index(text)
            t0 = time.time()
            res["small_calls"] += 1
            p0 = self.small.letter_probs(prompt, 0)
            res["timings"]["option_score0_s"] = round(time.time() - t0, 3)
            feats.update(os_features([p0], oi))
            st["os_rows"] = [p0]
        s1 = self._risk("stage1", fmtk, feats)
        res["risk_stage1"] = round(s1, 4)
        rc = self._calibrated("stage1", fmtk, s1)
        res["risk_calibrated"] = None if rc is None else round(rc, 4)

        a, b = rule.get("fast_keep_if_s1_le"), rule.get("fast_escalate_if_s1_ge")
        a_ = -math.inf if a is None else a
        b_ = math.inf if b is None else b
        if rule.get("fast_mode"):
            comp = s1                                         # Fast mode: one pass only, calibrated threshold on stage-1 risk
            res["lane"] = "fast_mode_keep" if s1 <= rule["threshold"] else "fast_mode_unsure"
        elif s1 <= a_ or s1 >= b_:
            comp = composite(s1, None, a, b)
            res["lane"] = "fast_keep" if s1 <= a_ else "fast_escalate"
        else:
            res["lane"] = "full"
            t0 = time.time()
            res["small_calls"] += 6 if fmtk == "mc" else 3
            emit("checking")
            self._extra_passes(prompt, fmtk, fmt, gkey, text, oi, feats, st)
            res["timings"]["extra_passes_s"] = round(time.time() - t0, 3)
            s2 = self._risk("stage2", fmtk, feats)
            res["risk_stage2"] = round(s2, 4)
            rc = self._calibrated("stage2", fmtk, s2)
            res["risk_calibrated"] = None if rc is None else round(rc, 4)
            comp = composite(s1, s2, a, b)
        res["composite"] = round(comp, 4) if math.isfinite(comp) else None

        keep = comp <= rule["threshold"]
        if keep and res["novel_query"] and config.ESCALATE_NOVEL:
            res["lane"] += " (novel query)"
            keep = False
        if keep:
            shown = display_text(text)
            ans = (cc.parse_answer(shown, fmt) or cc.parse_answer(text, fmt)) if fmt != "substring" else shown.strip()
            if fmtk == "mc" and self.certified.get("mc_answer") == "os0" and st.get("os_rows"):
                ans = LET[int(np.argmax(st["os_rows"][0]))]  # certified MC answer: original-order option-score argmax
                m_ = MC_PAT.match(prompt)
                shown = "%s) %s" % (ans, m_.group(2 + LET.index(ans)).strip()) if m_ else ans
            res.update(decision="keep_small", answered_by="small", answer_text=shown, answer=ans)
            if res["novel_query"]:
                res["warning"] = "note: this query is unlike the calibration data, so the error guarantee may not apply"
            res["timings"]["total_s"] = round(time.time() - t_start, 3)
            return res
        res["lane"] += " -> escalate"
        return self._escalate(res, st, use_large, second_opinion, t_start)

    def _extra_passes(self, prompt, fmtk, fmt, gkey, text, oi, feats, st):
        """3 extra small-model passes. Any failure raises SmallModelError (the caller escalates)."""
        with ThreadPoolExecutor(self.workers) as pool:
            if fmtk == "mc":
                m = MC_PAT.match(prompt)
                opts = [m.group(i) for i in (2, 3, 4, 5)]
                f_ans = [pool.submit(self.small.shifted_answer, prompt, s) for s in (1, 2, 3)]
                f_os = [pool.submit(self.small.letter_probs, prompt, s) for s in (1, 2, 3)]
                o0 = cc.parse_answer(text, "mc_letter")            # care_perm.py: original-order pick from the greedy answer
                picks = [opts[LET.index(o0)] if o0 and o0 in LET else None]
                for f in f_ans:
                    out, order, _o = f.result()
                    a = cc.parse_answer(out, "mc_letter")
                    picks.append(opts[order[LET.index(a)]] if a and a in LET else None)
                feats.update(perm_features(picks))
                osf = os_features(st["os_rows"] + [f.result() for f in f_os], oi)
                st["os_argmax_letter"] = osf.pop("os_argmax_letter", None)
                feats.update(osf)
            else:
                if fmtk == "text":                                 # A7.1: text samples are capped (agreement uses their start)
                    outs = [f.result() for f in [pool.submit(self.small.sample, prompt, s, config.TEXT_SAMPLE_TOKENS)
                                                 for s in config.SC_SEEDS]]
                else:
                    outs = [f.result() for f in [pool.submit(self.small.sample, prompt, s) for s in config.SC_SEEDS]]
                feats.update(sc_features([self.small.key(o, fmt) for o in outs], gkey))
                if fmtk == "text":
                    feats.update(text_agree_features(text, outs))
                    if self.text and "sh_match" in self.text["bundle"]["cfg"]["stage2"]:            # A9
                        sg = self.small.short(prompt)
                        ss = [f.result() for f in [pool.submit(self.small.short, prompt, s) for s in config.SHORT_SEEDS]]
                        feats.update(short_agree_features(sg, ss, text))
                        feats.update(text_entity_features(prompt, text, outs, sg, ss))               # A10

    def _fallback_answer(self, st):
        """Best small-model answer when the large model cannot be reached -> (answer, shown_text) or (None, None)."""
        prompt, fmtk, fmt = st["prompt"], st["fmtk"], st["fmt"]
        if st.get("small_failed") or fmtk == "unsupported":
            return None, None
        try:
            if st.get("small_text") is None:
                st["fallback_calls"] = st.get("fallback_calls", 0) + 1
                st["small_text"] = self.small.greedy(prompt)[0]
            if fmtk == "mc" and not st.get("os_argmax_letter"):
                st["fallback_calls"] = st.get("fallback_calls", 0) + 4
                rows = [np.asarray(self.small.letter_probs(prompt, s), float) for s in (0, 1, 2, 3)]
                st["os_argmax_letter"] = LET[int(np.mean([r / max(r.sum(), 1e-9) for r in rows], 0).argmax())]
        except SmallModelError:
            if not st.get("small_text"):
                return None, None
        text = st.get("small_text") or ""
        if fmtk == "mc":
            return (st.get("os_argmax_letter") or cc.extract_letter(text)), (text or None)
        if not text.strip():
            return None, None
        shown = display_text(text)
        return ((cc.parse_answer(shown, fmt) or cc.parse_answer(text, fmt)) if fmt != "substring" else shown.strip()), shown

    def _escalate(self, res, st, use_large, second_opinion, t_start):
        prompt, fmtk, fmt = st["prompt"], st["fmtk"], st["fmt"]
        if use_large and self.large.available():
            try:
                t0 = time.time()
                emit("large")
                text, _lat, ex = self.large.answer(prompt)
                res["timings"]["large_s"] = round(time.time() - t0, 3)
                pfmt = "mc_letter" if fmtk == "mc" else fmt
                ans = cc.parse_answer(text, pfmt) if pfmt != "substring" else str(text).strip()
                if fmtk == "unsupported":
                    ans = str(text).strip()
                res.update(decision="escalate", answered_by="large", answer_text=text, answer=ans,
                           large_tokens=(ex.get("large_prompt_tokens") or 0) + (ex.get("large_completion_tokens") or 0))
                if ex.get("large_cached"):
                    res["large_cached"] = True          # same question already answered by the large model since CARE started
                if ans is None:
                    res["warning"] = "large model answered but the answer could not be parsed; see answer_text"
                if second_opinion and fmtk == "mc":
                    try:
                        alt, model = self.large.second_opinion_letter(prompt)
                        res["second_opinion"] = {"model": model, "answer": alt}
                        if alt is not None and ans is not None and alt != ans:
                            res["warning"] = "verify this: a second large model disagrees (%s vs %s)" % (ans, alt)
                    except LargeModelUnavailable as e:
                        res["second_opinion"] = {"error": str(e)[:120]}
                res["timings"]["total_s"] = round(time.time() - t_start, 3)
                return res
            except LargeModelUnavailable as e:
                res["large_error"] = str(e)[:200]
        else:
            res["large_error"] = "large model disabled for this request" if not use_large else "GROQ_API_KEY not set"
        ans, text = self._fallback_answer(st)
        res["small_calls"] += st.get("fallback_calls", 0)
        if ans is None and not text:
            res.update(decision="unavailable", answered_by=None, uncertain=True,
                       warning="no answer: the large model is unavailable and the small model could not answer")
        else:
            res.update(decision="fallback_small", answered_by="small", answer=ans, answer_text=text, uncertain=True,
                       warning="uncertain: large model unavailable, answered by the local model only")
        res["timings"]["total_s"] = round(time.time() - t_start, 3)
        return res
