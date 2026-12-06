"""Simple chat front-end for CARE: one text box + an accuracy setting. Question type is detected automatically."""
import re
from typing import Optional

from pydantic import BaseModel, Field

LET = "ABCD"


class ChatRequest(BaseModel):
    message: str = Field(..., description="Anything the user types. Multiple choice is detected from A)/B)/C)/D) options.")
    target: Optional[float] = Field(None, description="0.10 most accurate, 0.15 balanced (default), 0.20 most local")
    fast: bool = Field(True, description="Fast replies: skip the extra local checks; unsure questions go straight to the large model")
    progress_id: Optional[str] = Field(None, max_length=64, description="Optional id to poll GET /progress/{id} while waiting")
    local_only: bool = Field(False, description="Keep on my computer: never send this question to the large model")


class SuggestRequest(BaseModel):
    message: str = Field(..., max_length=500, description="What the user has typed so far")


KIND_LABEL = {"mc": "Multiple choice", "numeric": "Math / number", "text": "Text question",
              "unsupported_mc": "Multiple choice (not 4 options)"}


def friendly_error(code, detail):
    if code == 503:
        return "CARE is busy with other questions. Please try again in a few seconds."
    if code == 504:
        return "This took too long and was stopped. Please try again, or choose 'Most accurate' to send it to the large model."
    if code in (413,):
        return "That message is too long. Please shorten it."
    if code == 422:
        return str(detail or "Please check your question.")
    if code == 401:
        return "This CARE service needs an access key."
    return "Something went wrong on the server. Please try again."


def _why(out):
    lane = str(out.get("lane") or "")
    dec = out.get("decision")
    if "small model failed" in lane:
        return "The local model was not available, so CARE asked the large model."
    if lane.startswith("skip_small (format not certifiable"):
        return "At this accuracy setting, multiple-choice questions always go to the large model (the local model cannot meet the error target on them)."
    if lane.startswith("skip_small (multiple choice not in"):
        return "CARE is calibrated for multiple choice with exactly 4 options, so this one went to the large model."
    if lane.startswith("skip_small (prompt too long"):
        return "The question is too long for the local model, so CARE asked the large model."
    if lane.startswith("fast_mode_unsure"):
        return "Fast replies is on: the local model looked unsure, so CARE went straight to the large model instead of double-checking."
    if "looped" in lane or "unparseable" in lane:
        return "The local model did not give a usable answer, so CARE asked the large model."
    if dec == "keep_small":
        if lane.startswith("fast_mode_keep"):
            return "Fast replies is on: the local model was confident enough after one pass, so CARE kept its answer."
        if lane.startswith("fast_keep"):
            return "The local model was confident, so CARE kept its answer without extra checks."
        if lane.startswith("fast_escalate"):
            return "CARE kept the local answer; at this setting its risk was still within the error budget."
        return "The local model double-checked itself (3 extra tries) and passed CARE's risk check."
    if dec in ("fallback_small", "unavailable") and _local_only(out):
        return "The local model looked unsure. CARE would normally ask the large model, but you chose to keep this question on your computer."
    if dec in ("escalate", "fallback_small", "unavailable"):
        return "The local model looked unsure, so CARE sent the question to the large model."
    return ""


def _local_only(out):
    return "disabled" in str(out.get("large_error") or "")


def _risk_note(out):
    r = out.get("risk_calibrated")
    if r is None:
        return ""
    return " Estimated chance the local answer was wrong: %d%%." % int(round(100 * r))


_ABBR = {"mr", "mrs", "ms", "dr", "st", "mt", "ft", "lt", "col", "gen", "capt", "prof", "sr", "jr", "vs", "etc", "approx",
         "inc", "ltd", "co", "no", "fig", "e.g", "i.e", "u.s", "u.k", "a.d", "b.c", "jan", "feb", "mar", "apr", "jun", "jul",
         "aug", "sep", "sept", "oct", "nov", "dec"}


def _lead(text):
    """Display only: the first sentence of a text answer (the full answer stays under 'Show full answer')."""
    t = str(text or "").replace("**", "").replace("__", "")
    lines = [re.sub(r"^\s*(?:[#>*\-•]+\s*|\d+[.)]\s+)", "", ln).strip() for ln in t.splitlines()]
    lines = [ln for ln in lines if ln]
    if not lines:
        return ""
    s = re.sub(r"^(?:final answer|answer)\s*[:\-–]\s*", "", lines[0], flags=re.I)
    if not s:
        s = lines[1] if len(lines) > 1 else ""
    for m in re.finditer(r"[.!?](?=\s+[\"'(“A-Z0-9])", s):
        word = re.findall(r"([A-Za-z.]+)$", s[:m.start()])
        w = word[0].lower().strip(".") if word else ""
        if w in _ABBR or re.match(r"^(?:[a-z]\.)*[a-z]$", w):   # abbreviation or initials (J. K. Rowling, J.K. Rowling)
            continue
        return s[:m.end()].strip()
    return s.strip()


def _ambiguous_number(text):
    """Display only: True if the answer text supports more than one final number (audit 2026-12: on development data the
    shown number was wrong while the grader accepted another stated result in 107 of 1,639 numeric answers; all 107
    are ambiguous by this test)."""
    from care_collect.common import candidate_numbers
    vals = []
    for x in candidate_numbers(text or ""):
        try:
            v = float(x)
        except ValueError:
            continue
        if v not in vals:
            vals.append(v)
    return len(vals) > 1


def _skip_headings(text):
    """Drop leading Markdown headings and rules so the one-sentence answer is not a title."""
    lines = str(text or "").splitlines()
    while lines and (not lines[0].strip() or re.match(r"^\s{0,3}(#{1,6}\s|[-*_]{3,}\s*$)", lines[0])):
        lines.pop(0)
    return "\n".join(lines) or str(text or "")


def _picked_letter(text, n):
    """Display only: the option letter a large model chose, from its own wording ("Correct choice: C) 9", "Answer: B")."""
    t = str(text or "").replace("**", "").replace("__", "")
    ok = "ABCDEFGH"[:max(n, 1)]
    bare = re.match(r"^\s*\(?([A-H])\)?(?:[).:\s]|$)", t)
    if bare and bare.group(1) in ok and len(t.strip()) <= 3:
        return bare.group(1)
    hits = re.findall(r"(?i:answer|choice|option|correct)[^A-Za-z0-9\n]{0,15}(?:(?i:is)\s*)?[\(\[]?([A-H])\b", t)
    hits = [h for h in hits if h in ok]
    return hits[-1] if hits else None


# Open-ended requests get the whole formatted answer; short factual questions get one sentence + "Full answer".
_OPEN_Q = re.compile(r"^\W*(explain|describe|discuss|compare|contrast|differentiate|distinguish|elaborate|derive|prove|"
                     r"summari[sz]e|outline|write|draft|list|define|illustrate|analy[sz]e|evaluate|give (me )?(an? |some )?"
                     r"(example|examples|overview|summary|list|introduction)|tell me (about|how|why)|teach me|walk me through|"
                     r"help me (understand|with)|how (do|does|did|can|could|to|would|should|is|are|was|were)|why|"
                     r"what (are|is|were) the (difference|differences|advantages|disadvantages|benefits|steps|pros|types|"
                     r"causes|effects|main|key|uses))\b", re.I)
_STRUCTURED = re.compile(r"(?m)^\s{0,3}(#{1,6}\s|[-*+]\s|\d+[.)]\s|\|.+\||>\s)|```|\\\[|\$\$")
LONG_CHARS = 700


def _is_long_form(question, full):
    f = str(full or "").strip()
    if not f:
        return False
    if _OPEN_Q.match(str(question or "")):
        return True
    return len(f) > LONG_CHARS or (len(f) > 280 and bool(_STRUCTURED.search(f)))


CONTACT_NOTE = ("The large model can't look things up, so addresses, phone numbers and links in this answer may be "
                "invented. Check them on an official website.")
_URL = re.compile(r"(?:https?://|\bwww\.)\S+", re.I)
_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
_PHONE = re.compile(r"\+\d{1,3}[\s.-]?\(?\d[\d\s().-]{6,}\d"                       # +91 40 4003 8800
                    r"|\b(?:phone|tel|telephone|mobile|call|contact(?: number)?|helpline|fax)\b[^\n\d]{0,25}\(?\d[\d\s().-]{6,}\d", re.I)
_POSTAL = re.compile(r"\b(?:pin ?code|pincode|postal code|post ?code|zip(?: code)?)\b", re.I)
_ADDRESS = re.compile(r"\b(?:full|street|postal|mailing|campus|office|registered|home) address\b|\baddress\s*[:|]"
                      r"|\|\s*address\b|\bplot no\.?|\bp\.?o\.? box\b", re.I)      # not the verb ("to address this")


def has_contact_details(text):
    """Display only: True if an answer gives links, e-mail addresses, phone numbers, postal codes or a street address,
    the details a model without web access is most likely to invent (e.g. a made-up campus address, 6 Dec 2026).
    Plain large numbers ("299,792,458 m/s") do not count."""
    t = text or ""
    return any(r.search(t) for r in (_URL, _EMAIL, _PHONE, _POSTAL, _ADDRESS))


def chat_view(out, kind, opts, question=None):
    dec = out.get("decision")
    ans = out.get("answer")
    full = out.get("answer_text") or ""
    if dec == "unavailable" and _local_only(out):
        reply = ("No answer: you chose to keep this question on your computer, and CARE does not answer it locally. "
                 "Turn off \u201cKeep on my computer\u201d to send it to the large model."
                 if str(out.get("lane") or "").startswith("skip_small") else
                 "No answer: the local model could not answer, and you chose to keep this question on your computer. "
                 "Turn off \u201cKeep on my computer\u201d to try the large model.")
    elif dec == "unavailable" and str(out.get("lane") or "").startswith("skip_small"):
        reply = ("This question needs the large model (CARE does not answer it on your computer), and the large model is "
                 "not available right now. %s" % ("Start CARE with a Groq key to use it." if "not set" in str(out.get("large_error") or "")
                                                 else "Please try again in a minute."))
    elif dec == "unavailable":
        reply = "Sorry, neither the local model nor the large model is available right now. Please check that Ollama is running and try again."
    elif kind == "mc" and opts and ans in LET:
        reply = "%s) %s" % (ans, opts[LET.index(ans)])
    elif kind == "numeric" and ans not in (None, "") and _ambiguous_number(full):
        reply = ""                                                # conflicting final results: show the working, no headline
    elif kind == "numeric" and ans not in (None, ""):
        reply = str(ans)
    elif kind == "unsupported_mc" and opts and _picked_letter(full or ans, len(opts)):
        k_ = "ABCDEFGH".index(_picked_letter(full or ans, len(opts)))
        reply = "%s) %s" % ("ABCDEFGH"[k_], opts[k_])
    elif kind == "text" and (full or ans):
        reply = _lead(_skip_headings(full or ans)) or str(full or ans).strip()   # display only; routing/certificate use the full answer
    else:
        reply = str(ans if ans not in (None, "") else full).strip()
    notes = []
    if dec == "fallback_small" and _local_only(out):
        notes.append("Kept on your computer at your request. CARE would normally send this question to the large model, so this "
                     "answer is not covered by the error guarantee. Please double-check it.")
    elif dec == "fallback_small":
        notes.append("The large model was unavailable, so this answer comes from the local model only. Please double-check it.")
    w = str(out.get("warning") or "")
    if w.startswith("verify this"):
        notes.append("Two large models disagreed on this question. Please verify the answer.")
    if out.get("novel_query"):
        notes.append("This question is unlike the ones CARE was calibrated on, so its error guarantee may not apply.")
    if kind == "numeric" and ans not in (None, "") and reply == "" and dec != "unavailable":
        notes.append("This answer states more than one possible final result, so no single number is shown. Check the working.")
    # Short factual answers kept at the 10%/15% settings are covered at 20% (certified_target). The chat page no longer
    # shows a per-answer note for this (owner request, 6 Dec); the hint under the question box states it ("short facts: 20%"),
    # and the API response keeps certified_target.
    if out.get("covered") is False and out.get("answered_by") == "small":
        notes.append("This question is outside the types CARE is certified for (%s), so this answer from your computer is "
                     "not covered by the error guarantee." % (out.get("outside_population") or "uncertified type"))
    if "could not be parsed" in w:
        notes.append("The large model's answer had an unusual format; see the full answer.")
    if out.get("answered_by") == "large" and has_contact_details(full):
        notes.append(CONTACT_NOTE)
    who = out.get("answered_by")
    show_full = bool(full.strip()) and full.strip() != reply.strip()
    if kind in ("mc", "unsupported_mc") and len(full.strip()) <= 3:   # a bare letter adds nothing to "B) Mars"
        show_full = False
    choice = None
    m_ = re.match(r"^([A-H])\) (.*)$", reply, re.S) if kind in ("mc", "unsupported_mc") else None
    if m_:
        choice = {"letter": m_.group(1), "text": m_.group(2)}
    if dec == "unavailable":
        layout = "short"
    elif kind == "text" and _is_long_form(question, full or ans):
        layout = "long"                                           # the whole answer, formatted, is the reply
    elif kind not in ("mc", "unsupported_mc", "numeric", "text") and len(reply) > 280:
        layout = "long"
    elif kind == "numeric" and (reply == "" or (ans in (None, "") and len(reply) > 280)):
        layout = "long"
    else:
        layout = "short"
    body = (full if (full or "").strip() else reply) if layout == "long" else (full if show_full else None)
    label = {"mc": "Explanation", "unsupported_mc": "Explanation", "numeric": "Working"}.get(kind, "Full answer")
    return {
        "reply": reply,
        "full_answer": full if show_full else None,
        "layout": layout,
        "body": body,
        "body_label": label,
        "choice": choice,
        "answered_by": who,
        "answered_by_label": {"small": "Answered on your computer (Phi-3-mini)",
                              "large": "Answered by the large model (gpt-oss-120b on Groq)"}.get(who, "No answer"),
        "question_type": KIND_LABEL.get(kind, kind),
        "notes": notes,
        "why": _why(out) + _risk_note(out),
        "target": out.get("target"),
        "seconds": out.get("latency_s"),
        "cached": bool(out.get("cached")),
        "remembered": bool(out.get("large_cached")) or (bool(out.get("cached")) and who == "large"),
        "local_only": _local_only(out),
        "details": {k: out.get(k) for k in ("decision", "lane", "fast_mode", "risk_calibrated", "risk_stage1", "risk_stage2", "threshold", "small_calls",
                                            "request_id", "model_fingerprint")},
    }


CHAT_PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>CARE Chat</title>
<style>
:root{
  --ink:#0d1b2a;--ink2:#102233;--panel:#13263a;--panel2:#183049;--line:#22405c;--line2:#2c4e6f;
  --text:#e7eef5;--soft:#bccbd9;--haze:#8fa6bc;
  --lagoon:#2ec4b6;--lagoon-dim:rgba(46,196,182,.14);--ember:#f2875a;--ember-dim:rgba(242,135,90,.14);
  --warn:#f3c26b;--warn-dim:rgba(243,194,107,.12);
  --me:#1d3a57;--focus:#7fe3d8;
  --serif:"New York",ui-serif,"Iowan Old Style","Palatino Linotype",Georgia,serif;
  --sans:-apple-system,BlinkMacSystemFont,"SF Pro Text","Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif;
  --glow1:rgba(46,196,182,.16);--glow2:rgba(242,135,90,.10);
}
@media (prefers-color-scheme:light){:root{
  --ink:#eef3f7;--ink2:#e6edf3;--panel:#ffffff;--panel2:#f4f8fb;--line:#d5e0ea;--line2:#c3d2e0;
  --text:#10263b;--soft:#35506a;--haze:#5f7a93;
  --lagoon:#0e9488;--lagoon-dim:rgba(14,148,136,.10);--ember:#c4511b;--ember-dim:rgba(196,81,27,.09);
  --warn:#8a5300;--warn-dim:rgba(214,150,30,.13);--me:#10263b;--focus:#0e9488;
  --glow1:rgba(14,148,136,.10);--glow2:rgba(196,81,27,.06);}}
*{box-sizing:border-box}
html,body{margin:0;height:100%}
body{background:var(--ink);color:var(--soft);font:15px/1.55 var(--sans);-webkit-font-smoothing:antialiased}
button,textarea,input{font:inherit;color:inherit}
button{cursor:pointer}
:focus-visible{outline:2px solid var(--focus);outline-offset:2px;border-radius:8px}
svg{display:block}

/* ---------- frame ---------- */
.app{display:grid;grid-template-columns:272px minmax(0,1fr);min-height:100vh}
.side{position:sticky;top:0;height:100vh;background:var(--ink2);border-right:1px solid var(--line);display:flex;flex-direction:column;padding:22px 16px 18px;gap:22px}
.main{position:relative;display:flex;flex-direction:column;min-width:0;
  background:radial-gradient(900px 520px at 50% -140px,var(--glow1),transparent 70%),radial-gradient(700px 420px at 92% 108%,var(--glow2),transparent 70%)}

/* ---------- sidebar ---------- */
.brand{display:flex;align-items:center;gap:11px;padding:0 6px}
.brand b{font:600 20px/1 var(--serif);color:var(--text);letter-spacing:.3px}
.brand small{display:block;font-size:12px;color:var(--haze);margin-top:3px}
.newchat{display:flex;align-items:center;gap:10px;width:100%;padding:10px 12px;border-radius:12px;border:1px solid var(--line2);background:var(--panel);color:var(--text);font-weight:600}
.newchat:hover{border-color:var(--lagoon)}
.sec h3{margin:0 6px 8px;font-size:13px;font-weight:600;color:var(--haze)}
.hist{list-style:none;margin:0;padding:0;display:flex;flex-direction:column;gap:2px;overflow:auto;max-height:34vh}
.hist button{display:flex;align-items:center;gap:9px;width:100%;text-align:left;border:0;background:transparent;padding:7px 8px;border-radius:9px;color:var(--soft);font-size:13.5px}
.hist button:hover{background:var(--panel)}
.hist span{white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.pip{flex:none;display:inline-block;width:7px;height:7px;border-radius:50%;background:var(--line2)}
.pip.small{background:var(--lagoon)}.pip.large{background:var(--ember)}
.empty-hist{margin:0 8px;font-size:13px;color:var(--haze)}
.tally{margin:0 6px}
.tally p{margin:0 0 8px;font-size:13.5px;color:var(--soft)}
.tally p strong{color:var(--text);font-weight:600}
.bar{display:flex;height:6px;border-radius:99px;overflow:hidden;background:var(--panel2)}
.bar i{display:block;height:100%;transition:width .4s ease}
.bar .k{background:var(--lagoon)}.bar .e{background:var(--ember)}
.key{margin:10px 6px 0;display:flex;flex-direction:column;gap:6px;font-size:12.5px;color:var(--haze)}
.key div{display:flex;align-items:center;gap:8px}
.side .grow{flex:1}
.status{display:flex;flex-direction:column;gap:7px;padding:12px;border:1px solid var(--line);border-radius:12px;background:var(--panel);font-size:13px}
.status div{display:flex;align-items:center;justify-content:space-between}
.status em{font-style:normal;color:var(--haze);font-size:12px}
.dot{display:inline-block;width:8px;height:8px;border-radius:50%;background:#6b7f93;margin-right:8px}
.dot.ok{background:#34d399}.dot.bad{background:#f87171}

/* ---------- top bar (phones) ---------- */
.topbar{display:none;align-items:center;justify-content:space-between;padding:12px 16px;border-bottom:1px solid var(--line);background:var(--ink2)}
.iconbtn{display:grid;place-items:center;width:38px;height:38px;border-radius:10px;border:1px solid var(--line2);background:var(--panel)}

/* ---------- conversation column ---------- */
.col{width:100%;max-width:800px;margin:0 auto;padding:0 24px}
.stage{display:flex;flex-direction:column}
body:not(.chatting) .main{justify-content:center}
body.chatting .stage{flex:1}
.hero p strong{color:var(--text)}
.hero{display:flex;flex-direction:column;align-items:center;text-align:center;padding:4vh 0 30px}
.ring{width:120px;height:120px;margin-bottom:26px}
.ring .arc{transition:stroke-dasharray .7s cubic-bezier(.3,.7,.2,1),stroke-dashoffset .7s cubic-bezier(.3,.7,.2,1)}
.hero h1{margin:0;font:500 clamp(30px,4.2vw,44px)/1.12 var(--serif);color:var(--text);letter-spacing:-.4px}
.hero p{margin:14px 0 0;max-width:520px;font-size:16px;color:var(--haze)}
#log{display:none;flex-direction:column;gap:22px;padding:28px 0 12px}
body.chatting .hero,body.chatting .ideas{display:none}
body.chatting #log{display:flex}

/* ---------- composer ---------- */
.dock{padding:8px 0 22px}
body.chatting .dock{position:sticky;bottom:0;background:linear-gradient(transparent,var(--ink) 26px);padding-top:26px}
.composer{border:1px solid var(--line2);background:var(--panel);border-radius:20px;padding:16px 16px 12px 18px;box-shadow:0 18px 50px -24px rgba(0,0,0,.55);transition:border-color .2s}
.composer:focus-within{border-color:var(--lagoon)}
textarea{display:block;width:100%;border:0;outline:0!important;resize:none;background:transparent;color:var(--text);font-size:16px;line-height:1.5;min-height:54px;max-height:240px}
textarea::placeholder{color:var(--haze)}
.tools{display:flex;align-items:center;gap:10px;margin-top:10px;flex-wrap:wrap}
.seg{display:inline-flex;padding:3px;border-radius:12px;background:var(--ink2);border:1px solid var(--line)}
.seg button{border:0;background:transparent;color:var(--haze);padding:6px 12px;border-radius:9px;font-size:13px;font-weight:600;white-space:nowrap}
.seg button[aria-checked="true"]{background:var(--panel2);color:var(--text);box-shadow:inset 0 0 0 1px var(--line2)}
.fast{display:inline-flex;align-items:center;gap:8px;padding:6px 12px 6px 8px;border-radius:12px;border:1px solid var(--line);background:var(--ink2);font-size:13px;font-weight:600;color:var(--haze)}
.fast[aria-pressed="true"]{color:var(--text);border-color:var(--lagoon);background:var(--lagoon-dim)}
.fast svg{color:var(--haze)}.fast[aria-pressed="true"] svg{color:var(--lagoon)}
.suggest{display:flex;align-items:center;flex-wrap:wrap;gap:6px 8px;margin:2px 0 4px;font-size:13.5px;color:var(--haze)}
.suggest[hidden]{display:none}
.suggest .pick{border:1px solid var(--line2);background:var(--ink2);color:var(--text);border-radius:10px;padding:5px 11px;font:inherit;text-align:left;cursor:pointer;max-width:100%}
.suggest .pick:hover,.suggest .pick:focus-visible{border-color:var(--lagoon)}
.suggest .x{border:0;background:none;color:var(--haze);font-size:18px;line-height:1;padding:2px 6px;border-radius:8px;cursor:pointer}
.suggest .x:hover{color:var(--text)}
.tools .grow{flex:1}
.send{display:grid;place-items:center;margin-left:auto;width:42px;height:42px;border-radius:50%;border:0;background:var(--lagoon);color:#06231f}
.send:hover{filter:brightness(1.08)}.send:disabled{opacity:.4;cursor:default}
.hint{margin:9px 4px 0;font-size:12.5px;color:var(--haze);display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap}

/* ---------- example questions ---------- */
.ideas{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;padding-bottom:8vh}
.idea{text-align:left;border:1px solid var(--line);background:color-mix(in srgb,var(--panel) 70%,transparent);border-radius:16px;padding:16px 16px 18px;color:var(--soft)}
.idea:hover{border-color:var(--line2);background:var(--panel)}
.idea b{display:block;font:600 16px/1.3 var(--serif);color:var(--text);margin-bottom:6px}
.idea span{display:block;font-size:13.5px;line-height:1.45;white-space:pre-line}

/* ---------- messages ---------- */
.q{align-self:flex-end;max-width:82%;background:var(--me);color:#f2f7fb;padding:12px 16px;border-radius:18px 18px 6px 18px;white-space:pre-wrap;overflow-wrap:anywhere}
.a{display:grid;grid-template-columns:32px minmax(0,1fr);gap:14px;align-items:start}
.a .mark{width:32px;height:32px;margin-top:2px}
.route{display:flex;align-items:center;gap:8px;font-size:13px;font-weight:600;margin-bottom:6px}
.route.small{color:var(--lagoon)}.route.large{color:var(--ember)}.route.none{color:var(--haze)}
.reply{font:500 22px/1.38 var(--serif);color:var(--text);white-space:pre-wrap;overflow-wrap:anywhere}
.meta{display:flex;flex-wrap:wrap;gap:6px;margin-top:10px}
.meta span{font-size:12.5px;color:var(--haze);padding:3px 9px;border-radius:99px;border:1px solid var(--line)}
.note{margin-top:12px;background:var(--warn-dim);color:var(--warn);padding:9px 12px;border-radius:12px;font-size:13.5px}
.more{margin-top:12px;border-top:1px solid var(--line);padding-top:4px}
details{border-bottom:1px solid var(--line)}
summary{list-style:none;cursor:pointer;display:flex;align-items:center;justify-content:space-between;padding:9px 2px;font-size:13.5px;font-weight:600;color:var(--soft)}
summary::-webkit-details-marker{display:none}
summary svg{transition:transform .2s;color:var(--haze)}
details[open] summary svg{transform:rotate(180deg)}
.full{white-space:pre-wrap;font-size:14.5px;color:var(--soft);max-height:340px;overflow:auto;padding:4px 2px 14px;overflow-wrap:anywhere}
.why{font-size:14px;color:var(--soft);padding:2px 2px 10px}
.kv{display:grid;grid-template-columns:max-content 1fr;gap:4px 18px;margin:0 2px 14px;padding:12px 14px;border-radius:12px;background:var(--ink2);font-size:12.5px;font-variant-numeric:tabular-nums}
.kv dt{color:var(--haze)}.kv dd{margin:0;color:var(--soft);overflow-wrap:anywhere}
.thinking{display:flex;align-items:center;gap:10px;color:var(--haze);font-size:14px;padding-top:6px}
.thinking i{width:7px;height:7px;border-radius:50%;background:var(--lagoon);animation:blink 1.2s infinite ease-in-out}
.thinking .secs{margin-left:auto;font-variant-numeric:tabular-nums;color:var(--haze)}
.thinking i:nth-child(2){animation-delay:.15s}.thinking i:nth-child(3){animation-delay:.3s;margin-right:4px}
@keyframes blink{0%,80%,100%{opacity:.25;transform:scale(.8)}40%{opacity:1;transform:scale(1)}}
.mark.busy .arc{animation:turn 1.6s linear infinite;transform-origin:50% 50%}
@keyframes turn{to{transform:rotate(360deg)}}
.err{color:var(--warn)}
@media (prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}

/* ---------- small screens ---------- */
.scrim{display:none}
@media (max-width:900px){
  .app{grid-template-columns:1fr}
  .topbar{display:flex}
  .side{position:fixed;left:0;top:0;bottom:0;width:284px;z-index:20;transform:translateX(-100%);transition:transform .25s ease}
  body.drawer .side{transform:none}
  body.drawer .scrim{display:block;position:fixed;inset:0;background:rgba(0,0,0,.45);z-index:15}
  .col{padding:0 16px}
  .hero{padding:6vh 0 22px}
  .ideas{grid-template-columns:1fr}
  .q{max-width:92%}
  .reply{font-size:20px}
}
@media (max-width:520px){.seg button{padding:6px 9px}.hint span:last-child{display:none}}
/* ---------- formatted answers ---------- */
.ans{min-width:0}
.reply.choice{display:flex;align-items:center;gap:12px}
.reply .letter{flex:none;display:grid;place-items:center;width:34px;height:34px;border-radius:10px;background:var(--panel2);border:1px solid var(--line2);font:700 17px/1 var(--sans);color:var(--text)}
.reply.number{font:600 30px/1.2 var(--serif);font-variant-numeric:tabular-nums}
.reply p{margin:0}
.prose{font-size:15.5px;line-height:1.65;color:var(--soft);overflow-wrap:anywhere}
.prose.long{margin-top:2px;color:var(--text)}
.prose.plain{white-space:pre-wrap}
.prose>*:first-child{margin-top:0}.prose>*:last-child{margin-bottom:0}
.prose p{margin:0 0 .8em}
.prose h1,.prose h2,.prose h3,.prose h4{font-family:var(--serif);color:var(--text);font-weight:600;line-height:1.3;margin:1.3em 0 .5em}
.prose h1{font-size:24px}.prose h2{font-size:21px}.prose h3{font-size:18px}.prose h4,.prose h5,.prose h6{font-size:16px}
.prose.long>h1:first-child,.prose.long>h2:first-child{font-size:24px;margin-bottom:.6em}
.prose ul,.prose ol{margin:0 0 .9em;padding-left:1.4em}
.prose li{margin:.25em 0}.prose li>p{margin:.2em 0}
.prose li::marker{color:var(--haze)}
.prose strong{color:var(--text);font-weight:650}
.prose a{color:var(--lagoon);text-underline-offset:2px}
.prose hr{border:0;border-top:1px solid var(--line);margin:1.4em 0}
.prose blockquote{margin:0 0 .9em;padding:.2em 0 .2em 14px;border-left:3px solid var(--line2);color:var(--haze)}
.prose code{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:.88em;background:var(--ink2);border:1px solid var(--line);border-radius:6px;padding:.1em .35em}
.prose pre{position:relative;margin:0 0 1em;background:var(--ink2);border:1px solid var(--line);border-radius:12px;padding:14px 16px;overflow:auto}
.prose pre code{background:none;border:0;padding:0;font-size:13.5px;line-height:1.55;color:var(--text)}
.prose .copy{position:absolute;top:8px;right:8px;font-size:12px;padding:3px 9px;border-radius:7px;border:1px solid var(--line2);background:var(--panel);color:var(--haze);opacity:0;transition:opacity .15s}
.prose pre:hover .copy,.prose .copy:focus-visible{opacity:1}
.tablewrap{overflow-x:auto;margin:0 0 1em;border:1px solid var(--line);border-radius:12px}
.prose table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}
.prose th,.prose td{padding:8px 12px;text-align:left;border-bottom:1px solid var(--line);vertical-align:top}
.prose th{background:var(--ink2);color:var(--text);font-weight:600}
.prose tr:last-child td{border-bottom:0}
.prose .katex{font-size:1.05em;color:var(--text)}
.prose .katex-display{margin:.6em 0 1em;overflow-x:auto;overflow-y:hidden;padding:4px 0}
.reply .katex{font-size:1em}
details .prose{padding:4px 2px 14px}
</style>
<link rel="stylesheet" href="/static/vendor/katex/katex.min.css">
<script src="/static/vendor/marked.min.js"></script>
<script src="/static/vendor/purify.min.js"></script>
<script src="/static/vendor/katex/katex.min.js"></script>
</head>
<body>
<svg width="0" height="0" style="position:absolute" aria-hidden="true">
  <symbol id="i-plus" viewBox="0 0 20 20"><path d="M10 4v12M4 10h12" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" fill="none"/></symbol>
  <symbol id="i-up" viewBox="0 0 20 20"><path d="M10 15V5M5.5 9.5 10 5l4.5 4.5" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" fill="none"/></symbol>
  <symbol id="i-laptop" viewBox="0 0 20 20"><path d="M4.5 5.5h11v7h-11zM2.5 15h15" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" fill="none"/></symbol>
  <symbol id="i-bolt" viewBox="0 0 20 20"><path d="M11 2 4.5 11H10l-1 7 6.5-9H10z" fill="currentColor"/></symbol>
  <symbol id="i-down" viewBox="0 0 20 20"><path d="m5.5 8 4.5 4.5L14.5 8" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" fill="none"/></symbol>
  <symbol id="i-menu" viewBox="0 0 20 20"><path d="M4 6h12M4 10h12M4 14h12" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" fill="none"/></symbol>
</svg>

<div class="app">
<aside class="side" id="side" aria-label="Session">
  <div class="brand">
    <svg width="34" height="34" viewBox="0 0 40 40" aria-hidden="true"><circle cx="20" cy="20" r="15" fill="none" stroke="var(--line2)" stroke-width="5"/>
      <circle cx="20" cy="20" r="15" fill="none" stroke="var(--lagoon)" stroke-width="5" stroke-linecap="round" stroke-dasharray="68 95" transform="rotate(-90 20 20)"/>
      <circle cx="20" cy="20" r="15" fill="none" stroke="var(--ember)" stroke-width="5" stroke-linecap="round" stroke-dasharray="14 95" stroke-dashoffset="-76" transform="rotate(-90 20 20)"/></svg>
    <div><b>CARE</b><small>Local first, certified</small></div>
  </div>
  <button class="newchat" id="newchat" type="button"><svg width="18" height="18"><use href="#i-plus"/></svg>New chat</button>
  <div class="sec">
    <h3>This session</h3>
    <ul class="hist" id="hist"></ul>
    <p class="empty-hist" id="histempty">Your questions will appear here.</p>
  </div>
  <div class="sec tally">
    <h3 style="margin-left:0">Where answers came from</h3>
    <p id="tallytext">No answers yet.</p>
    <div class="bar" aria-hidden="true"><i class="k" id="bk" style="width:0"></i><i class="e" id="be" style="width:0"></i></div>
    <div class="key">
      <div><i class="pip small"></i>On your computer: Phi-3-mini, nothing leaves this Mac</div>
      <div><i class="pip large"></i>Large model: gpt-oss-120b on Groq</div>
    </div>
  </div>
  <div class="grow"></div>
  <div class="status" aria-label="Model status">
    <div><span><i class="dot" id="d-small"></i>Local model</span><em id="t-small">checking</em></div>
    <div><span><i class="dot" id="d-large"></i>Large model</span><em id="t-large">checking</em></div>
  </div>
</aside>
<div class="scrim" id="scrim"></div>

<main class="main">
  <div class="topbar">
    <button class="iconbtn" id="menu" type="button" aria-label="Open session panel"><svg width="20" height="20"><use href="#i-menu"/></svg></button>
    <b style="font:600 18px var(--serif);color:var(--text)">CARE Chat</b>
    <button class="iconbtn" id="newchat2" type="button" aria-label="New chat"><svg width="18" height="18"><use href="#i-plus"/></svg></button>
  </div>

  <div class="stage col">
    <section class="hero" aria-live="polite">
      <svg class="ring" viewBox="0 0 120 120" aria-hidden="true">
        <circle cx="60" cy="60" r="48" fill="none" stroke="var(--line)" stroke-width="10"/>
        <circle id="arcK" class="arc" cx="60" cy="60" r="48" fill="none" stroke="var(--lagoon)" stroke-width="10" stroke-linecap="round" transform="rotate(-90 60 60)"/>
        <circle id="arcE" class="arc" cx="60" cy="60" r="48" fill="none" stroke="var(--ember)" stroke-width="10" stroke-linecap="round" transform="rotate(-90 60 60)"/>
        <circle cx="60" cy="60" r="30" fill="var(--panel)" stroke="var(--line)"/>
        <text id="ringtxt" x="60" y="66" text-anchor="middle" font-family="-apple-system,Segoe UI,sans-serif" font-size="17" font-weight="600" fill="var(--text)">15%</text>
      </svg>
      <h1 id="greet">Good evening.</h1>
      <p>Ask anything. Your computer answers first, and a question goes to the large model only when the local answer looks risky.</p>
    </section>
    <div id="log" aria-live="polite"></div>
  </div>

  <div class="dock col">
    <form class="composer" id="f">
      <textarea id="q" rows="2" placeholder="Ask a question…" aria-label="Your question"></textarea>
      <div class="suggest" id="sug" aria-live="polite" hidden><span>Did you mean</span>
        <button type="button" class="pick" id="sugtext" title="Put this question in the box (you can still edit it)"></button>
        <button type="button" class="x" id="sugx" aria-label="Dismiss suggestion" title="Dismiss">×</button></div>
      <div class="tools">
        <div class="seg" id="seg" role="radiogroup" aria-label="Accuracy target">
          <button type="button" role="radio" data-t="0.10" aria-checked="false">Most accurate</button>
          <button type="button" role="radio" data-t="0.15" aria-checked="true">Balanced</button>
          <button type="button" role="radio" data-t="0.20" aria-checked="false">Most local</button>
        </div>
        <button type="button" class="fast" id="fast" aria-pressed="true" title="Skip the extra local checks; unsure questions go straight to the large model">
          <svg width="16" height="16"><use href="#i-bolt"/></svg>Fast replies</button>
        <button type="button" class="fast" id="local" aria-pressed="false" title="Never send questions to the large model. Answers CARE would normally escalate are shown with a warning.">
          <svg width="16" height="16"><use href="#i-laptop"/></svg>Keep on my computer</button>
        <span class="grow"></span>
        <button class="send" id="send" type="submit" aria-label="Ask"><svg width="20" height="20"><use href="#i-up"/></svg></button>
      </div>
    </form>
    <p class="hint"><span id="seghint"></span><span>Enter to send, Shift+Enter for a new line</span></p>
  </div>

  <div class="ideas col" id="examples">
    <button class="idea" type="button" data-q="A shop sells pens at $3 each. Riya buys 4 pens and pays with a $20 note. How much change does she get?"><b>Maths</b><span>A shop sells pens at $3 each. Riya buys 4 pens and pays with a $20 note…</span></button>
    <button class="idea" type="button" data-q="What is the capital of Australia?"><b>A quick fact</b><span>What is the capital of Australia?</span></button>
    <button class="idea" type="button" data-q="Which planet is known as the red planet?&#10;A) Venus&#10;B) Mars&#10;C) Jupiter&#10;D) Saturn"><b>Multiple choice</b><span>Which planet is known as the red planet?
A) Venus  B) Mars  C) Jupiter  D) Saturn</span></button>
  </div>
</main>
</div>

<script>
const $=id=>document.getElementById(id);
const HINT={"0.10":"At most 10% wrong among multiple-choice and maths answers kept on your computer (short facts: 20%). More questions go to the large model.",
"0.15":"At most 15% wrong among multiple-choice and maths answers kept on your computer (short facts: 20%).",
"0.20":"At most 20% wrong among answers kept on your computer (multiple choice, maths, short facts). Most questions stay local."};
const SPLIT={"0.10":0.60,"0.15":0.72,"0.20":0.80};   // illustration only: how the ring divides at each setting
const C=2*Math.PI*48;
const STAGE={waiting:"Waiting for a free slot…",answering:"Answering on your computer…",
  checking:"Double-checking: 3 more tries on your computer…",large:"Asking the large model…"};
let target="0.15",fast=true,localOnly=false,asked=0,kept=0,large=0,busy=false;
function el(tag,cls,text){const n=document.createElement(tag);if(cls)n.className=cls;if(text!=null)n.textContent=text;return n;}
function svgUse(id,w){const s=document.createElementNS("http://www.w3.org/2000/svg","svg");s.setAttribute("width",w);s.setAttribute("height",w);
  const u=document.createElementNS("http://www.w3.org/2000/svg","use");u.setAttribute("href",id);s.appendChild(u);return s;}

/* greeting */
(function(){const h=new Date().getHours();$("greet").textContent=h<5?"Working late?":h<12?"Good morning.":h<17?"Good afternoon.":"Good evening.";})();

/* accuracy target + ring */
function ring(){const k=SPLIT[target]*C,gap=6;$("arcK").setAttribute("stroke-dasharray",(k-gap)+" "+C);
  $("arcE").setAttribute("stroke-dasharray",(C-k-gap)+" "+C);$("arcE").setAttribute("stroke-dashoffset",-k);
  $("ringtxt").textContent=Math.round(parseFloat(target)*100)+"%";}
function setTarget(b){[...$("seg").children].forEach(x=>x.setAttribute("aria-checked",x===b?"true":"false"));target=b.dataset.t;hint();ring();}
function hint(){$("seghint").textContent=localOnly?"Keep on my computer is on: nothing is sent to the large model, and answers CARE would normally escalate come with a warning.":HINT[target];}
$("seg").onclick=e=>{const b=e.target.closest("button");if(b)setTarget(b);};
$("seg").onkeydown=e=>{if(!["ArrowLeft","ArrowRight"].includes(e.key))return;const bs=[...$("seg").children];
  let i=bs.findIndex(b=>b.getAttribute("aria-checked")==="true")+(e.key==="ArrowRight"?1:-1);i=(i+bs.length)%bs.length;setTarget(bs[i]);bs[i].focus();};
setTarget($("seg").querySelector('[aria-checked="true"]'));
$("fast").onclick=()=>{fast=!fast;$("fast").setAttribute("aria-pressed",String(fast));};
$("local").onclick=()=>{localOnly=!localOnly;$("local").setAttribute("aria-pressed",String(localOnly));hint();};

/* status */
async function health(){try{const h=await (await fetch("/health")).json();
  $("d-small").className="dot "+(h.small_model?"ok":"bad");$("t-small").textContent=h.small_model?"ready":"not running";
  const lg=h.large_model_key&&h.groq_circuit&&h.groq_circuit.state!=="open";
  $("d-large").className="dot "+(lg?"ok":"bad");$("t-large").textContent=lg?"ready":(h.large_model_key?"paused":"no key");}catch(e){}}
health();setInterval(health,30000);

/* composer */
const q=$("q");
function grow(){q.style.height="auto";q.style.height=Math.min(q.scrollHeight,240)+"px";}
q.addEventListener("input",grow);
q.addEventListener("keydown",e=>{if(e.key==="Enter"&&!e.shiftKey){e.preventDefault();ask();}else if(e.key==="Escape"&&!$("sug").hidden){dismissSug();}});
/* "Did you mean": offered while typing, applied only if the user picks it; Enter always sends what is in the box */
let sugSeq=0,sugTimer=null;const dismissed=new Set();
function hideSug(){$("sug").hidden=true;}
function dismissSug(){dismissed.add(q.value.trim());hideSug();q.focus();}
q.addEventListener("input",()=>{hideSug();clearTimeout(sugTimer);sugSeq++;const t=q.value.trim();
  if(!t||t.length>160||t.includes("\n")||busy||dismissed.has(t))return;sugTimer=setTimeout(()=>fetchSug(t),700);});
async function fetchSug(t){const my=++sugSeq;
  try{const r=await fetch("/suggest",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({message:t})});
    const d=await r.json();if(my!==sugSeq||busy||q.value.trim()!==t||!d.suggestion)return;
    $("sugtext").textContent=d.suggestion;$("sug").hidden=false;}catch(e){}}
$("sugtext").onclick=()=>{q.value=$("sugtext").textContent;dismissed.add(q.value.trim());hideSug();grow();q.focus();q.setSelectionRange(q.value.length,q.value.length);};
$("sugx").onclick=dismissSug;
$("f").onsubmit=e=>{e.preventDefault();ask();};
$("examples").onclick=e=>{const b=e.target.closest("button");if(!b)return;q.value=b.dataset.q;grow();q.focus();};

/* session panel */
function tally(){const n=kept+large;$("tallytext").innerHTML="";
  if(!n){$("tallytext").textContent="No answers yet.";}else{const s=el("strong",null,kept+" of "+n);$("tallytext").append(s," answered on your computer");}
  $("bk").style.width=(n?100*kept/n:0)+"%";$("be").style.width=(n?100*large/n:0)+"%";}
function addHist(text,node){$("histempty").style.display="none";const li=el("li"),b=el("button");b.type="button";const p=el("i","pip");
  b.append(p,el("span",null,text.split("\n")[0]));b.onclick=()=>{node.scrollIntoView({behavior:"smooth",block:"start"});document.body.classList.remove("drawer");};
  li.appendChild(b);$("hist").prepend(li);return p;}
function newChat(){if(busy)return;$("log").innerHTML="";$("hist").innerHTML="";$("histempty").style.display="";kept=large=asked=0;tally();
  document.body.classList.remove("chatting","drawer");q.value="";grow();q.focus();}
$("newchat").onclick=newChat;$("newchat2").onclick=newChat;
$("menu").onclick=()=>document.body.classList.add("drawer");$("scrim").onclick=()=>document.body.classList.remove("drawer");

/* answers */
function markSvg(who,isBusy){const ns="http://www.w3.org/2000/svg",s=document.createElementNS(ns,"svg");s.setAttribute("viewBox","0 0 40 40");
  s.setAttribute("class","mark"+(isBusy?" busy":""));s.setAttribute("aria-hidden","true");
  const bg=document.createElementNS(ns,"circle");[["cx",20],["cy",20],["r",14],["fill","none"],["stroke","var(--line)"],["stroke-width",5]].forEach(([k,v])=>bg.setAttribute(k,v));s.appendChild(bg);
  const a=document.createElementNS(ns,"circle");const col=who==="small"?"var(--lagoon)":who==="large"?"var(--ember)":"var(--haze)";
  [["cx",20],["cy",20],["r",14],["fill","none"],["stroke",col],["stroke-width",5],["stroke-linecap","round"],["stroke-dasharray",isBusy?"22 88":"60 88"],["class","arc"],["transform","rotate(-90 20 20)"]].forEach(([k,v])=>a.setAttribute(k,v));
  s.appendChild(a);return s;}
/* ---------- formatted answers: Markdown + LaTeX, sanitised; plain text if the libraries did not load ---------- */
const MATH_RE=/(```[\s\S]*?```|~~~[\s\S]*?~~~|`[^`\n]+`)|\$\$([\s\S]+?)\$\$|\\\[([\s\S]+?)\\\]|\\\(([\s\S]+?)\\\)|\$([^\s$](?:[^$\n]*?[^\s$\\])?)\$(?!\d)/g;
const canRender=()=>!!(window.marked&&window.DOMPurify);
if(window.DOMPurify)DOMPurify.addHook("afterSanitizeAttributes",n=>{if(n.tagName==="A"){n.setAttribute("target","_blank");n.setAttribute("rel","noopener noreferrer");}});
function tex(src,display){if(!window.katex)return null;
  try{return katex.renderToString(src.trim(),{displayMode:display,throwOnError:false,strict:"ignore",trust:false,output:"html"});}catch(e){return null;}}
function mdHTML(text,inline){
  const math=[];
  const src=String(text||"").replace(/\r\n/g,"\n").replace(MATH_RE,(m,code,dd,db,ip,id)=>{
    if(code)return m;
    const display=dd!=null||db!=null, body=dd!=null?dd:db!=null?db:ip!=null?ip:id;
    const html=tex(body,display);if(html==null)return m;
    math.push(html);return "MATHPH"+(math.length-1)+"QX";});
  let html=inline?marked.parseInline(src,{gfm:true,breaks:true}):marked.parse(src,{gfm:true,breaks:true});
  html=DOMPurify.sanitize(html,{USE_PROFILES:{html:true},FORBID_TAGS:["img","picture","video","audio","source","iframe","form","input","button","textarea","select","style"],FORBID_ATTR:["style"]});   // no remote loads, no forms
  return html.replace(/MATHPH(\d+)QX/g,(m,i)=>math[+i]||m);}
function md(text,cls){const n=el("div",cls||"prose");
  if(!canRender()){n.classList.add("plain");n.textContent=String(text||"");return n;}
  try{n.innerHTML=mdHTML(text,false);}catch(e){n.classList.add("plain");n.textContent=String(text||"");return n;}
  n.querySelectorAll("table").forEach(t=>{const w=el("div","tablewrap");t.parentNode.insertBefore(w,t);w.appendChild(t);});
  n.querySelectorAll("pre").forEach(p=>{const b=el("button","copy","Copy");b.type="button";
    b.onclick=()=>{navigator.clipboard&&navigator.clipboard.writeText(p.innerText.replace(/Copy$/,"")).then(()=>{b.textContent="Copied";setTimeout(()=>b.textContent="Copy",1200);});};p.appendChild(b);});
  return n;}
function mdInline(text,cls){const n=el("div",cls);
  if(!canRender()){n.textContent=String(text||"");return n;}
  try{n.innerHTML=mdHTML(text,true);}catch(e){n.textContent=String(text||"");}return n;}
function section(title,body,open){const d=el("details"),s=el("summary");if(open)d.open=true;s.append(el("span",null,title),svgUse("#i-down",16));d.append(s,body);return d;}
function headline(d){
  if(d.layout==="long")return null;
  if(d.choice){const h=el("div","reply choice");h.append(el("span","letter",d.choice.letter),mdInline(d.choice.text,"opt"));return h;}
  if(d.question_type==="Math / number"&&/^-?[\d.,\/ ]+$/.test(String(d.reply||"").trim())){const h=el("div","reply number");h.textContent=d.reply;return h;}
  return mdInline(d.reply,"reply");}
function render(wrap,d,pip){const who=d.answered_by==="small"?"small":d.answered_by==="large"?"large":"none";
  wrap.innerHTML="";wrap.appendChild(markSvg(who,false));const box=el("div","ans");
  box.appendChild(el("div","route "+who,who==="small"?"Answered on your computer":who==="large"?"Answered by the large model":"No answer"));
  const h=headline(d);if(h)box.appendChild(h);
  if(d.layout==="long"&&d.body)box.appendChild(md(d.body,"prose long"));
  const m=el("div","meta");if(d.question_type)m.appendChild(el("span",null,d.question_type));
  if(d.target!=null)m.appendChild(el("span",null,"Target "+Math.round(d.target*100)+"%"));
  if(d.seconds!=null)m.appendChild(el("span",null,d.seconds.toFixed(1)+" s"+(d.cached&&!d.remembered?", repeat":"")));
  if(d.remembered)m.appendChild(el("span",null,"Remembered from earlier in this session"));
  if(d.local_only)m.appendChild(el("span",null,"Kept on your computer"));box.appendChild(m);
  (d.notes||[]).forEach(t=>box.appendChild(el("div","note",t)));
  const more=el("div","more");
  const body=d.layout==="long"?null:(d.body||d.full_answer);
  if(body)more.appendChild(section(d.body_label||"Full answer",md(body,"prose"),false));
  const w=el("div");w.appendChild(el("div","why",d.answered_by_label+". "+d.why));
  const kv=el("dl","kv");Object.entries(d.details||{}).forEach(([k,v])=>{kv.append(el("dt",null,k.replace(/_/g," ")),el("dd",null,v==null?"–":String(v)));});
  w.appendChild(kv);more.appendChild(section("Why this route?",w));box.appendChild(more);wrap.appendChild(box);
  if(who==="small"){kept++;pip.classList.add("small");}else if(who==="large"){large++;pip.classList.add("large");}tally();}
function fail(wrap,text){wrap.innerHTML="";wrap.appendChild(markSvg("none",false));const box=el("div");box.appendChild(el("div","route none","No answer"));
  box.appendChild(el("div","note",text));wrap.appendChild(box);}
async function ask(){const text=q.value.trim();if(!text||busy)return;busy=true;$("send").disabled=true;
  clearTimeout(sugTimer);sugSeq++;hideSug();
  document.body.classList.add("chatting");q.value="";grow();
  const qn=el("div","q",text);$("log").appendChild(qn);const pip=addHist(text,qn);
  const wrap=el("div","a");wrap.appendChild(markSvg("small",true));const th=el("div","thinking");
  const lbl=el("span",null,"Starting…"),secs=el("span","secs","");th.append(el("i"),el("i"),el("i"),lbl,secs);
  wrap.appendChild(th);$("log").appendChild(wrap);wrap.scrollIntoView({block:"end"});
  const pid=(window.crypto&&crypto.randomUUID)?crypto.randomUUID():String(Date.now())+Math.random().toString(16).slice(2);
  const t0=Date.now();let stage="";
  const tick=setInterval(()=>{secs.textContent=Math.floor((Date.now()-t0)/1000)+" s";},250);
  const poll=setInterval(async()=>{try{const p=await (await fetch("/progress/"+pid)).json();if(p.stage&&STAGE[p.stage]&&p.stage!==stage){stage=p.stage;lbl.textContent=STAGE[stage];}}catch(e){}},500);
  try{const r=await fetch("/chat",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({message:text,target:parseFloat(target),fast:fast,local_only:localOnly,progress_id:pid})});
    const d=await r.json();if(!r.ok||d.error)fail(wrap,d.error||d.detail||"The request failed. Try again.");else render(wrap,d,pip);}
  catch(e){fail(wrap,"CARE isn't reachable. Check that the CARE window is still open, then try again.");}
  clearInterval(tick);clearInterval(poll);
  busy=false;$("send").disabled=false;q.focus();qn.scrollIntoView({behavior:"smooth",block:"start"});health();}
</script></body></html>"""
