"""Simple chat front-end for CARE: one text box + an accuracy setting. Question type is detected automatically."""
from typing import Optional

from pydantic import BaseModel, Field

LET = "ABCD"


class ChatRequest(BaseModel):
    message: str = Field(..., description="Anything the user types. Multiple choice is detected from A)/B)/C)/D) options.")
    target: Optional[float] = Field(None, description="0.10 most accurate, 0.15 balanced (default), 0.20 most local")
    fast: bool = Field(True, description="Fast replies: skip the extra local checks; unsure questions go straight to the large model")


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
    if dec in ("escalate", "fallback_small", "unavailable"):
        return "The local model looked unsure, so CARE sent the question to the large model."
    return ""


def _risk_note(out):
    r = out.get("risk_calibrated")
    if r is None:
        return ""
    return " Estimated chance the local answer was wrong: %d%%." % int(round(100 * r))


def chat_view(out, kind, opts):
    dec = out.get("decision")
    ans = out.get("answer")
    full = out.get("answer_text") or ""
    if dec == "unavailable":
        reply = "Sorry, neither the local model nor the large model is available right now. Please check that Ollama is running and try again."
    elif kind == "mc" and opts and ans in LET:
        reply = "%s) %s" % (ans, opts[LET.index(ans)])
    elif kind == "numeric" and ans not in (None, ""):
        reply = str(ans)
    else:
        reply = str(ans if ans not in (None, "") else full).strip()
    notes = []
    if dec == "fallback_small":
        notes.append("The large model was unavailable, so this answer comes from the local model only. Please double-check it.")
    w = str(out.get("warning") or "")
    if w.startswith("verify this"):
        notes.append("Two large models disagreed on this question. Please verify the answer.")
    if out.get("novel_query"):
        notes.append("This question is unlike the ones CARE was calibrated on, so its error guarantee may not apply.")
    if "could not be parsed" in w:
        notes.append("The large model's answer had an unusual format; see the full answer.")
    who = out.get("answered_by")
    show_full = bool(full.strip()) and full.strip() != reply.strip()
    if kind == "mc" and len(full.strip()) <= 3:                 # a bare letter adds nothing to "B) Mars"
        show_full = False
    return {
        "reply": reply,
        "full_answer": full if show_full else None,
        "answered_by": who,
        "answered_by_label": {"small": "Answered on your computer (Phi-3-mini)",
                              "large": "Answered by the large model (gpt-oss-120b on Groq)"}.get(who, "No answer"),
        "question_type": KIND_LABEL.get(kind, kind),
        "notes": notes,
        "why": _why(out) + _risk_note(out),
        "target": out.get("target"),
        "seconds": out.get("latency_s"),
        "cached": bool(out.get("cached")),
        "details": {k: out.get(k) for k in ("decision", "lane", "fast_mode", "risk_calibrated", "risk_stage1", "risk_stage2", "threshold", "small_calls",
                                            "request_id", "model_fingerprint")},
    }


CHAT_PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>CARE Chat</title>
<style>
:root{--bg:#f6f7f9;--panel:#fff;--text:#1d2330;--muted:#667085;--line:#e4e7ec;--accent:#2f6fed;--local:#0f9d58;--large:#2f6fed;--warn:#b54708;--warnbg:#fffaeb;--me:#e8efff}
@media (prefers-color-scheme:dark){:root{--bg:#111418;--panel:#1a1f26;--text:#e7eaf0;--muted:#98a2b3;--line:#2a313b;--accent:#6c9cff;--local:#3ecf8e;--large:#6c9cff;--warn:#fdb022;--warnbg:#2b2112;--me:#22314d}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:16px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif}
.wrap{max-width:820px;margin:0 auto;min-height:100vh;display:flex;flex-direction:column;padding:0 16px}
header{display:flex;align-items:center;justify-content:space-between;padding:18px 0 10px;gap:12px;flex-wrap:wrap}
h1{font-size:20px;margin:0}h1 span{color:var(--muted);font-weight:400;font-size:14px;margin-left:8px}
.status{font-size:13px;color:var(--muted);display:flex;gap:12px}.dot{display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:5px;background:#999}
.ok{background:var(--local)}.bad{background:#d92d20}
.seg{display:flex;background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:3px;gap:3px}
.seg button{flex:1;border:0;background:transparent;color:var(--text);padding:8px 10px;border-radius:7px;cursor:pointer;font-size:14px}
.seg button.on{background:var(--accent);color:#fff}
.hint{font-size:13px;color:var(--muted);margin:6px 2px 0}
.fastsw{display:block;font-size:14px;margin:8px 2px 0;cursor:pointer}.fastsw span{color:var(--muted);font-size:13px}
#log{flex:1;padding:18px 0;display:flex;flex-direction:column;gap:14px}
.msg{max-width:88%;padding:12px 14px;border-radius:12px;white-space:pre-wrap;word-wrap:break-word}
.me{align-self:flex-end;background:var(--me)}
.bot{align-self:flex-start;background:var(--panel);border:1px solid var(--line)}
.reply{font-size:18px;font-weight:600}
.meta{display:flex;flex-wrap:wrap;gap:8px;margin-top:8px;font-size:12.5px;color:var(--muted);align-items:center}
.badge{padding:2px 8px;border-radius:999px;color:#fff;font-weight:600}.b-small{background:var(--local)}.b-large{background:var(--large)}.b-none{background:#98a2b3}
.note{margin-top:8px;background:var(--warnbg);color:var(--warn);padding:8px 10px;border-radius:8px;font-size:14px}
details{margin-top:8px;font-size:13.5px;color:var(--muted)}summary{cursor:pointer}
.full{margin-top:6px;white-space:pre-wrap;color:var(--text);font-size:14.5px;max-height:320px;overflow:auto;border-left:3px solid var(--line);padding-left:10px}
table{border-collapse:collapse;margin-top:6px}td{padding:2px 10px 2px 0;font-family:ui-monospace,Menlo,monospace;font-size:12.5px}
.thinking{color:var(--muted);font-style:italic}
form{position:sticky;bottom:0;background:var(--bg);padding:10px 0 18px}
.box{display:flex;gap:8px;background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:8px}
textarea{flex:1;border:0;outline:0;resize:none;background:transparent;color:var(--text);font:inherit;min-height:44px;max-height:220px}
.send{border:0;background:var(--accent);color:#fff;border-radius:9px;padding:0 18px;font-weight:600;cursor:pointer}.send:disabled{opacity:.5;cursor:default}
.empty{color:var(--muted);text-align:center;margin-top:40px}.empty b{color:var(--text)}
</style></head><body><div class="wrap">
<header><h1>CARE Chat<span>local first, large model when needed</span></h1>
<div class="status"><span><i class="dot" id="d-small"></i>Local model</span><span><i class="dot" id="d-large"></i>Large model</span></div></header>
<div>
  <div class="seg" id="seg">
    <button type="button" data-t="0.10">Most accurate</button>
    <button type="button" data-t="0.15" class="on">Balanced</button>
    <button type="button" data-t="0.20">Most local</button>
  </div>
  <label class="fastsw"><input type="checkbox" id="fast" checked> Fast replies <span>(skip extra local checks; unsure questions go straight to the large model)</span></label>
  <div class="hint" id="seghint"></div>
</div>
<div id="log"><div class="empty" id="empty"><b>Ask anything.</b><br>Maths, facts, or multiple choice: put options on separate lines, e.g.<br>
<code>Which planet is red?<br>A) Venus<br>B) Mars<br>C) Jupiter<br>D) Saturn</code></div></div>
<form id="f"><div class="box"><textarea id="q" placeholder="Type your question… (Enter to send, Shift+Enter for a new line)"></textarea>
<button class="send" id="send">Ask</button></div></form>
</div>
<script>
const HINT={"0.10":"At most 10% wrong among answers kept on your computer. More questions go to the large model.",
"0.15":"At most 15% wrong among answers kept on your computer. Recommended.",
"0.20":"At most 20% wrong among answers kept on your computer. Most questions stay local and private."};
let target="0.15";const seg=document.getElementById("seg"),hint=document.getElementById("seghint");hint.textContent=HINT[target];
seg.onclick=e=>{const b=e.target.closest("button");if(!b)return;[...seg.children].forEach(x=>x.classList.remove("on"));b.classList.add("on");target=b.dataset.t;hint.textContent=HINT[target];};
const log=document.getElementById("log"),q=document.getElementById("q"),send=document.getElementById("send");
function el(tag,cls,text){const n=document.createElement(tag);if(cls)n.className=cls;if(text!=null)n.textContent=text;return n;}
function add(n){const e=document.getElementById("empty");if(e)e.remove();log.appendChild(n);window.scrollTo(0,document.body.scrollHeight);}
async function health(){try{const h=await (await fetch("/health")).json();
document.getElementById("d-small").className="dot "+(h.small_model?"ok":"bad");
const lg=h.large_model_key&&h.groq_circuit&&h.groq_circuit.state!=="open";document.getElementById("d-large").className="dot "+(lg?"ok":"bad");}catch(e){}}
health();setInterval(health,30000);
function render(b,d){b.innerHTML="";b.appendChild(el("div","reply",d.reply));
const m=el("div","meta");const who=d.answered_by==="small"?"b-small":d.answered_by==="large"?"b-large":"b-none";
m.appendChild(el("span","badge "+who,d.answered_by==="small"?"On your computer":d.answered_by==="large"?"Large model":"No answer"));
m.appendChild(el("span",null,d.question_type));if(d.seconds!=null)m.appendChild(el("span",null,d.seconds.toFixed(1)+" s"+(d.cached?" (repeat, instant)":"")));b.appendChild(m);
(d.notes||[]).forEach(t=>b.appendChild(el("div","note",t)));
if(d.full_answer){const x=el("details");x.appendChild(el("summary",null,"Show full answer"));x.appendChild(el("div","full",d.full_answer));b.appendChild(x);}
const w=el("details");w.appendChild(el("summary",null,"Why this route?"));w.appendChild(el("div",null,d.answered_by_label+". "+d.why));
const t=el("table");Object.entries(d.details||{}).forEach(([k,v])=>{const r=el("tr");r.appendChild(el("td",null,k));r.appendChild(el("td",null,v==null?"-":String(v)));t.appendChild(r);});
w.appendChild(t);b.appendChild(w);}
async function ask(){const text=q.value.trim();if(!text)return;q.value="";add(el("div","msg me",text));
const b=el("div","msg bot");b.appendChild(el("div","thinking",document.getElementById("fast").checked?"Thinking…":"Thinking… (with extra checks, word problems can take 10–40 s on this computer)"));add(b);send.disabled=true;
try{const r=await fetch("/chat",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({message:text,target:parseFloat(target),fast:document.getElementById("fast").checked})});
const d=await r.json();if(!r.ok||d.error){b.innerHTML="";b.appendChild(el("div","note",d.error||d.detail||"Request failed."));}else render(b,d);}
catch(e){b.innerHTML="";b.appendChild(el("div","note","Could not reach the CARE service. Is it still running?"));}
send.disabled=false;q.focus();window.scrollTo(0,document.body.scrollHeight);health();}
document.getElementById("f").onsubmit=e=>{e.preventDefault();ask();};
q.addEventListener("keydown",e=>{if(e.key==="Enter"&&!e.shiftKey){e.preventDefault();ask();}});
</script></body></html>"""
