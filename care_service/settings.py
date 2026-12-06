"""Service settings (environment variables)."""
import os


def _f(name, default):
    return float(os.environ.get(name, default))


from care_collect.paths import ARTIFACT_DIR, LOG_DIR  # noqa: E402
REQUEST_TIMEOUT_S = _f("CARE_REQUEST_TIMEOUT", "90")        # whole /ask request, incl. all model calls
MAX_CONCURRENT = int(os.environ.get("CARE_MAX_CONCURRENT", "2"))   # 8 GB Mac: Ollama is the bottleneck
QUEUE_WAIT_S = _f("CARE_QUEUE_WAIT", "30")                  # wait this long for a free slot, else 503
BREAKER_FAILURES = int(os.environ.get("CARE_BREAKER_FAILURES", "3"))
BREAKER_COOLDOWN_S = _f("CARE_BREAKER_COOLDOWN", "120")
QUOTA_COOLDOWN_S = _f("CARE_QUOTA_COOLDOWN", "3600")        # after a 'daily quota' error
GROQ_DAILY_TOKEN_BUDGET = int(os.environ.get("CARE_GROQ_DAILY_BUDGET", "180000"))  # free tier is 200K / rolling 24 h
LOG_PATH = os.environ.get("CARE_LOG", os.path.join(LOG_DIR, "care_requests.jsonl"))
LOG_QUERY_TEXT = os.environ.get("CARE_LOG_QUERY_TEXT", "0") == "1"   # default: store only a hash + length
# Host names the service answers to (DNS-rebinding guard for a service bound to this computer). Add a host name or IP
# here when serving on a network, e.g. CARE_ALLOWED_HOSTS="127.0.0.1,localhost,my-mac.local".
ALLOWED_HOSTS = [h.strip() for h in os.environ.get("CARE_ALLOWED_HOSTS", "127.0.0.1,localhost,[::1]").split(",") if h.strip()]
API_KEY = os.environ.get("CARE_API_KEY")                     # if set, clients must send header X-API-Key
MAX_QUERY_CHARS = int(os.environ.get("CARE_MAX_QUERY_CHARS", "50000"))
KEEP_WARM_S = _f("CARE_KEEP_WARM", "240")                    # ping the small model this often (Ollama unloads after 5 min idle); 0 = off
CACHE_SIZE = int(os.environ.get("CARE_CACHE_SIZE", "500"))    # exact-repeat answer cache (0 = off)
CACHE_TTL_S = _f("CARE_CACHE_TTL", "0")                       # seconds; 0 = keep until CARE restarts (memory only, never on disk)
# Chat page question helper: restate short or misspelt messages with the local model before routing. Off by default:
# on 32 ad-hoc short phrases it changed the route of 3 (1 kept locally instead of escalated, 2 the other way) and adds
# up to a few seconds (research/12_helper). CARE_QUESTION_HELPER=1 turns it on.
QUESTION_HELPER = os.environ.get("CARE_QUESTION_HELPER", "0") == "1"
AUDIT_RATE = _f("CARE_AUDIT_RATE", "0")                       # share of KEPT local answers re-checked by the large model (e.g. 0.05)
AUDIT_LOG = os.environ.get("CARE_AUDIT_LOG", os.path.join(LOG_DIR, "care_audits.jsonl"))
MONITOR_WINDOW = int(os.environ.get("CARE_MONITOR_WINDOW", "500"))
