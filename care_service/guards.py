"""Operational guards: Groq circuit breaker, rolling 24 h token budget, metrics. All thread-safe."""
import collections
import threading
import time


class CircuitBreaker(object):
    """closed -> (N consecutive large-model failures) -> open for `cooldown` s -> half-open (one trial) -> closed."""

    def __init__(self, failures=3, cooldown_s=120.0, clock=time.time):
        self.limit, self.cooldown, self.clock = failures, cooldown_s, clock
        self.fails, self.open_until, self.reason = 0, 0.0, None
        self._trial = False
        self._lock = threading.Lock()

    def state(self):
        now = self.clock()
        if self.open_until > now:
            return "open"
        return "half_open" if self.open_until > 0 else "closed"

    def allow(self):
        with self._lock:
            st = self.state()
            if st == "closed":
                return True
            if st == "half_open" and not self._trial:
                self._trial = True                  # let exactly one request test Groq
                return True
            return False

    def release(self):
        """The request that got the half-open trial never called the large model: give the trial back."""
        with self._lock:
            self._trial = False

    def success(self):
        with self._lock:
            self.fails, self.open_until, self.reason, self._trial = 0, 0.0, None, False

    def failure(self, reason, cooldown_s=None):
        with self._lock:
            self.fails += 1
            self._trial = False
            if cooldown_s is not None or self.fails >= self.limit:
                self.open_until = self.clock() + (cooldown_s if cooldown_s is not None else self.cooldown)
                self.reason = reason

    def info(self):
        return {"state": self.state(), "consecutive_failures": self.fails, "reason": self.reason,
                "retry_in_s": max(0, round(self.open_until - self.clock())) if self.state() == "open" else 0}


class TokenBudget(object):
    """Groq tokens used in the last 24 h (Groq's free tier is a rolling window)."""

    def __init__(self, daily_budget, clock=time.time):
        self.budget, self.clock = daily_budget, clock
        self.events = collections.deque()
        self._lock = threading.Lock()

    def _trim(self):
        cut = self.clock() - 86400
        while self.events and self.events[0][0] < cut:
            self.events.popleft()

    def used(self):
        with self._lock:
            self._trim()
            return sum(t for _, t in self.events)

    def add(self, tokens):
        if tokens:
            with self._lock:
                self.events.append((self.clock(), int(tokens)))

    def allow(self):
        return self.used() < self.budget


class Metrics(object):
    def __init__(self):
        self.started = time.time()
        self.counts = collections.Counter()
        self.lat = collections.deque(maxlen=1000)
        self._lock = threading.Lock()

    def record(self, res=None, latency=None, event=None):
        with self._lock:
            self.counts["requests"] += 1
            if event:
                self.counts[event] += 1
            if res:
                self.counts["decision_" + str(res.get("decision"))] += 1
                self.counts["format_" + str(res.get("format"))] += 1
                lane = str(res.get("lane") or "").split(" ")[0]
                self.counts["lane_" + lane] += 1
                if res.get("novel_query"):
                    self.counts["novel_queries"] += 1
                if res.get("warning"):
                    self.counts["warnings"] += 1
                self.counts["small_calls"] += int(res.get("small_calls") or 0)
            if latency is not None:
                self.lat.append(latency)

    def snapshot(self):
        with self._lock:
            c = dict(self.counts)
            lat = sorted(self.lat)
        answered = sum(v for k, v in c.items() if k.startswith("decision_"))
        esc = c.get("decision_escalate", 0)
        q = (lambda p: round(lat[min(len(lat) - 1, int(p * len(lat)))], 3)) if lat else (lambda p: None)
        return {"uptime_s": round(time.time() - self.started), "counts": c,
                "escalation_rate": round(esc / answered, 4) if answered else None,
                "kept_local_rate": round(c.get("decision_keep_small", 0) / answered, 4) if answered else None,
                "latency_s": {"p50": q(0.5), "p95": q(0.95), "max": lat[-1] if lat else None}}
