"""Live progress for the chat page: which routing stage a request is in. Display only.

The router calls emit(stage) at stage boundaries; nothing is recorded unless the calling thread registered a
listener (the web service does this for requests that carry a progress_id). It never changes a routing result."""
import threading

_local = threading.local()


def set_listener(fn):
    """Register fn(stage) for routing done in the current thread (None to clear)."""
    _local.fn = fn


def emit(stage):
    fn = getattr(_local, "fn", None)
    if fn is not None:
        try:
            fn(stage)
        except Exception:
            pass
