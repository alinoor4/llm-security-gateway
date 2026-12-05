"""In-memory request metrics. Prompt text is never stored: it may contain secrets."""

import threading
import time
from collections import deque

import config

logs = deque(maxlen=config.LOG_MAX_ENTRIES)
_totals = {"requests": 0, "latency_sum": 0.0, "decisions": {"ALLOW": 0, "MASK": 0, "BLOCK": 0}}
_lock = threading.Lock()  # /analyze is a sync endpoint, so FastAPI runs it on a thread pool


def log_request(decision, latency, injection_score, pii_count, input_length):
    if not config.ENABLE_LOGGING:
        return
    with _lock:
        logs.append({
            "timestamp": time.time(),
            "decision": decision,
            "latency": latency,
            "injection_score": injection_score,
            "pii_count": pii_count,
            "input_length": input_length,
        })
        _totals["requests"] += 1
        _totals["latency_sum"] += latency
        _totals["decisions"][decision] += 1


def get_metrics():
    with _lock:
        total = _totals["requests"]
        return {
            "total_requests": total,
            "average_latency": _totals["latency_sum"] / total if total else 0,
            "decisions": dict(_totals["decisions"]),
        }
