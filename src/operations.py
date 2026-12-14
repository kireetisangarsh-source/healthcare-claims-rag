"""Bounded process-local telemetry and shared request budget for a private demo."""
import os
import time
import threading
from collections import Counter, deque

class RateLimiter:
    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.lock = threading.Lock()
        self.events = deque()

    def allow(self):
        limit = max(1, min(600, int(os.getenv("RAG_REQUESTS_PER_MINUTE", "30"))))
        with self.lock:
            now = self.clock()
            while self.events and self.events[0] <= now - 60:
                self.events.popleft()
            if len(self.events) >= limit:
                return False
            self.events.append(now)
            return True

limiter = RateLimiter()
_lock = threading.Lock()
_counts = Counter()
_recent = deque(maxlen=1000)

def observe(mode, stages):
    with _lock:
        _counts["requests"] += 1
        _counts["mode_" + mode] += 1
        for key in ("input_tokens", "output_tokens", "embedding_tokens"):
            _counts[key] += int(stages.get(key, 0))
        _recent.append(float(stages.get("total_ms", 0)))

def metrics_snapshot():
    with _lock:
        values = sorted(_recent)
        return {"scope": "single process since startup",
                "counts": dict(_counts), "latency_sample": len(values),
                "mean_ms": sum(values)/len(values) if values else None}
