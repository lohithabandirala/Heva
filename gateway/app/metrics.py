"""
In-process metrics: counters, rolling latency percentiles, request rate,
batch-size distribution. Exposed as JSON (/metrics) and Prometheus text
(/metrics/prometheus).

Latency percentiles are computed over a rolling window of the most recent
samples (default 5,000 per series) rather than since process start, so the
numbers describe *now*, which is what you want during an incident. Total request
latency, queue wait and model-backend latency are separate series, so you can
tell "the model got slow" apart from "we are queueing" apart from "embedding
is slow".
"""
from __future__ import annotations

import time
from collections import Counter, deque
from typing import Deque, Dict, Iterable, Tuple

import numpy as np


class Rolling:
    def __init__(self, maxlen: int = 5000) -> None:
        self.samples: Deque[float] = deque(maxlen=maxlen)
        self.count = 0
        self.total = 0.0

    def add(self, v: float) -> None:
        self.samples.append(v)
        self.count += 1
        self.total += v

    def summary(self) -> dict:
        if not self.samples:
            return {"count": self.count, "p50": None, "p95": None, "p99": None, "mean": None, "max": None}
        a = np.fromiter(self.samples, dtype=np.float64)
        p50, p95, p99 = np.percentile(a, [50, 95, 99])
        return {"count": self.count, "window": len(a), "p50": round(p50, 2), "p95": round(p95, 2),
                "p99": round(p99, 2), "mean": round(float(a.mean()), 2), "max": round(float(a.max()), 2)}


class RateMeter:
    """Requests per second over the last `window_s` seconds (1-second buckets)."""

    def __init__(self, window_s: int = 60) -> None:
        self.window_s = window_s
        self.buckets: Deque[Tuple[int, int]] = deque()

    def mark(self, n: int = 1) -> None:
        sec = int(time.time())
        if self.buckets and self.buckets[-1][0] == sec:
            self.buckets[-1] = (sec, self.buckets[-1][1] + n)
        else:
            self.buckets.append((sec, n))
        self._trim(sec)

    def _trim(self, now: int) -> None:
        while self.buckets and self.buckets[0][0] <= now - self.window_s:
            self.buckets.popleft()

    def rate(self, last_s: int) -> float:
        now = int(time.time())
        self._trim(now)
        n = sum(c for s, c in self.buckets if s > now - last_s)
        return round(n / last_s, 2)


class Metrics:
    def __init__(self) -> None:
        self.started = time.time()
        self.requests = Counter()      # by outcome: ok / error / rejected / overloaded
        self.cache_outcomes = Counter()  # hit / miss / degraded_hit / bypass
        self.errors = Counter()        # by error type
        self.rate = RateMeter()
        self.total_latency = Rolling()
        self.model_latency = Rolling()     # per backend call (batch), as seen by the gateway
        self.model_inference = Rolling()   # pure inference time reported by the backend
        self.queue_wait = Rolling()        # time a request sat in the batcher before dispatch
        self.embed_latency = Rolling()
        self.batch_sizes = Counter()
        self.batch_count = 0
        self.batched_requests = 0
        self.batch_flush_reason = Counter()  # window / full / disabled
        self.backend_calls = Counter()       # ok / error / timeout

    def observe_batch(self, size: int, reason: str) -> None:
        self.batch_count += 1
        self.batched_requests += size
        self.batch_sizes[size] += 1
        self.batch_flush_reason[reason] += 1

    def batch_distribution(self) -> Dict[str, int]:
        buckets = [(1, 1), (2, 4), (5, 8), (9, 16), (17, 32), (33, 64), (65, 10**9)]
        out: Dict[str, int] = {}
        for lo, hi in buckets:
            n = sum(c for s, c in self.batch_sizes.items() if lo <= s <= hi)
            label = str(lo) if lo == hi else (f"{lo}-{hi}" if hi < 10**9 else f"{lo}+")
            out[label] = n
        return out


def prometheus_lines(prefix: str, d: dict) -> Iterable[str]:
    """Flatten a nested dict of numbers into Prometheus gauge lines."""
    for k, v in d.items():
        name = f"{prefix}_{k}".replace("-", "_").replace(".", "_")
        if isinstance(v, dict):
            yield from prometheus_lines(name, v)
        elif isinstance(v, bool):
            yield f"{name} {int(v)}"
        elif isinstance(v, (int, float)) and v is not None:
            yield f"{name} {v}"
