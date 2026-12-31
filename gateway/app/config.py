"""All tunables in one place, read from environment variables (see docker-compose.yml)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field


def _f(name: str, default: float) -> float:
    return float(os.getenv(name, default))


def _i(name: str, default: int) -> int:
    return int(os.getenv(name, default))


def _b(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).lower() in {"1", "true", "yes", "on"}


@dataclass
class BatchingConfig:
    enabled: bool = field(default_factory=lambda: _b("BATCH_ENABLED", True))
    window_ms: float = field(default_factory=lambda: _f("BATCH_WINDOW_MS", 50))
    max_batch_size: int = field(default_factory=lambda: _i("BATCH_MAX_SIZE", 32))
    # How many batches may be in flight to the backend at once. While one batch
    # is running on the model, the next one is already being collected.
    max_inflight_batches: int = field(default_factory=lambda: _i("BATCH_MAX_INFLIGHT", 2))
    # Back-pressure: reject (429) instead of queueing forever.
    max_queue_size: int = field(default_factory=lambda: _i("BATCH_MAX_QUEUE", 2000))


@dataclass
class CacheConfig:
    enabled: bool = field(default_factory=lambda: _b("CACHE_ENABLED", True))
    similarity_threshold: float = field(default_factory=lambda: _f("CACHE_SIMILARITY_THRESHOLD", 0.92))
    # When the circuit is open we would rather give a slightly-less-similar
    # answer than an error, so the bar is lowered (see README, "degradation").
    degraded_similarity_threshold: float = field(default_factory=lambda: _f("CACHE_DEGRADED_THRESHOLD", 0.88))
    ttl_seconds: float = field(default_factory=lambda: _f("CACHE_TTL_SECONDS", 300))
    # While degraded we also accept entries this far past their TTL.
    stale_grace_seconds: float = field(default_factory=lambda: _f("CACHE_STALE_GRACE_SECONDS", 3600))
    max_size: int = field(default_factory=lambda: _i("CACHE_MAX_SIZE", 10000))
    embedding_model: str = field(default_factory=lambda: os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"))


@dataclass
class BreakerConfig:
    failure_threshold: int = field(default_factory=lambda: _i("CB_FAILURE_THRESHOLD", 5))
    latency_threshold_ms: float = field(default_factory=lambda: _f("CB_LATENCY_THRESHOLD_MS", 1000))
    cooldown_seconds: float = field(default_factory=lambda: _f("CB_COOLDOWN_SECONDS", 10))
    half_open_probe_ratio: float = field(default_factory=lambda: _f("CB_HALF_OPEN_PROBE_RATIO", 0.10))
    half_open_max_probes: int = field(default_factory=lambda: _i("CB_HALF_OPEN_MAX_PROBES", 5))
    half_open_success_threshold: int = field(default_factory=lambda: _i("CB_HALF_OPEN_SUCCESSES", 3))


@dataclass
class Settings:
    model_url: str = field(default_factory=lambda: os.getenv("MODEL_URL", "http://localhost:9000"))
    backend_timeout_s: float = field(default_factory=lambda: _f("BACKEND_TIMEOUT_S", 5.0))
    batching: BatchingConfig = field(default_factory=BatchingConfig)
    cache: CacheConfig = field(default_factory=CacheConfig)
    breaker: BreakerConfig = field(default_factory=BreakerConfig)


settings = Settings()
