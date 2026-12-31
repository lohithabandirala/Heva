"""
Semantic cache: embedding similarity lookup + TTL + LRU eviction.

Layout
  * `_vectors`  : a pre-allocated (max_size x dim) float32 matrix, one row per
                  slot. Rows are L2-normalised, so `_vectors @ q` gives cosine
                  similarity against every cached request in one BLAS call
                  (10k x 384 is roughly 1 ms on one CPU core).
  * `_lru`      : OrderedDict slot -> Entry, oldest first. A hit moves the slot
                  to the end; inserting into a full cache evicts the first.
  * free slots  : a stack of row indices. Free rows are zeroed, so their
                  similarity is 0 and they can never match.

Lookup rules
  * Normal mode: return the most similar entry whose similarity >= threshold
    AND which is not past its TTL.
  * Degraded mode (circuit open): the threshold drops to
    `degraded_similarity_threshold` and entries up to `stale_grace_seconds`
    past their TTL are allowed. The response is marked `degraded` / `stale` so
    the client knows. Rationale: when the alternative is a 503, a slightly older
    or slightly less similar answer is usually more useful.
  * Entries are scoped by `namespace` (e.g. task + model version) so a cached
    answer is never returned for a different task or after a model change.

The brute-force scan is deliberate at this size. Past ~100k entries the
matrix scan should become an ANN index (FAISS/HNSW); see README "10x".
"""
from __future__ import annotations

import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from .config import CacheConfig

HIT_BUCKETS = [0.80, 0.85, 0.90, 0.92, 0.94, 0.96, 0.98, 1.0001]


@dataclass
class Entry:
    slot: int
    text: str
    namespace: str
    response: Any
    created_at: float
    hits: int = 0


@dataclass
class LookupResult:
    hit: bool
    similarity: float = 0.0
    response: Any = None
    matched_text: Optional[str] = None
    age_s: float = 0.0
    stale: bool = False
    degraded: bool = False


@dataclass
class CacheStats:
    lookups: int = 0
    hits: int = 0
    degraded_hits: int = 0
    stale_hits: int = 0
    misses: int = 0
    near_misses: int = 0          # best similarity within 0.05 below the threshold
    similarity_sum: float = 0.0
    inserts: int = 0
    updates: int = 0
    evictions_lru: int = 0
    evictions_ttl: int = 0
    hit_similarity_hist: Dict[str, int] = field(default_factory=dict)


class SemanticCache:
    def __init__(self, cfg: CacheConfig, dim: int, clock: Callable[[], float] = time.monotonic) -> None:
        self.cfg = cfg
        self.dim = dim
        self._clock = clock
        self._vectors = np.zeros((cfg.max_size, dim), dtype=np.float32)
        self._ns = np.empty(cfg.max_size, dtype=object)
        self._created = np.full(cfg.max_size, -np.inf, dtype=np.float64)
        self._lru: "OrderedDict[int, Entry]" = OrderedDict()
        self._free: List[int] = list(range(cfg.max_size - 1, -1, -1))
        self.stats = CacheStats()

    def __len__(self) -> int:
        return len(self._lru)

    # ------------------------------------------------------------------ #
    def _scores(self, q: np.ndarray, namespace: str, max_age: float) -> np.ndarray:
        sims = self._vectors @ q
        now = self._clock()
        invalid = (self._ns != namespace) | ((now - self._created) > max_age)
        sims = np.where(invalid, -1.0, sims)
        return sims

    def lookup(self, q: np.ndarray, namespace: str = "default", degraded: bool = False,
               second_chance: bool = False) -> LookupResult:
        """`second_chance=True` is a degraded re-lookup for a request that already
        missed once; it does not count as a new lookup, and a hit converts that
        earlier miss into a (degraded) hit so hit_rate stays per-request."""
        if not second_chance:
            self.stats.lookups += 1
        if not self._lru:
            if not second_chance:
                self.stats.misses += 1
            return LookupResult(False)
        threshold = self.cfg.degraded_similarity_threshold if degraded else self.cfg.similarity_threshold
        max_age = self.cfg.ttl_seconds + (self.cfg.stale_grace_seconds if degraded else 0.0)
        sims = self._scores(q, namespace, max_age)
        slot = int(np.argmax(sims))
        best = float(sims[slot])
        if best < threshold or slot not in self._lru:
            if second_chance:
                return LookupResult(False, similarity=max(best, 0.0))
            self.stats.misses += 1
            if self.cfg.similarity_threshold - 0.05 <= best < self.cfg.similarity_threshold:
                self.stats.near_misses += 1
            return LookupResult(False, similarity=max(best, 0.0))

        entry = self._lru[slot]
        self._lru.move_to_end(slot)
        entry.hits += 1
        age = self._clock() - entry.created_at
        stale = age > self.cfg.ttl_seconds
        used_degraded = degraded and (stale or best < self.cfg.similarity_threshold)
        if second_chance:
            self.stats.misses -= 1
        self.stats.hits += 1
        self.stats.similarity_sum += best
        if used_degraded:
            self.stats.degraded_hits += 1
        if stale:
            self.stats.stale_hits += 1
        self._bucket(best)
        return LookupResult(True, best, entry.response, entry.text, age, stale, used_degraded)

    def _bucket(self, s: float) -> None:
        lo = 0.0
        for hi in HIT_BUCKETS:
            if s < hi:
                key = f"{lo:.2f}-{min(hi, 1.0):.2f}"
                self.stats.hit_similarity_hist[key] = self.stats.hit_similarity_hist.get(key, 0) + 1
                return
            lo = hi

    # ------------------------------------------------------------------ #
    def put(self, q: np.ndarray, text: str, response: Any, namespace: str = "default") -> None:
        now = self._clock()
        # If (almost) the same request is already cached, refresh it in place
        # instead of storing a duplicate row.
        if self._lru:
            sims = self._scores(q, namespace, float("inf"))
            slot = int(np.argmax(sims))
            if sims[slot] >= 0.995 and slot in self._lru:
                e = self._lru[slot]
                e.response, e.created_at, e.text = response, now, text
                self._created[slot] = now
                self._lru.move_to_end(slot)
                self.stats.updates += 1
                return
        if not self._free:
            self._evict_expired()
        if not self._free:
            old_slot, _ = self._lru.popitem(last=False)
            self._release(old_slot)
            self.stats.evictions_lru += 1
        slot = self._free.pop()
        self._vectors[slot] = q
        self._ns[slot] = namespace
        self._created[slot] = now
        self._lru[slot] = Entry(slot, text, namespace, response, now)
        self.stats.inserts += 1

    def _release(self, slot: int) -> None:
        self._vectors[slot] = 0.0
        self._ns[slot] = None
        self._created[slot] = -np.inf
        self._free.append(slot)

    def _evict_expired(self) -> int:
        """Drop entries that are past TTL + stale grace (useless even when degraded)."""
        limit = self.cfg.ttl_seconds + self.cfg.stale_grace_seconds
        now = self._clock()
        dead = [s for s, e in self._lru.items() if now - e.created_at > limit]
        for s in dead:
            del self._lru[s]
            self._release(s)
        self.stats.evictions_ttl += len(dead)
        return len(dead)

    def sweep(self) -> int:
        return self._evict_expired()

    def clear(self) -> None:
        for s in list(self._lru):
            self._release(s)
        self._lru.clear()

    # ------------------------------------------------------------------ #
    def snapshot(self, avg_model_ms: float = 0.0) -> dict:
        s = self.stats
        fresh = sum(1 for e in self._lru.values() if self._clock() - e.created_at <= self.cfg.ttl_seconds)
        return {
            "size": len(self._lru),
            "fresh_entries": fresh,
            "max_size": self.cfg.max_size,
            "lookups": s.lookups,
            "hits": s.hits,
            "misses": s.misses,
            "hit_rate": round(s.hits / s.lookups, 4) if s.lookups else 0.0,
            "avg_hit_similarity": round(s.similarity_sum / s.hits, 4) if s.hits else None,
            "degraded_hits": s.degraded_hits,
            "stale_hits": s.stale_hits,
            "near_misses_below_threshold": s.near_misses,
            "hit_similarity_histogram": dict(sorted(s.hit_similarity_hist.items())),
            "inference_calls_saved": s.hits,
            "estimated_model_ms_saved": round(s.hits * avg_model_ms, 1),
            "inserts": s.inserts,
            "in_place_updates": s.updates,
            "evictions_lru": s.evictions_lru,
            "evictions_ttl": s.evictions_ttl,
            "config": {
                "similarity_threshold": self.cfg.similarity_threshold,
                "degraded_similarity_threshold": self.cfg.degraded_similarity_threshold,
                "ttl_seconds": self.cfg.ttl_seconds,
                "stale_grace_seconds": self.cfg.stale_grace_seconds,
            },
        }
