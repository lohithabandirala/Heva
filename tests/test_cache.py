"""Semantic cache behaviour. Uses real MiniLM embeddings when available."""
import numpy as np
import pytest

from app.cache import SemanticCache
from app.config import CacheConfig

try:
    from app.embedder import FastEmbedEmbedder
    EMB = FastEmbedEmbedder("sentence-transformers/all-MiniLM-L6-v2")
except Exception:  # pragma: no cover
    EMB = None

needs_model = pytest.mark.skipif(EMB is None, reason="embedding model not available")


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def cfg(**kw):
    c = CacheConfig(similarity_threshold=0.90, degraded_similarity_threshold=0.82, ttl_seconds=60,
                    stale_grace_seconds=600, max_size=3, embedding_model="x")
    for k, v in kw.items():
        setattr(c, k, v)
    return c


def unit(*xs):
    v = np.array(xs, dtype=np.float32)
    return v / np.linalg.norm(v)


def test_exact_and_threshold():
    c = SemanticCache(cfg(), dim=3)
    c.put(unit(1, 0, 0), "a", {"y": 1})
    assert c.lookup(unit(1, 0, 0)).hit
    assert not c.lookup(unit(1, 1, 0)).hit            # cos = 0.707 < 0.90


def test_ttl_expiry_and_degraded_stale_hit():
    clock = Clock()
    c = SemanticCache(cfg(), dim=3, clock=clock)
    c.put(unit(1, 0, 0), "a", "ans")
    clock.t = 61
    assert not c.lookup(unit(1, 0, 0)).hit             # expired for normal traffic
    r = c.lookup(unit(1, 0, 0), degraded=True)          # but usable while degraded
    assert r.hit and r.stale and r.degraded


def test_lru_eviction_keeps_recently_used():
    c = SemanticCache(cfg(), dim=3)
    a, b, d, e = unit(1, 0, 0), unit(0, 1, 0), unit(0, 0, 1), unit(1, -1, 0.1)
    c.put(a, "a", 1); c.put(b, "b", 2); c.put(d, "d", 3)
    assert c.lookup(a).hit                             # touch a, so b is now LRU
    c.put(e, "e", 4)
    assert len(c) == 3 and c.stats.evictions_lru == 1
    assert c.lookup(a).hit and not c.lookup(b).hit


def test_namespaces_are_isolated():
    c = SemanticCache(cfg(), dim=3)
    c.put(unit(1, 0, 0), "a", 1, namespace="sentiment:v1")
    assert not c.lookup(unit(1, 0, 0), namespace="sentiment:v2").hit


def test_second_chance_converts_miss_to_degraded_hit():
    c = SemanticCache(cfg(), dim=3)
    c.put(unit(1, 0, 0), "a", 1)
    q = unit(1, 0.6, 0)                                # cos ~0.857: between 0.82 and 0.90
    assert not c.lookup(q).hit
    r = c.lookup(q, degraded=True, second_chance=True)
    assert r.hit and r.degraded
    assert c.stats.lookups == 1 and c.stats.hits == 1 and c.stats.misses == 0


@needs_model
def test_paraphrase_hits_but_different_meaning_misses():
    c = SemanticCache(cfg(max_size=100), dim=EMB.dim)
    v = EMB.embed(["How do I reset my password?", "How can I reset my password?",
                   "How do I delete my account?", "What's the weather in Paris?"])
    c.put(v[0], "How do I reset my password?", "reset-answer")
    assert c.lookup(v[1]).hit                          # paraphrase, not an exact match
    assert not c.lookup(v[2]).hit                      # same shape, different intent
    assert not c.lookup(v[3]).hit
