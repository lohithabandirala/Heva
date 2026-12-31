"""Batcher behaviour against an in-process fake backend (httpx.MockTransport)."""
import asyncio
import json

import httpx
import pytest

from app.batcher import BackendError, DynamicBatcher
from app.breaker import CircuitBreaker
from app.config import BatchingConfig, BreakerConfig
from app.metrics import Metrics


def make(handler, **kw):
    cfg = BatchingConfig(enabled=True, window_ms=30, max_batch_size=4, max_inflight_batches=1, max_queue_size=100)
    for k, v in kw.items():
        setattr(cfg, k, v)
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    cb = CircuitBreaker(BreakerConfig())
    m = Metrics()
    return DynamicBatcher(cfg, client, "http://model", 2.0, cb, m), cb, m


def echo_handler(seen):
    async def handler(request):
        body = json.loads(request.content)
        seen.append(len(body["inputs"]))
        await asyncio.sleep(0.02)
        preds = [{"label": "X", "score": 1.0, "output": f"echo:{t}"} for t in body["inputs"]]
        return httpx.Response(200, json={"predictions": preds, "inference_ms": 20, "model": "fake"})
    return handler


@pytest.mark.asyncio
async def test_each_caller_gets_its_own_result_and_batch_is_capped():
    seen = []
    b, cb, m = make(echo_handler(seen))
    b.start()
    adm = cb.admit()
    results = await asyncio.gather(*[b.submit(f"r{i}", f"t{i}", adm) for i in range(10)])
    assert [r.prediction["output"] for r in results] == [f"echo:t{i}" for i in range(10)]
    assert max(seen) <= 4 and sum(seen) == 10
    assert m.batch_flush_reason["full"] >= 2
    await b.stop()


@pytest.mark.asyncio
async def test_window_closes_partial_batch():
    seen = []
    b, cb, _ = make(echo_handler(seen), window_ms=20)
    b.start()
    r = await b.submit("r", "only one", cb.admit())
    assert r.batch_size == 1 and r.queue_wait_ms >= 15
    await b.stop()


@pytest.mark.asyncio
async def test_disabled_batching_sends_one_at_a_time():
    seen = []
    b, cb, _ = make(echo_handler(seen), enabled=False)
    b.start()
    adm = cb.admit()
    await asyncio.gather(*[b.submit(f"r{i}", f"t{i}", adm) for i in range(5)])
    assert seen == [1, 1, 1, 1, 1]
    await b.stop()


@pytest.mark.asyncio
async def test_backend_failure_reaches_every_caller_and_counts_once():
    async def boom(request):
        return httpx.Response(500, text="nope")
    b, cb, _ = make(boom)
    b.start()
    adm = cb.admit()
    res = await asyncio.gather(*[b.submit(f"r{i}", "x", adm) for i in range(4)], return_exceptions=True)
    assert all(isinstance(r, BackendError) for r in res)
    assert cb.consecutive_failures == 1                # one batch = one backend call
    await b.stop()
