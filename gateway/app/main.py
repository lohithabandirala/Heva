"""
Inference gateway: the serving layer in front of the model backend.

Request path for POST /v1/infer
-------------------------------
  1. assign request_id (or take X-Request-ID from the client)
  2. embed the text (micro-batched, off the event loop)
  3. semantic cache lookup (normal threshold, fresh entries only)  -> HIT: return
  4. ask the circuit breaker for admission
       rejected (OPEN, or HALF_OPEN and not chosen as a probe):
         degraded cache lookup (lower threshold, stale allowed)   -> HIT: return, degraded=true
         otherwise                                                -> 503 circuit_open + Retry-After
  5. submit to the dynamic batcher and await this request's own result
       backend error/timeout: degraded cache lookup, else 502/504
  6. store the answer in the cache, log, return
"""
from __future__ import annotations

import asyncio
import os
import time
import uuid
from contextlib import asynccontextmanager
from typing import Literal, Optional

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field

from .batcher import BackendError, DynamicBatcher, QueueFull
from .breaker import CircuitBreaker, State
from .cache import SemanticCache
from .config import settings
from .embedder import AsyncEmbedder
from .logging_utils import log_event
from .metrics import Metrics, Rolling, prometheus_lines

MODEL_VERSION = os.getenv("MODEL_VERSION", "v1")


class InferRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=4000)
    task: str = Field("sentiment", max_length=64)
    cache: Literal["use", "bypass", "refresh"] = Field(
        "use", description="use: normal; bypass: skip cache entirely; refresh: skip lookup but store the fresh answer")


class State_:
    """Process-wide singletons, created at startup."""
    metrics: Metrics
    breaker: CircuitBreaker
    embedder: AsyncEmbedder
    cache: SemanticCache
    batcher: DynamicBatcher
    client: httpx.AsyncClient
    in_flight = 0
    hit_latency = Rolling()
    model_path_latency = Rolling()


S = State_()


async def _sweeper() -> None:
    while True:
        await asyncio.sleep(30)
        n = S.cache.sweep()
        if n:
            log_event("cache_sweep", evicted=n, size=len(S.cache))


@asynccontextmanager
async def lifespan(app: FastAPI):
    S.metrics = Metrics()
    S.breaker = CircuitBreaker(settings.breaker)
    S.breaker.on_transition = lambda old, new, reason: log_event(
        "circuit_transition", from_state=old.value, to_state=new.value, reason=reason, trip_count=S.breaker.trip_count)
    S.client = httpx.AsyncClient(trust_env=False, limits=httpx.Limits(max_connections=100, max_keepalive_connections=50))
    loop = asyncio.get_running_loop()
    # Loading the ONNX model is blocking I/O + CPU: do it off the event loop.
    S.embedder = await loop.run_in_executor(None, lambda: AsyncEmbedder(settings.cache.embedding_model))
    S.embedder.start()
    await S.embedder.embed("warmup")
    S.cache = SemanticCache(settings.cache, dim=S.embedder._impl.dim)
    S.batcher = DynamicBatcher(settings.batching, S.client, settings.model_url, settings.backend_timeout_s,
                               S.breaker, S.metrics)
    S.batcher.start()
    sweeper = asyncio.create_task(_sweeper())
    log_event("gateway_started", model_url=settings.model_url, embedding=S.embedder.model_name,
              batching=vars(settings.batching), cache_threshold=settings.cache.similarity_threshold,
              breaker=vars(settings.breaker))
    yield
    sweeper.cancel()
    await S.batcher.stop()
    await S.embedder.stop()
    await S.client.aclose()


app = FastAPI(title="Real-time inference gateway", version="1.0.0", lifespan=lifespan)


def _finish(rid: str, t0: float, status: int, body: dict, *, outcome: str, cache_status: str,
            similarity: Optional[float] = None, batch_id: Optional[str] = None, batch_size: Optional[int] = None,
            model_ms: Optional[float] = None, queue_ms: Optional[float] = None, embed_ms: Optional[float] = None,
            error: Optional[str] = None, headers: Optional[dict] = None) -> JSONResponse:
    total_ms = (time.perf_counter() - t0) * 1000
    m = S.metrics
    m.requests[outcome] += 1
    m.cache_outcomes[cache_status] += 1
    m.total_latency.add(total_ms)
    if cache_status in ("hit", "degraded_hit"):
        S.hit_latency.add(total_ms)
    elif outcome == "ok":
        S.model_path_latency.add(total_ms)
    if error:
        m.errors[error] += 1
    body.setdefault("request_id", rid)
    body.setdefault("timings_ms", {})["total"] = round(total_ms, 2)
    log_event("request", request_id=rid, status=status, outcome=outcome, cache=cache_status,
              similarity=None if similarity is None else round(similarity, 4), batch_id=batch_id,
              batch_size=batch_size, model_latency_ms=model_ms, queue_wait_ms=queue_ms,
              embed_ms=None if embed_ms is None else round(embed_ms, 2), total_latency_ms=round(total_ms, 2),
              breaker_state=S.breaker.state.value, error=error)
    h = {"X-Request-ID": rid}
    h.update(headers or {})
    return JSONResponse(body, status_code=status, headers=h)


def _cached_body(lr, degraded: bool) -> dict:
    return {
        "output": lr.response,
        "cache": {"status": "degraded_hit" if degraded else "hit", "similarity": round(lr.similarity, 4),
                  "matched_text": lr.matched_text, "age_s": round(lr.age_s, 1), "stale": lr.stale},
        "degraded": degraded,
        "breaker_state": S.breaker.state.value,
    }


@app.post("/v1/infer")
async def infer(req: InferRequest, request: Request):
    t0 = time.perf_counter()
    rid = request.headers.get("x-request-id") or f"r-{uuid.uuid4().hex[:12]}"
    S.metrics.rate.mark()
    S.in_flight += 1
    try:
        ns = f"{req.task}:{MODEL_VERSION}"
        use_cache = settings.cache.enabled and req.cache != "bypass"
        vec = None
        embed_ms = None
        if use_cache:
            te = time.perf_counter()
            vec = await S.embedder.embed(req.text)
            embed_ms = (time.perf_counter() - te) * 1000
            S.metrics.embed_latency.add(embed_ms)
            if req.cache == "use":
                lr = S.cache.lookup(vec, ns)
                if lr.hit:
                    return _finish(rid, t0, 200, _cached_body(lr, False), outcome="ok", cache_status="hit",
                                   similarity=lr.similarity, embed_ms=embed_ms)
        cache_status = "miss" if use_cache else "bypass"

        adm = S.breaker.admit()
        if not adm.allowed:
            if vec is not None:
                lr = S.cache.lookup(vec, ns, degraded=True, second_chance=req.cache == "use")
                if lr.hit:
                    return _finish(rid, t0, 200, _cached_body(lr, True), outcome="ok", cache_status="degraded_hit",
                                   similarity=lr.similarity, embed_ms=embed_ms, headers={"X-Degraded": "circuit-open"})
            retry = max(1, round(S.breaker.retry_after_s()))
            return _finish(rid, t0, 503, {
                "error": {"type": "circuit_open",
                          "message": f"Model backend is unavailable (circuit {adm.state.value}). "
                                     f"No cached answer is close enough. Retry in ~{retry}s."},
                "breaker_state": adm.state.value}, outcome="rejected", cache_status=cache_status,
                embed_ms=embed_ms, error="circuit_open", headers={"Retry-After": str(retry)})

        try:
            res = await S.batcher.submit(rid, req.text, adm)
        except QueueFull as e:
            return _finish(rid, t0, 429, {"error": {"type": "overloaded", "message": str(e)}},
                           outcome="overloaded", cache_status=cache_status, error="queue_full",
                           headers={"Retry-After": "1"})
        except BackendError as e:
            if vec is not None:
                lr = S.cache.lookup(vec, ns, degraded=True, second_chance=req.cache == "use")
                if lr.hit:
                    return _finish(rid, t0, 200, _cached_body(lr, True), outcome="ok", cache_status="degraded_hit",
                                   similarity=lr.similarity, embed_ms=embed_ms, error=e.kind,
                                   headers={"X-Degraded": "backend-error"})
            return _finish(rid, t0, e.status, {"error": {"type": e.kind, "message": str(e)},
                                                "breaker_state": S.breaker.state.value},
                           outcome="error", cache_status=cache_status, embed_ms=embed_ms, error=e.kind)
        finally:
            S.breaker.probe_finished(adm)

        if vec is not None:
            S.cache.put(vec, req.text, res.prediction, ns)
        body = {
            "output": res.prediction,
            "cache": {"status": cache_status},
            "batch": {"id": res.batch_id, "size": res.batch_size},
            "degraded": False,
            "breaker_state": S.breaker.state.value,
            "model": res.model,
            "timings_ms": {"queue_wait": res.queue_wait_ms, "model_backend": res.model_latency_ms,
                           "model_inference": res.model_inference_ms,
                           "embedding": None if embed_ms is None else round(embed_ms, 2)},
        }
        return _finish(rid, t0, 200, body, outcome="ok", cache_status=cache_status, batch_id=res.batch_id,
                       batch_size=res.batch_size, model_ms=res.model_latency_ms, queue_ms=res.queue_wait_ms,
                       embed_ms=embed_ms)
    finally:
        S.in_flight -= 1


# --------------------------------------------------------------------------- #
# Observability
# --------------------------------------------------------------------------- #
def metrics_snapshot() -> dict:
    m = S.metrics
    model = m.model_latency.summary()
    avg_model_ms = model["mean"] or 0.0
    avg_batch = (m.batched_requests / m.batch_count) if m.batch_count else 0.0
    cache = S.cache.snapshot(avg_model_ms=avg_model_ms / max(avg_batch, 1.0))
    cache["estimated_backend_calls_saved"] = round(cache["inference_calls_saved"] / avg_batch, 1) if avg_batch else 0
    total = sum(m.requests.values())
    return {
        "uptime_s": round(time.time() - m.started, 1),
        "requests": {
            "total": total,
            "by_outcome": dict(m.requests),
            "by_cache_status": dict(m.cache_outcomes),
            "rate_rps_10s": m.rate.rate(10),
            "rate_rps_60s": m.rate.rate(60),
            "in_flight": S.in_flight,
            "error_rate": round((total - m.requests.get("ok", 0)) / total, 4) if total else 0.0,
        },
        "latency_ms": {
            "total_request": m.total_latency.summary(),
            "total_request_cache_hit": S.hit_latency.summary(),
            "total_request_model_path": S.model_path_latency.summary(),
            "model_backend_call": model,
            "model_inference_reported": m.model_inference.summary(),
            "queue_wait": m.queue_wait.summary(),
            "embedding": m.embed_latency.summary(),
        },
        "batching": {
            "enabled": settings.batching.enabled,
            "window_ms": settings.batching.window_ms,
            "max_batch_size": settings.batching.max_batch_size,
            "max_inflight_batches": settings.batching.max_inflight_batches,
            "batches": m.batch_count,
            "avg_batch_size": round(avg_batch, 2),
            "size_distribution": m.batch_distribution(),
            "flush_reasons": dict(m.batch_flush_reason),
            "queue_depth": S.batcher.queue_depth(),
            "inflight_batches": S.batcher._inflight,
        },
        "cache": cache,
        "circuit_breaker": S.breaker.snapshot(),
        "backend": {"url": settings.model_url, "calls": dict(m.backend_calls)},
        "errors": dict(m.errors),
    }


@app.get("/metrics")
async def metrics():
    return metrics_snapshot()


@app.get("/metrics/prometheus", response_class=PlainTextResponse)
async def metrics_prometheus():
    snap = metrics_snapshot()
    snap["circuit_breaker"]["state_code"] = {"closed": 0, "half_open": 1, "open": 2}[snap["circuit_breaker"]["state"]]
    lines = [l for l in prometheus_lines("gateway", snap) if "config" not in l and "recent_transitions" not in l]
    return "\n".join(lines) + "\n"


@app.get("/health")
async def health():
    return {"status": "ok", "breaker_state": S.breaker.current_state().value}


@app.get("/ready")
async def ready():
    try:
        r = await S.client.get(f"{settings.model_url}/health", timeout=2)
        ok = r.status_code == 200
    except httpx.HTTPError:
        ok = False
    return JSONResponse({"ready": ok}, status_code=200 if ok else 503)


# --------------------------------------------------------------------------- #
# Admin (used by the load test and demos)
# --------------------------------------------------------------------------- #
class ConfigPatch(BaseModel):
    batch_enabled: Optional[bool] = None
    batch_window_ms: Optional[float] = Field(None, ge=0, le=1000)
    batch_max_size: Optional[int] = Field(None, ge=1, le=256)
    cache_enabled: Optional[bool] = None
    cache_similarity_threshold: Optional[float] = Field(None, ge=0, le=1)


@app.get("/admin/config")
async def get_config():
    return {"batching": vars(settings.batching), "cache": vars(settings.cache), "breaker": vars(settings.breaker)}


@app.post("/admin/config")
async def patch_config(p: ConfigPatch):
    b, c = settings.batching, settings.cache
    if p.batch_enabled is not None:
        b.enabled = p.batch_enabled
    if p.batch_window_ms is not None:
        b.window_ms = p.batch_window_ms
    if p.batch_max_size is not None:
        b.max_batch_size = p.batch_max_size
    if p.cache_enabled is not None:
        c.enabled = p.cache_enabled
    if p.cache_similarity_threshold is not None:
        c.similarity_threshold = p.cache_similarity_threshold
    log_event("config_updated", patch=p.model_dump(exclude_none=True))
    return await get_config()


@app.post("/admin/cache/clear")
async def clear_cache():
    S.cache.clear()
    return {"cleared": True}


@app.post("/admin/metrics/reset")
async def reset_metrics():
    S.metrics = Metrics()
    S.batcher.metrics = S.metrics
    S.hit_latency = Rolling()
    S.model_path_latency = Rolling()
    S.cache.stats = type(S.cache.stats)()
    return {"reset": True}
