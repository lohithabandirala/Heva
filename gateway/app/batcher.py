"""
Dynamic batcher.

Life of a request inside the batcher
------------------------------------
1. `submit()` puts a PendingItem (text + an asyncio Future) on a queue and the
   caller awaits the Future. The caller never sees anything batch-related.
2. A single collector task builds batches:
      a. wait until an in-flight slot is free (at most `max_inflight_batches`
         batches may be at the backend at once; this is our back-pressure
         against the model),
      b. take the first queued item; the batch window starts at THAT item's
         arrival time (not at the time we picked it up),
      c. keep adding items until the window closes OR the batch reaches
         `max_batch_size`, whichever comes first. If the batch fills, it is
         dispatched immediately without waiting for the window.
3. The batch is dispatched as its own task, so the collector immediately goes
   back to step 2a and starts collecting the next batch while this one is
   still running on the model ("pipelining").
4. When the backend answers, prediction i is delivered to Future i. Each client
   gets exactly its own result. On failure every Future in the batch gets the
   same exception.

A request that arrives while a batch is mid-flight therefore never joins that
batch (it is already on the wire). It lands in the queue and goes into the next
batch: immediately if an in-flight slot is free, otherwise as soon as one frees
up. Because the window is anchored to the first item's arrival, items that
already waited for a slot are not made to wait a second window; under heavy
load batches simply fill to max size straight from the backlog. That is what
makes batch size adapt to load: about 1 at low traffic (latency cost of at
most one window), full batches at high traffic (maximum throughput).
"""
from __future__ import annotations

import asyncio
import itertools
import time
import uuid
from dataclasses import dataclass, field
from typing import List, Optional

import httpx

from .breaker import Admission, CircuitBreaker
from .config import BatchingConfig
from .logging_utils import log_event
from .metrics import Metrics


class BackendError(Exception):
    def __init__(self, kind: str, message: str, status: int = 502) -> None:
        super().__init__(message)
        self.kind = kind
        self.status = status


class QueueFull(Exception):
    pass


@dataclass
class PendingItem:
    request_id: str
    text: str
    admission: Admission
    future: asyncio.Future
    enqueued_at: float = field(default_factory=time.perf_counter)


@dataclass
class ItemResult:
    prediction: dict
    batch_id: str
    batch_size: int
    queue_wait_ms: float
    model_latency_ms: float
    model_inference_ms: float
    model: str


class DynamicBatcher:
    def __init__(self, cfg: BatchingConfig, client: httpx.AsyncClient, model_url: str, timeout_s: float,
                 breaker: CircuitBreaker, metrics: Metrics) -> None:
        self.cfg = cfg
        self.client = client
        self.model_url = model_url.rstrip("/")
        self.timeout_s = timeout_s
        self.breaker = breaker
        self.metrics = metrics
        self.queue: "asyncio.Queue[PendingItem]" = asyncio.Queue()
        self._slots = asyncio.Semaphore(cfg.max_inflight_batches)
        self._inflight = 0
        self._task: Optional[asyncio.Task] = None
        self._seq = itertools.count(1)

    # ------------------------------------------------------------------ #
    def start(self) -> None:
        self._task = asyncio.create_task(self._collector())

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()

    @property
    def effective_max_batch(self) -> int:
        return self.cfg.max_batch_size if self.cfg.enabled else 1

    def queue_depth(self) -> int:
        return self.queue.qsize()

    async def submit(self, request_id: str, text: str, admission: Admission) -> ItemResult:
        if self.queue.qsize() >= self.cfg.max_queue_size:
            raise QueueFull(f"batch queue is full ({self.cfg.max_queue_size})")
        fut: asyncio.Future = asyncio.get_running_loop().create_future()
        await self.queue.put(PendingItem(request_id, text, admission, fut))
        return await fut

    # ------------------------------------------------------------------ #
    async def _collector(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            await self._slots.acquire()
            try:
                first = await self.queue.get()
            except asyncio.CancelledError:
                self._slots.release()
                raise
            batch: List[PendingItem] = [first]
            max_size = self.effective_max_batch
            reason = "disabled" if max_size == 1 else "window"
            # Window is measured from the first item's arrival, in loop time.
            deadline = loop.time() + max(0.0, self.cfg.window_ms / 1000 - (time.perf_counter() - first.enqueued_at))
            while len(batch) < max_size:
                if not self.queue.empty():
                    batch.append(self.queue.get_nowait())
                    continue
                remaining = deadline - loop.time()
                if remaining <= 0:
                    break
                try:
                    batch.append(await asyncio.wait_for(self.queue.get(), remaining))
                except asyncio.TimeoutError:
                    break
            if len(batch) >= max_size and max_size > 1:
                reason = "full"
            # Drop requests whose caller already went away (client disconnect).
            batch = [it for it in batch if not it.future.done()]
            if not batch:
                self._slots.release()
                continue
            asyncio.create_task(self._dispatch(batch, reason))

    async def _dispatch(self, batch: List[PendingItem], reason: str) -> None:
        self._inflight += 1
        batch_id = f"b-{next(self._seq):06d}-{uuid.uuid4().hex[:6]}"
        dispatched_at = time.perf_counter()
        size = len(batch)
        generation = max(it.admission.generation for it in batch)
        self.metrics.observe_batch(size, reason)
        for it in batch:
            self.metrics.queue_wait.add((dispatched_at - it.enqueued_at) * 1000)

        error: Optional[BackendError] = None
        body = None
        try:
            resp = await self.client.post(f"{self.model_url}/v1/predict",
                                          json={"batch_id": batch_id, "inputs": [it.text for it in batch]},
                                          timeout=self.timeout_s)
            if resp.status_code != 200:
                error = BackendError("backend_http_error", f"model backend returned {resp.status_code}: {resp.text[:200]}")
            else:
                body = resp.json()
                if len(body.get("predictions", [])) != size:
                    error = BackendError("backend_bad_response", "model returned wrong number of predictions")
        except httpx.TimeoutException:
            error = BackendError("backend_timeout", f"model backend timed out after {self.timeout_s}s", 504)
        except httpx.HTTPError as e:
            error = BackendError("backend_unreachable", f"model backend unreachable: {e.__class__.__name__}")
        finally:
            model_ms = (time.perf_counter() - dispatched_at) * 1000
            self._inflight -= 1
            self._slots.release()

        self.metrics.model_latency.add(model_ms)
        self.metrics.backend_calls["ok" if error is None else error.kind] += 1
        self.breaker.record_call(error is None, model_ms, generation)

        log_event("batch_completed" if error is None else "batch_failed", batch_id=batch_id, batch_size=size,
                  flush_reason=reason, model_latency_ms=round(model_ms, 2),
                  model_inference_ms=(body or {}).get("inference_ms"),
                  queue_wait_ms_max=round((dispatched_at - min(it.enqueued_at for it in batch)) * 1000, 2),
                  breaker_state=self.breaker.state.value, error=None if error is None else str(error),
                  request_ids=[it.request_id for it in batch])

        if error is not None:
            for it in batch:
                if not it.future.done():
                    it.future.set_exception(error)
            return

        inference_ms = float(body.get("inference_ms", model_ms))
        self.metrics.model_inference.add(inference_ms)
        for it, pred in zip(batch, body["predictions"]):
            if not it.future.done():
                it.future.set_result(ItemResult(
                    prediction=pred, batch_id=batch_id, batch_size=size,
                    queue_wait_ms=round((dispatched_at - it.enqueued_at) * 1000, 2),
                    model_latency_ms=round(model_ms, 2), model_inference_ms=round(inference_ms, 2),
                    model=body.get("model", "unknown")))
