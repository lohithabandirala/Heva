"""
Model backend.

A standalone HTTP service that plays the role of "the GPU box". It only knows
how to run a batch of inputs through a model. Everything systems-related
(batching, caching, circuit breaking, metrics) lives in the gateway.

Two modes (MODEL_MODE env var):

  stub (default)  A realistic latency simulator. Latency of one forward pass is
                  modelled the way GPU inference actually behaves:

                      latency = BASE_MS + PER_ITEM_MS * batch_size  (+ jitter)

                  BASE_MS is the fixed cost of a forward pass (kernel launches,
                  weight reads, host<->device copies). PER_ITEM_MS is the small
                  marginal cost of one more row in the batch. Because BASE_MS
                  dominates, batching amortises it, which is exactly why
                  batching works on real hardware.

                  The device runs ONE forward pass at a time (a semaphore with
                  MAX_CONCURRENT_BATCHES, default 1), like a single GPU. That is
                  what makes un-batched serving queue up under load.

  hf              A real HuggingFace sentiment classifier
                  (distilbert-base-uncased-finetuned-sst-2-english), run in
                  batches on CPU. Requires requirements-hf.txt.

Chaos controls (POST /admin/chaos) let you inject failures or extra latency at
runtime so the gateway's circuit breaker can be demonstrated and tested.
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import random
import time
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("model_server")


def _env_float(name: str, default: float) -> float:
    return float(os.getenv(name, default))


MODEL_MODE = os.getenv("MODEL_MODE", "stub").lower()
BASE_MS = _env_float("MODEL_BASE_MS", 80.0)
PER_ITEM_MS = _env_float("MODEL_PER_ITEM_MS", 4.0)
JITTER_PCT = _env_float("MODEL_JITTER_PCT", 0.15)  # +/- 15% multiplicative variance
MAX_BATCH = int(os.getenv("MODEL_MAX_BATCH", "64"))
MAX_CONCURRENT_BATCHES = int(os.getenv("MODEL_MAX_CONCURRENT_BATCHES", "1"))

app = FastAPI(title="Model backend", version="1.0.0")
_device = asyncio.Semaphore(MAX_CONCURRENT_BATCHES)


class Chaos(BaseModel):
    failure_rate: float = Field(0.0, ge=0.0, le=1.0, description="probability a batch call fails with 500")
    extra_latency_ms: float = Field(0.0, ge=0.0, description="added to every forward pass")
    hard_down: bool = Field(False, description="every call fails immediately")


_chaos = Chaos()


class BatchRequest(BaseModel):
    batch_id: Optional[str] = None
    inputs: List[str] = Field(..., min_length=1)


class Prediction(BaseModel):
    label: str
    score: float
    output: str


class BatchResponse(BaseModel):
    batch_id: Optional[str]
    batch_size: int
    model: str
    inference_ms: float
    predictions: List[Prediction]


# --------------------------------------------------------------------------- #
# Stub model: deterministic "sentiment" so identical inputs give identical
# outputs (important: it lets us verify the cache returns correct answers).
# --------------------------------------------------------------------------- #
_POS = {"good", "great", "love", "excellent", "amazing", "happy", "fast", "best", "awesome", "nice", "thanks", "helpful"}
_NEG = {"bad", "terrible", "hate", "awful", "slow", "worst", "broken", "angry", "sad", "poor", "bug", "crash", "refund"}


def _stub_predict(text: str) -> Prediction:
    words = {w.strip(".,!?;:'\"").lower() for w in text.split()}
    pos, neg = len(words & _POS), len(words & _NEG)
    if pos == neg:
        # deterministic tie-break so the output is stable for a given input
        h = int(hashlib.sha1(text.encode()).hexdigest(), 16)
        label, score = ("POSITIVE", 0.5 + (h % 100) / 1000) if h % 2 else ("NEGATIVE", 0.5 + (h % 100) / 1000)
    elif pos > neg:
        label, score = "POSITIVE", min(0.99, 0.6 + 0.1 * (pos - neg))
    else:
        label, score = "NEGATIVE", min(0.99, 0.6 + 0.1 * (neg - pos))
    return Prediction(label=label, score=round(score, 4), output=f"[{label.lower()}] {text[:80]}")


def _stub_latency_s(n: int) -> float:
    ms = BASE_MS + PER_ITEM_MS * n
    ms *= 1.0 + random.uniform(-JITTER_PCT, JITTER_PCT)
    return max(ms, 1.0) / 1000.0


# --------------------------------------------------------------------------- #
# Optional real model
# --------------------------------------------------------------------------- #
_hf_pipe = None
_HF_MODEL = os.getenv("HF_MODEL", "distilbert-base-uncased-finetuned-sst-2-english")


def _hf_load():
    global _hf_pipe
    from transformers import pipeline  # imported lazily: only in hf mode

    _hf_pipe = pipeline("sentiment-analysis", model=_HF_MODEL, device=-1)
    log.info('{"event":"model_loaded","model":"%s"}', _HF_MODEL)


def _hf_predict(texts: List[str]) -> List[Prediction]:
    outs = _hf_pipe(texts, batch_size=len(texts), truncation=True)
    return [Prediction(label=o["label"], score=round(float(o["score"]), 4), output=f"[{o['label'].lower()}] {t[:80]}")
            for o, t in zip(outs, texts)]


@app.on_event("startup")
async def _startup() -> None:
    if MODEL_MODE == "hf":
        await asyncio.get_running_loop().run_in_executor(None, _hf_load)
    log.info('{"event":"model_server_started","mode":"%s","base_ms":%s,"per_item_ms":%s}', MODEL_MODE, BASE_MS, PER_ITEM_MS)


@app.get("/health")
async def health():
    return {"status": "ok", "mode": MODEL_MODE, "chaos": _chaos.model_dump()}


@app.post("/admin/chaos")
async def set_chaos(c: Chaos):
    global _chaos
    _chaos = c
    log.info('{"event":"chaos_updated","chaos":%s}', c.model_dump_json())
    return _chaos


@app.post("/v1/predict", response_model=BatchResponse)
async def predict(req: BatchRequest):
    n = len(req.inputs)
    if n > MAX_BATCH:
        raise HTTPException(413, f"batch of {n} exceeds model max batch {MAX_BATCH}")
    if _chaos.hard_down:
        raise HTTPException(503, "model backend is down (chaos.hard_down)")

    async with _device:  # one forward pass on the "GPU" at a time
        t0 = time.perf_counter()
        if MODEL_MODE == "hf":
            preds = await asyncio.get_running_loop().run_in_executor(None, _hf_predict, req.inputs)
            if _chaos.extra_latency_ms:
                await asyncio.sleep(_chaos.extra_latency_ms / 1000)
        else:
            await asyncio.sleep(_stub_latency_s(n) + _chaos.extra_latency_ms / 1000)
            preds = [_stub_predict(t) for t in req.inputs]
        inference_ms = (time.perf_counter() - t0) * 1000

    if _chaos.failure_rate and random.random() < _chaos.failure_rate:
        raise HTTPException(500, "injected model failure (chaos.failure_rate)")

    return BatchResponse(batch_id=req.batch_id, batch_size=n, model=MODEL_MODE if MODEL_MODE == "stub" else _HF_MODEL,
                         inference_ms=round(inference_ms, 2), predictions=preds)
