"""
Request embeddings for the semantic cache.

Real semantic embeddings come from `sentence-transformers/all-MiniLM-L6-v2`
run through fastembed (ONNX Runtime, CPU, ~90 MB, no PyTorch). Vectors are
L2-normalised so cosine similarity is a plain dot product.

Embedding is CPU work, so it never runs on the event loop. Like the model,
embedding is also much cheaper per item in batches, so concurrent requests are
micro-batched here too (window EMBED_WINDOW_MS, default 5 ms) before being sent
to a worker thread. A small exact-text LRU avoids re-embedding identical text.

A `HashingEmbedder` (bag of hashed word/character n-grams) exists only for unit
tests and offline development. It catches near-duplicates, not meaning, so it
is never the production default.
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import re
from collections import OrderedDict
from typing import List, Optional

import numpy as np

log = logging.getLogger("gateway.embedder")


class HashingEmbedder:
    dim = 512

    def embed(self, texts: List[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            t = t.lower()
            tokens = re.findall(r"\w+", t)
            grams = tokens + [t[j:j + 3] for j in range(max(0, len(t) - 2))]
            for g in grams:
                h = int(hashlib.md5(g.encode()).hexdigest(), 16)
                out[i, h % self.dim] += 1.0 if (h >> 9) & 1 else -1.0
        return _normalise(out)


class FastEmbedEmbedder:
    def __init__(self, model_name: str) -> None:
        from fastembed import TextEmbedding

        self.model = TextEmbedding(model_name)
        self.dim = len(next(iter(self.model.embed(["warmup"]))))

    def embed(self, texts: List[str]) -> np.ndarray:
        return _normalise(np.asarray(list(self.model.embed(texts, batch_size=len(texts))), dtype=np.float32))


def _normalise(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return m / norms


class AsyncEmbedder:
    """Micro-batching, cached, off-loop wrapper around a sync embedder."""

    def __init__(self, model_name: str, backend: Optional[str] = None, window_ms: float = 5.0,
                 max_batch: int = 64, exact_cache_size: int = 20000) -> None:
        backend = (backend or os.getenv("EMBEDDING_BACKEND", "fastembed")).lower()
        if backend == "hash":
            self._impl = HashingEmbedder()
        else:
            self._impl = FastEmbedEmbedder(model_name)
        self.backend = backend
        self.model_name = model_name if backend != "hash" else "hashing-ngram"
        self.window_s = window_ms / 1000
        self.max_batch = max_batch
        self._queue: "asyncio.Queue[tuple[str, asyncio.Future]]" = asyncio.Queue()
        self._exact: "OrderedDict[str, np.ndarray]" = OrderedDict()
        self._exact_max = exact_cache_size
        self._task: Optional[asyncio.Task] = None

    def start(self) -> None:
        self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()

    async def embed(self, text: str) -> np.ndarray:
        vec = self._exact.get(text)
        if vec is not None:
            self._exact.move_to_end(text)
            return vec
        fut: asyncio.Future = asyncio.get_running_loop().create_future()
        await self._queue.put((text, fut))
        return await fut

    async def _loop(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            first = await self._queue.get()
            items = [first]
            deadline = loop.time() + self.window_s
            while len(items) < self.max_batch:
                timeout = deadline - loop.time()
                if timeout <= 0:
                    break
                try:
                    items.append(await asyncio.wait_for(self._queue.get(), timeout))
                except asyncio.TimeoutError:
                    break
            texts = [t for t, _ in items]
            try:
                vecs = await loop.run_in_executor(None, self._impl.embed, texts)
            except Exception as e:  # pragma: no cover - surfaced to callers
                for _, f in items:
                    if not f.done():
                        f.set_exception(e)
                continue
            for (t, f), v in zip(items, vecs):
                self._exact[t] = v
                if not f.done():
                    f.set_result(v)
            while len(self._exact) > self._exact_max:
                self._exact.popitem(last=False)
