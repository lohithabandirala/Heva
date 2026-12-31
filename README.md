# Real-Time AI Inference Serving System

An HTTP serving layer that sits in front of a model backend and handles the systems problems of serving AI under real traffic: **dynamic batching**, **semantic caching**, a **hand-written circuit breaker with graceful degradation**, and **observability** (metrics + structured logs).

No managed inference services, no serving frameworks, no circuit-breaker libraries. FastAPI + asyncio + numpy, with `all-MiniLM-L6-v2` embeddings via ONNX Runtime.

```
                   ┌──────────────────────────── gateway (:8000) ─────────────────────────────┐
 client ──POST──►  │ request_id → embed (micro-batched) → semantic cache ──hit──► 200 (~1 ms)  │
 /v1/infer         │                                          │ miss                           │
                   │                                circuit breaker ──open──► degraded cache  │
                   │                                          │ closed / probe        or 503  │
                   │                                  dynamic batcher (50 ms / 32)            │
                   │                                          │ one HTTP call per batch        │
                   └──────────────────────────────────────────┼────────────────────────────────┘
                                                              ▼
                                               model backend (:9000)  one forward pass at a time
```

## Quick start

```bash
docker compose up --build          # starts model backend + gateway, one command
```

Verified end to end on a clean 4 vCPU / 8 GiB Debian VM: both containers build and report healthy, `pytest` passes, and `loadtest.py all` reproduces the numbers below (12.1x at c=64 there, p99 490 ms). Full output: `results/docker_compose_run.txt`.

```bash
curl -s localhost:8000/v1/infer -H 'content-type: application/json' \
     -d '{"text":"I love this product, it is amazing"}' | jq
curl -s localhost:8000/metrics | jq                     # JSON metrics
curl -s localhost:8000/metrics/prometheus               # same, Prometheus text format

pip install -r requirements-dev.txt
python loadtest/loadtest.py all                         # batching benchmark + cache + breaker demos
python loadtest/calibrate_threshold.py                  # how the cache threshold was chosen
pytest                                                  # 17 unit tests
```

Real model instead of the stub: `MODEL_MODE=hf docker compose up --build` (DistilBERT SST-2 sentiment, batched on CPU).

### API

`POST /v1/infer`

```json
{ "text": "How can I reset my password?", "task": "sentiment", "cache": "use" }
```

`cache` is `use` (default), `bypass` (skip the cache; used by the batching benchmark) or `refresh` (skip lookup, store the fresh answer).

Response (cache miss, served by a batch):

```json
{
  "output": {"label": "POSITIVE", "score": 0.8, "output": "[positive] I love this product, it is amazing"},
  "cache": {"status": "miss"},
  "batch": {"id": "b-000001-2d061a", "size": 1},
  "degraded": false,
  "breaker_state": "closed",
  "timings_ms": {"queue_wait": 50.38, "model_backend": 96.52, "model_inference": 76.39, "embedding": 17.27, "total": 164.65},
  "request_id": "r-feef872d6657"
}
```

A cache hit returns `cache.status: "hit"` with the `similarity` and the `matched_text`. While the circuit is open a near match comes back as `"degraded_hit"` with `"degraded": true` and an `X-Degraded` header. With no usable cache entry the client gets `503 {"error":{"type":"circuit_open",...}}` with `Retry-After`. Queue overflow gives `429 overloaded`.

| Endpoint | Purpose |
|---|---|
| `POST /v1/infer` | inference |
| `GET /metrics`, `GET /metrics/prometheus` | observability |
| `GET /health`, `GET /ready` | liveness / readiness (readiness checks the backend) |
| `POST /admin/config` | change batching / cache settings at runtime (used by the load test) |
| `POST /admin/cache/clear`, `POST /admin/metrics/reset` | test helpers |
| `POST :9000/admin/chaos` | inject failures / latency into the model backend |

## Repository layout

```
model_server/app/main.py     model backend: latency-realistic stub or real HF model, chaos controls
gateway/app/batcher.py       dynamic batcher
gateway/app/cache.py         semantic cache (TTL + LRU + degraded mode)
gateway/app/embedder.py      micro-batched MiniLM embeddings
gateway/app/breaker.py       circuit breaker state machine
gateway/app/metrics.py       rolling percentiles, rates, distributions
gateway/app/main.py          HTTP API and the request path
loadtest/loadtest.py         load test + demos     loadtest/calibrate_threshold.py   threshold calibration
tests/                       unit tests            results/                          numbers quoted below
```

---

## 1. The model backend, and why the stub is realistic

The model itself is not the point, but a batching benchmark is only meaningful if the backend behaves like a GPU. The stub models one forward pass as

```
latency = BASE_MS + PER_ITEM_MS × batch_size   (± 15% jitter)      BASE_MS = 80, PER_ITEM_MS = 4
```

`BASE_MS` is the fixed cost of a pass (kernel launches, reading weights, host↔device copies); `PER_ITEM_MS` is the small marginal cost of one more row. The backend runs **one pass at a time** (`MODEL_MAX_CONCURRENT_BATCHES=1`), like a single GPU. Those two properties are exactly why batching helps on real hardware, so the stub tests the right thing. Outputs are deterministic per input, which lets the cache tests check that a hit returns the right answer. `MODEL_MODE=hf` swaps in a real DistilBERT classifier with the same API.

## 2. Dynamic batching

**Strategy** (`gateway/app/batcher.py`)

1. `submit()` puts `(text, Future)` on a queue; the caller awaits its own Future.
2. One collector task builds batches. It first waits for an **in-flight slot** (`BATCH_MAX_INFLIGHT=2`), then takes the first queued request. The **window starts at that request's arrival time**, not when the collector picked it up.
3. It adds requests until the **window (50 ms) closes or the batch reaches max size (32)**. A full batch is dispatched immediately, without waiting for the window.
4. The batch goes to the backend as **one HTTP call** in its own task, and the collector goes straight back to step 2. The next batch is collected while this one is running (pipelining).
5. The backend returns predictions in order, and prediction *i* resolves Future *i*. **The client never knows it was batched.** If the call fails, every Future in the batch gets the error.

**What happens to a request that arrives while a batch is mid-flight?** It cannot join that batch, which is already on the wire. It goes onto the queue and into the *next* batch. If an in-flight slot is free, a new window starts at its arrival. If both slots are busy, it waits in the queue. Because the window is anchored to arrival, when a slot frees up the collector does not make it wait a second window: it drains the backlog straight into a batch (up to 32) and dispatches. That is what makes batch size **adapt to load**: about 1 when traffic is light, full batches under heavy traffic. `queue_wait` in `/metrics` shows exactly how long requests sat before dispatch.

**Why 2 in-flight batches and not more?** The backend runs one pass at a time, so a second batch in flight means the next batch is already queued at the model when the current pass finishes (no idle gap), while a deeper pipeline would only add queueing at the backend that the gateway can no longer re-batch. The in-flight limit is also our back-pressure: past it, requests accumulate in the gateway, where they become bigger batches, and past `BATCH_MAX_QUEUE` they get a fast `429` instead of unbounded latency.

### Throughput numbers

`python loadtest/loadtest.py batching`: closed-loop clients, unique inputs, cache bypassed, so this measures batching alone. "Single" is the same gateway with `batch_enabled=false` (every request is its own forward pass). Raw data: `results/benchmark.json`.

| Concurrency | Single rps | Batched rps | Speed-up | Single p50 / p99 (ms) | Batched p50 / p99 (ms) | Avg batch |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 11.1 | 7.1 | 0.6x | 90.4 / 103.7 | 140.4 / 154.3 | 1.0 |
| 8 | 11.8 | 47.7 | **4.0x** | 675.0 / 728.8 | 165.4 / 189.2 | 8.0 |
| 32 | 11.8 | 146.2 | **12.4x** | 2703.2 / 2776.5 | 218.7 / 247.2 | 32.0 |
| 64 | 11.8 | 151.7 | **12.9x** | 5379.8 / 5467.4 | 411.8 / 482.1 | 32.0 |

**Interpretation**

* Unbatched serving is capped at ~11.8 rps (1 / ~85 ms per pass) no matter how many clients there are. Extra load only becomes queueing, so p99 grows linearly to **5.5 s** at 64 clients.
* Batched serving amortises the 80 ms fixed cost over up to 32 requests: **12.9x the throughput at 64 clients, and p99 drops from 5.47 s to 0.48 s**. Per-request latency under load is far lower, which is the property the assignment asks us to prove.
* Throughput flattens between 32 and 64 clients because batches are already full (32). That plateau is the hardware ceiling for this config (32 items per ~208 ms pass). The next lever is a larger max batch, which trades per-pass latency for throughput.
* **The honest cost:** at concurrency 1, batching *adds* ~50 ms (the window) with nothing to batch with. This is the core latency/throughput trade-off. The window is configurable per deployment; for latency-critical, low-traffic endpoints I would lower it to 5 to 10 ms, or dispatch immediately when the backend is idle (see "Next steps").

## 3. Semantic cache

**Design** (`gateway/app/cache.py`, `gateway/app/embedder.py`)

* Each request is embedded with **`all-MiniLM-L6-v2`** (384-d, ONNX Runtime on CPU, model baked into the image). Vectors are L2-normalised, so cosine similarity is a dot product.
* Embedding is CPU work, so it runs off the event loop, and concurrent requests are **micro-batched** (5 ms window) just like the model. An exact-text LRU skips re-embedding identical text (cache hits on repeated text take ~1 ms).
* Cached vectors live in a pre-allocated `max_size × 384` float32 matrix. Lookup is **one matrix-vector product over all entries** (10k × 384 ≈ 1 ms), masked by namespace and age, then argmax.
* **TTL** (`CACHE_TTL_SECONDS=300`): an entry past TTL is invisible to normal traffic. **Max size with LRU eviction** (`CACHE_MAX_SIZE=10000`): an `OrderedDict` of slots; a hit moves the slot to the end, an insert into a full cache first sweeps entries that are useless even for degraded serving (past TTL + grace), then evicts the least recently used.
* Entries are scoped by **namespace = task + model version**, so a cached answer is never served for a different task or after a model upgrade (bumping `MODEL_VERSION` invalidates the cache).
* A near-duplicate insert (similarity ≥ 0.995) refreshes the existing row instead of storing a duplicate.

**It is semantic, not exact-match.** `python loadtest/loadtest.py cache` (`results/cache_demo.json`):

| Request | Result | Similarity | Matched |
|---|---|---:|---|
| How can I reset my password? | hit | 0.992 | How do I reset my password? |
| I forgot my password, how do I reset it? | hit | 0.941 | How do I reset my password? |
| Can you tell me where my order is? | hit | 0.925 | Where is my order? |
| I really love this product, it's amazing | hit | 0.969 | I love this product, it is amazing |
| How do I cancel my **order**? | miss | | (cached: cancel my subscription) |
| This product is **not** good | miss | | |
| The battery **charges** very fast | miss | | (cached: battery drains very fast) |

8/8 paraphrases hit and every hit returned the identical answer the original got; 0/6 hard negatives hit. Cache-hit latency p50 is **~17 ms** (mostly embedding) vs **~162 ms** on the model path.

### Threshold justification: 0.92

I did not pick the threshold by feel. `loadtest/pairs.json` holds 36 labelled pairs: 18 paraphrases, and 18 **hard negatives** that share most words but mean something different (refund vs privacy policy, opening vs closing hours, fast vs slow, good vs not good). `loadtest/calibrate_threshold.py` embeds them with the production model (`results/threshold_calibration.txt`):

| Threshold | Precision | Recall | Wrong answers served | Paraphrases missed |
|---:|---:|---:|---:|---:|
| 0.85 | 94.7% | 100% | 1 | 0 |
| 0.88 | 94.7% | 100% | 1 | 0 |
| 0.90 | 94.1% | 88.9% | 1 | 2 |
| **0.92** | **100%** | **88.9%** | **0** | 2 |
| 0.94 | 100% | 61.1% | 0 | 7 |
| 0.97 | 100% | 38.9% | 0 | 11 |

The two error types do not cost the same. A **miss** costs one inference (~100 ms of GPU). A **false hit** returns a *wrong answer* with full confidence, and the user cannot tell. So I want **100% precision first, then as much recall as possible**: 0.92 is the lowest threshold with zero false hits on this set.

**What happens at the margin.** The most dangerous pair is *"The delivery was fast"* vs *"The delivery was slow"* at **0.902**: an antonym that sentence embeddings place very close together, and for a sentiment model, the opposite label. At 0.90 it would be a false hit. Just above 0.92 sit true paraphrases like *"Is there a student discount?" / "Do you have a student discount?"* (0.924). Just below sit paraphrases we give up: *"Can you explain the refund policy?"* (0.893). Those two cost one extra inference each, which is the right trade. Negation is the same family: *"good" / "not good"* is 0.783, safe at 0.92 but a reason never to run this cache below ~0.85 for classification tasks.

To keep watching the margin in production, `/metrics` exposes a **hit-similarity histogram** and **`near_misses_below_threshold`** (best match within 0.05 below the threshold). Lots of hits in the 0.92 to 0.94 bucket or many near misses means it is time to re-run the calibration on real traffic. The right threshold depends on the task, so it is configurable and could be per namespace: generative answers tolerate a lower threshold than a classifier where one word flips the label.

### Cache staleness vs inference cost

* **TTL is the staleness budget.** A longer TTL saves more inference but serves older answers. For a fixed model (sentiment of a given text never changes) answers only go stale when the model changes, and the namespace handles that, so TTL can be long. For answers that depend on changing data (order status, prices) TTL must follow how fast that data changes, or those endpoints should skip the cache (`cache: "bypass"`).
* **`estimated_model_ms_saved` and `inference_calls_saved`** in `/metrics` put a number on what the cache is buying, to set against how stale it lets answers get (`fresh_entries`, `stale_hits`).
* **Degraded mode changes the trade.** When the circuit is open the alternative to a cached answer is a 503, so the gateway accepts entries up to `CACHE_STALE_GRACE_SECONDS` (1 h) past TTL and lowers the bar to `CACHE_DEGRADED_THRESHOLD=0.88` (100% recall on the calibration set, one known risky pair, the fast/slow antonym). Every such answer is flagged `degraded: true`, `stale: true` when applicable, and `X-Degraded`, so the client can decide whether to trust it.

## 4. Circuit breaker and degradation

Hand-written in `gateway/app/breaker.py`, unit-tested with a fake clock.

```
              N consecutive failed or slow backend calls
     CLOSED ───────────────────────────────────────────►  OPEN  ◄──────────────┐
       ▲                                                   │                    │
       │ K consecutive successful probe calls              │ cooldown elapsed   │ any probe fails
       │                                                   ▼                    │ (trip_count++, cooldown restarts)
       └─────────────────────────────────────────────  HALF_OPEN ──────────────┘
```

| Setting | Default | Meaning |
|---|---|---|
| `CB_FAILURE_THRESHOLD` (N) | 5 | consecutive failed calls that open the circuit |
| `CB_LATENCY_THRESHOLD_MS` | 1000 | a call slower than this counts as a failure |
| `CB_COOLDOWN_SECONDS` | 10 | time in OPEN before probing |
| `CB_HALF_OPEN_PROBE_RATIO` | 0.10 | share of requests let through in HALF_OPEN |
| `CB_HALF_OPEN_MAX_PROBES` | 5 | cap on probes in flight at once |
| `CB_HALF_OPEN_SUCCESSES` (K) | 3 | successful probe calls needed to close |

**Design decisions worth calling out**

* **The unit of failure is one backend call (one batch), not one client request.** If a single failed batch of 32 counted as 32 failures, one transient error would trip the breaker. Counting calls means N *independent* failures in a row are needed, which is what "the backend is unhealthy" actually looks like.
* **Slow counts as failed.** An overloaded model that answers in 5 s is the main thing a breaker protects against, so a call over the latency threshold counts as a failure even if it succeeded. The backend call also has a hard timeout (`BACKEND_TIMEOUT_S`).
* **OPEN rejects immediately**, with no network call: `503 circuit_open`, a clear message and `Retry-After` set to the remaining cooldown.
* **OPEN → HALF_OPEN is lazy:** checked on the next request after the cooldown, so no timer task is needed.
* **HALF_OPEN admits only a fraction** (10%, max 5 in flight). Everything else is treated as if the circuit were open (cache or 503), so a backend that is still sick gets a trickle, not the full load. Any failed probe reopens the circuit and restarts the cooldown; K successes close it.
* **Generation guard against stale results.** Every transition increments a `generation` counter, and each request carries the generation it was admitted under. Results from an older generation are ignored. Without it, a slow batch dispatched while CLOSED that fails *after* the breaker moved to HALF_OPEN would be mistaken for a failed probe and reopen the circuit (covered by `test_stale_results_from_earlier_state_are_ignored`).
* **No locks needed:** the breaker runs on one asyncio event loop and never awaits between reading and writing state.

**Graceful degradation.** When the breaker rejects a request, or a backend call fails, the gateway tries the cache in degraded mode before returning an error. `python loadtest/loadtest.py breaker` (`results/breaker_demo.txt`):

```
t+ 0.3s  model backend set to hard_down
t+ 0.4s  new request -> HTTP 502 backend_http_error breaker=closed      (x4)
t+ 0.6s  new request -> HTTP 502 backend_http_error breaker=open        5th failure trips it
t+ 0.6s  new request -> HTTP 503 circuit_open breaker=open              rejected instantly
t+ 0.6s  while OPEN 'How can I reset my password?'       -> 200 cache=hit          sim=0.9917
t+ 0.7s  while OPEN 'Can you explain the refund policy?' -> 200 cache=degraded_hit sim=0.893 degraded=True
t+ 0.7s  while OPEN 'Do you ship internationally?'       -> 503 circuit_open        (nothing close enough)
t+ 0.7s  model backend repaired; waiting 10s cooldown
t+11.2s  recovery request #0 -> 503 breaker=half_open                  not chosen as a probe
t+11.7s  recovery request #47 -> 200 breaker=closed                    3 probe calls succeeded
```

## 5. Observability

### Metrics (`GET /metrics`, also `/metrics/prometheus`)

A full real snapshot is in `results/metrics_sample.json` (24 concurrent clients, ~40% repeated questions, after a breaker trip). Highlights and how to read them:

| Section | Fields | Sample | What it tells you |
|---|---|---|---|
| `requests` | `rate_rps_10s/60s`, `by_outcome`, `by_cache_status`, `error_rate`, `in_flight` | 38.2 rps, 0% errors | traffic and whether it is succeeding |
| `latency_ms.total_request` | p50/p95/p99 | 302 / 446 / 523 ms | what users feel |
| `latency_ms.total_request_cache_hit` vs `_model_path` | p50 | 0.8 ms vs 369 ms | splits the blend above into its two very different paths |
| `latency_ms.model_backend_call` | p50/p95/p99 per batch call | 140 / 185 / 195 ms | **model latency separate from total**: is the model slow? |
| `latency_ms.model_inference_reported` | p50 | 95 ms | pure inference time reported by the backend; the gap to the call is network/serialisation |
| `latency_ms.queue_wait` | p50/p99 | 51 / 130 ms | time spent waiting to be batched; ~window at low load, grows when saturated |
| `latency_ms.embedding` | p50/p95 | 71 / 228 ms | is the cache's embedding step the bottleneck? (here it is: the gateway shared one CPU with the load generator) |
| `batching` | `size_distribution`, `avg_batch_size`, `flush_reasons` (window/full), `queue_depth`, `inflight_batches` | avg 4.7 | is batching effective? `full` flushes mean we're at max batch |
| `cache` | `hit_rate`, `avg_hit_similarity`, `inference_calls_saved`, `estimated_backend_calls_saved`, `estimated_model_ms_saved`, `hit_similarity_histogram`, `near_misses_below_threshold`, `degraded_hits`, `stale_hits`, evictions | 39.5% hits, avg sim 0.989, 151 calls saved | value of the cache and whether the threshold is healthy |
| `circuit_breaker` | `state`, `trip_count`, `consecutive_failures`, `probes_in_flight`, `rejected_requests`, `retry_after_s`, `recent_transitions` (with reasons) | closed, 1 trip | backend health and history |
| `backend` / `errors` | calls by outcome, errors by type | | `backend_timeout` vs `backend_unreachable` vs `backend_http_error` |

Percentiles are over a rolling window of the latest 5,000 samples, so they describe *now* rather than an average since start-up.

### Structured logs (JSON, one object per line on stdout)

Every request:

```json
{"ts": 1798706595.147, "event": "request", "request_id": "r-bfe983d51eb3", "status": 200, "outcome": "ok",
 "cache": "miss", "batch_id": "b-001462-eaa711", "batch_size": 1, "model_latency_ms": 87.22,
 "queue_wait_ms": 50.71, "embed_ms": 26.57, "total_latency_ms": 166.26, "breaker_state": "closed"}
```

Every batch, with the request IDs it carried, so you can join both ways:

```json
{"ts": 1798706595.146, "event": "batch_completed", "batch_id": "b-001462-eaa711", "batch_size": 1, "flush_reason": "window",
 "model_latency_ms": 87.22, "model_inference_ms": 84.3, "queue_wait_ms_max": 50.71, "breaker_state": "closed",
 "request_ids": ["r-bfe983d51eb3"]}
```

Plus `circuit_transition` events (from, to, reason, trip_count), `batch_failed` with the backend error, `config_updated` and `cache_sweep`. Cache hits log `"cache": "hit"` and their `similarity`; errors log `error`. Clients can pass `X-Request-ID` to trace a request end to end, and it is echoed back.

### Incident runbook: debugging with metrics and logs only

| Symptom | Look at | Diagnosis |
|---|---|---|
| p99 up | `model_backend_call` p99 up? | the model got slower (check `model_inference_reported` to rule out network) |
| | `queue_wait` up, `flush_reasons.full` dominant, `queue_depth` growing | saturated: need more model capacity or bigger batches |
| | `embedding` p95 up | gateway CPU-bound on embeddings |
| 503s | `circuit_breaker.state`, `recent_transitions[].reason` | breaker open, and why (errors vs slow) |
| 502/504s | `errors`, `backend.calls` | `backend_timeout` vs `backend_unreachable` vs HTTP errors |
| 429s | `queue_depth`, `requests.rate_rps_10s` | load above capacity; back-pressure working |
| wrong answers reported | grep the `request_id`: `cache`, `similarity`, `matched_text` | false cache hit? check `hit_similarity_histogram` near 0.92 |
| hit rate dropped | `evictions_lru`, `size` vs `max_size`, `fresh_entries` | cache too small, or TTL too short |

## 6. Scaling to 10x the current load

The current single replica tops out around **150 rps** of unique traffic, set by one model worker running 32-item passes.

1. **Scale the model tier first; it is the bottleneck.** Run several model replicas (one per GPU). The gateway's batcher becomes one dispatcher per replica, sending each batch to the **least-loaded** replica (fewest in-flight batches, lowest recent latency). Every replica gets full batches and a sick replica is avoided instead of slowing everyone.
2. **One circuit breaker per backend replica**, so one bad GPU is ejected while the others keep serving. Keep a global view in metrics.
3. **Scale the gateway horizontally** behind a load balancer. It is stateless except for the cache, so:
4. **Move the cache to a shared tier:** Redis (vectors + answers, TTL built in) or Redis/Qdrant with an **ANN index (HNSW)** once entries pass ~100k, where a brute-force scan stops being ~1 ms. A shared cache also raises the hit rate, since every replica benefits from every answer. Keep a small in-process L1 for the hottest entries.
5. **Tune batching for the new hardware:** with real GPUs, raise `max_batch_size` to the largest batch that fits the latency SLO, and measure the knee of the throughput curve (the `results/` table shows where ours flattens).
6. **Embeddings off the gateway CPU:** embed on the GPU tier or a dedicated embedding service once embedding shows up in `latency_ms.embedding`.
7. **Admission control and priorities:** keep the bounded queue (fast 429s beat timeouts), add per-tenant rate limits, and a priority lane so interactive traffic is not stuck behind bulk jobs.
8. **Autoscale on the right signal:** `queue_wait` p95 and `batching.flush_reasons.full` ratio, not CPU.
9. **Metrics to a real backend:** Prometheus scrape of `/metrics/prometheus` (already exposed), OpenTelemetry traces keyed on `request_id` / `batch_id`, and alerts on p99, error rate and breaker trips.

## Next steps (not done, deliberately scoped out)

* Dispatch immediately when the backend is idle and nothing is in flight (removes the 50 ms penalty at concurrency 1 while keeping batching under load).
* Re-rank borderline cache matches (0.90 to 0.95) with a cross-encoder, or a negation/antonym guard, to recover the paraphrases we currently give up at the margin.
* In-flight request coalescing: identical requests already waiting for the model share one slot in the batch.
* Per-namespace thresholds and TTLs.

## Configuration reference

All settings are environment variables in `docker-compose.yml` (defaults in `gateway/app/config.py`). Batching: `BATCH_ENABLED`, `BATCH_WINDOW_MS`, `BATCH_MAX_SIZE`, `BATCH_MAX_INFLIGHT`, `BATCH_MAX_QUEUE`. Cache: `CACHE_ENABLED`, `CACHE_SIMILARITY_THRESHOLD`, `CACHE_DEGRADED_THRESHOLD`, `CACHE_TTL_SECONDS`, `CACHE_STALE_GRACE_SECONDS`, `CACHE_MAX_SIZE`, `EMBEDDING_MODEL`. Breaker: `CB_*` (table above). Backend: `MODEL_URL`, `BACKEND_TIMEOUT_S`, `MODEL_VERSION`; model stub: `MODEL_BASE_MS`, `MODEL_PER_ITEM_MS`, `MODEL_JITTER_PCT`, `MODEL_MAX_CONCURRENT_BATCHES`, `MODEL_MODE`.
