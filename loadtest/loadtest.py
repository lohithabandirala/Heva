"""
Load test for the inference gateway.

Scenarios
  batching  Closed-loop load at several concurrency levels, once with batching
            OFF (every request is its own forward pass) and once with batching
            ON. Cache is bypassed and every text is unique, so the comparison
            measures batching alone. Prints throughput and latency percentiles
            and writes results/benchmark.md + results/benchmark.json.
  cache     Seeds the cache with questions, then sends paraphrases (should hit
            and return the SAME answer) and hard negatives (should miss).
  breaker   Breaks the model backend with chaos, shows the circuit opening,
            cached answers still being served while it is open, then repairs
            the backend and shows the half-open -> closed recovery.
  all       All three, in that order.

Usage
  docker compose up --build -d
  python loadtest/loadtest.py all                       # defaults to http://localhost:8000
  python loadtest/loadtest.py batching --levels 1,8,32,64 --requests 600
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import string
import time
import uuid
from typing import Dict, List

import aiohttp
import numpy as np

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
WORDS = ("great terrible slow fast love hate refund delivery battery screen support price quality app update "
         "crash order shipping helpful broken amazing awful camera sound warranty").split()


def random_text() -> str:
    body = " ".join(random.choice(WORDS) for _ in range(random.randint(6, 14)))
    return f"{body} #{uuid.uuid4().hex[:8]}"


async def post(session, base, text, cache="bypass"):
    # One retry on a stale keep-alive socket: the server may close an idle pooled
    # connection between phases at the same moment the client reuses it.
    for attempt in range(2):
        t0 = time.perf_counter()
        try:
            async with session.post(f"{base}/v1/infer", json={"text": text, "cache": cache}) as r:
                body = await r.json()
                return r.status, (time.perf_counter() - t0) * 1000, body
        except aiohttp.ServerDisconnectedError:
            if attempt:
                raise


async def admin(session, base, path, payload=None, model_base=None):
    url = f"{model_base or base}{path}"
    async with session.post(url, json=payload or {}) as r:
        return await r.json()


async def get_metrics(session, base):
    async with session.get(f"{base}/metrics") as r:
        return await r.json()


# --------------------------------------------------------------------------- #
async def run_level(session, base, concurrency: int, total: int) -> Dict:
    latencies: List[float] = []
    statuses: Dict[int, int] = {}
    counter = {"n": 0}

    async def worker():
        while counter["n"] < total:
            counter["n"] += 1
            status, ms, _ = await post(session, base, random_text())
            statuses[status] = statuses.get(status, 0) + 1
            if status == 200:
                latencies.append(ms)

    t0 = time.perf_counter()
    await asyncio.gather(*[worker() for _ in range(concurrency)])
    wall = time.perf_counter() - t0
    m = await get_metrics(session, base)
    a = np.array(latencies) if latencies else np.array([0.0])
    return {
        "concurrency": concurrency,
        "requests": total,
        "ok": statuses.get(200, 0),
        "throughput_rps": round(len(latencies) / wall, 1),
        "p50_ms": round(float(np.percentile(a, 50)), 1),
        "p95_ms": round(float(np.percentile(a, 95)), 1),
        "p99_ms": round(float(np.percentile(a, 99)), 1),
        "avg_batch_size": m["batching"]["avg_batch_size"],
        "backend_calls": m["batching"]["batches"],
        "model_call_p50_ms": m["latency_ms"]["model_backend_call"]["p50"],
        "queue_wait_p50_ms": m["latency_ms"]["queue_wait"]["p50"],
    }


async def scenario_batching(session, base, levels: List[int], requests: int, window_ms: float, max_batch: int):
    print("\n=== Batching benchmark (cache bypassed, unique inputs) ===")
    rows = []
    for enabled in (False, True):
        await admin(session, base, "/admin/config",
                    {"batch_enabled": enabled, "batch_window_ms": window_ms, "batch_max_size": max_batch})
        for c in levels:
            await admin(session, base, "/admin/metrics/reset")
            n = max(requests, c * 4) if enabled or c <= 8 else max(requests // 2, c * 3)
            r = await run_level(session, base, c, n)
            r["mode"] = "batched" if enabled else "single"
            rows.append(r)
            print(f"  {r['mode']:8s} c={c:<3d} {r['throughput_rps']:7.1f} rps  p50 {r['p50_ms']:7.1f}  "
                  f"p95 {r['p95_ms']:7.1f}  p99 {r['p99_ms']:7.1f} ms  avg batch {r['avg_batch_size']}")
    await admin(session, base, "/admin/config", {"batch_enabled": True})

    by = {(r["mode"], r["concurrency"]): r for r in rows}
    lines = ["| Concurrency | Single rps | Batched rps | Speed-up | Single p50 / p99 (ms) | Batched p50 / p99 (ms) | Avg batch |",
             "|---:|---:|---:|---:|---:|---:|---:|"]
    for c in levels:
        s, b = by[("single", c)], by[("batched", c)]
        speed = b["throughput_rps"] / s["throughput_rps"] if s["throughput_rps"] else 0
        lines.append(f"| {c} | {s['throughput_rps']} | {b['throughput_rps']} | {speed:.1f}x | "
                     f"{s['p50_ms']} / {s['p99_ms']} | {b['p50_ms']} / {b['p99_ms']} | {b['avg_batch_size']} |")
    table = "\n".join(lines)
    print("\n" + table)
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "benchmark.json"), "w") as f:
        json.dump(rows, f, indent=2)
    with open(os.path.join(RESULTS, "benchmark.md"), "w") as f:
        f.write(f"Window {window_ms} ms, max batch {max_batch}. Generated {time.strftime('%Y-%m-%d %H:%M %Z')}.\n\n{table}\n")
    return rows


# --------------------------------------------------------------------------- #
SEEDS = ["How do I reset my password?", "What is your refund policy?", "Where is my order?",
         "How do I cancel my subscription?", "I love this product, it is amazing",
         "This app is terrible and keeps crashing", "The battery drains very fast", "Do you ship internationally?"]
PARAPHRASES = [("How can I reset my password?", 0), ("I forgot my password, how do I reset it?", 0),
               ("What's your refund policy?", 1), ("Can you tell me where my order is?", 2),
               ("How can I cancel my subscription?", 3), ("I really love this product, it's amazing", 4),
               ("This app is terrible, it keeps crashing", 5), ("The battery drains really fast", 6)]
NEGATIVES = ["How do I change my username?", "What is your privacy policy?", "How do I cancel my order?",
             "This product is not good", "The battery charges very fast", "Is there a senior discount?"]


async def scenario_cache(session, base):
    print("\n=== Semantic cache correctness ===")
    await admin(session, base, "/admin/cache/clear")
    await admin(session, base, "/admin/metrics/reset")
    seeded = {}
    for i, s in enumerate(SEEDS):
        _, _, body = await post(session, base, s, cache="use")
        seeded[i] = body["output"]
    hits = correct = 0
    for text, src in PARAPHRASES:
        _, ms, body = await post(session, base, text, cache="use")
        c = body["cache"]
        is_hit = c["status"] == "hit"
        same = body["output"] == seeded[src]
        hits += is_hit
        correct += is_hit and same
        print(f"  paraphrase  {c['status']:5s} sim={c.get('similarity', '-')!s:6s} {ms:6.1f} ms  {text!r} -> matched {c.get('matched_text')!r}")
    false_hits = 0
    for text in NEGATIVES:
        _, ms, body = await post(session, base, text, cache="use")
        c = body["cache"]
        false_hits += c["status"] == "hit"
        print(f"  negative    {c['status']:5s} {ms:6.1f} ms  {text!r}" + (f" -> WRONGLY matched {c.get('matched_text')!r}" if c["status"] == "hit" else ""))
    m = await get_metrics(session, base)
    summary = {"paraphrase_hits": f"{hits}/{len(PARAPHRASES)}", "hits_with_identical_answer": f"{correct}/{hits}",
               "false_hits_on_hard_negatives": f"{false_hits}/{len(NEGATIVES)}",
               "metrics_cache": {k: m["cache"][k] for k in ("hit_rate", "avg_hit_similarity", "inference_calls_saved",
                                                           "near_misses_below_threshold", "hit_similarity_histogram")},
               "latency_hit_p50_ms": m["latency_ms"]["total_request_cache_hit"]["p50"],
               "latency_model_path_p50_ms": m["latency_ms"]["total_request_model_path"]["p50"]}
    print(json.dumps(summary, indent=2))
    with open(os.path.join(RESULTS, "cache_demo.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return summary


# --------------------------------------------------------------------------- #
async def scenario_breaker(session, base, model_base):
    print("\n=== Circuit breaker + degradation ===")
    await admin(session, base, "/admin/cache/clear")
    await admin(session, base, "/admin/metrics/reset")
    cfg = await (await session.get(f"{base}/admin/config")).json()
    cooldown = cfg["breaker"]["cooldown_seconds"]
    timeline = []

    def note(msg):
        line = f"t+{time.perf_counter() - t0:5.1f}s  {msg}"
        timeline.append(line)
        print("  " + line)

    t0 = time.perf_counter()
    for q in ("How do I reset my password?", "What is your refund policy?"):
        await post(session, base, q, cache="use")
    note("cached answers for 'How do I reset my password?' and 'What is your refund policy?'")
    await admin(session, base, "/admin/chaos", {"hard_down": True}, model_base=model_base)
    note("model backend set to hard_down")
    for i in range(8):
        status, _, body = await post(session, base, f"unique request {i} {uuid.uuid4().hex[:6]}")
        note(f"new request -> HTTP {status} {body.get('error', {}).get('type', '')} breaker={body.get('breaker_state')}")
    for q in ("How can I reset my password?", "Can you explain the refund policy?", "Do you ship internationally?"):
        status, _, body = await post(session, base, q, cache="use")
        c = body.get("cache", {})
        note(f"while OPEN {q!r} -> HTTP {status} cache={c.get('status')} sim={c.get('similarity')} "
             f"degraded={body.get('degraded')} {body.get('error', {}).get('type', '')}")
    await admin(session, base, "/admin/chaos", {"hard_down": False}, model_base=model_base)
    note(f"model backend repaired; waiting {cooldown:.0f}s cooldown")
    await asyncio.sleep(cooldown + 0.5)
    states = []
    for i in range(80):
        status, _, body = await post(session, base, f"recovery request {i} {uuid.uuid4().hex[:6]}")
        st = body.get("breaker_state")
        if not states or states[-1][0] != st:
            states.append((st, i))
            note(f"recovery request #{i} -> HTTP {status} breaker={st}")
        if st == "closed" and status == 200:
            break
    m = await get_metrics(session, base)
    note(f"final breaker: {m['circuit_breaker']['state']}, trip_count={m['circuit_breaker']['trip_count']}")
    with open(os.path.join(RESULTS, "breaker_demo.txt"), "w") as f:
        f.write("\n".join(timeline) + "\n\nrecent transitions:\n" +
                json.dumps(m["circuit_breaker"]["recent_transitions"], indent=2) + "\n")
    return timeline


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scenario", choices=["batching", "cache", "breaker", "all"])
    ap.add_argument("--base", default=os.getenv("GATEWAY_URL", "http://localhost:8000"))
    ap.add_argument("--model-base", default=os.getenv("MODEL_URL", "http://localhost:9000"))
    ap.add_argument("--levels", default="1,8,32,64")
    ap.add_argument("--requests", type=int, default=400)
    ap.add_argument("--window-ms", type=float, default=50)
    ap.add_argument("--max-batch", type=int, default=32)
    args = ap.parse_args()
    os.makedirs(RESULTS, exist_ok=True)
    timeout = aiohttp.ClientTimeout(total=60)
    conn = aiohttp.TCPConnector(limit=0)
    async with aiohttp.ClientSession(timeout=timeout, connector=conn) as s:
        if args.scenario in ("batching", "all"):
            await scenario_batching(s, args.base, [int(x) for x in args.levels.split(",")], args.requests,
                                    args.window_ms, args.max_batch)
        if args.scenario in ("cache", "all"):
            await scenario_cache(s, args.base)
        if args.scenario in ("breaker", "all"):
            await scenario_breaker(s, args.base, args.model_base)


if __name__ == "__main__":
    asyncio.run(main())
