"""
Pick the semantic-cache similarity threshold from data, not by feel.

Embeds every labelled pair in pairs.json with the same model the gateway uses,
then for each candidate threshold reports:
  precision  - of the pairs that WOULD be served from cache, how many are correct
  recall     - of the pairs that SHOULD hit, how many do
  false hits - wrong answers served from cache (the expensive mistake)

Usage:  python loadtest/calibrate_threshold.py [--model sentence-transformers/all-MiniLM-L6-v2]
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "gateway"))
from app.embedder import FastEmbedEmbedder  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
ap.add_argument("--pairs", default=os.path.join(os.path.dirname(__file__), "pairs.json"))
args = ap.parse_args()

pairs = json.load(open(args.pairs))["pairs"]
emb = FastEmbedEmbedder(args.model)
scored = []
for a, b, y in pairs:
    v = emb.embed([a, b])
    scored.append((float(v[0] @ v[1]), y, a, b))

pos = sorted(s for s, y, *_ in scored if y == 1)
neg = sorted(s for s, y, *_ in scored if y == 0)
print(f"{len(pos)} paraphrase pairs: min {pos[0]:.3f}  median {pos[len(pos)//2]:.3f}")
print(f"{len(neg)} different-meaning pairs: max {neg[-1]:.3f}  median {neg[len(neg)//2]:.3f}\n")

print("threshold  precision  recall  false_hits  missed_paraphrases")
for t in [0.80, 0.82, 0.85, 0.88, 0.90, 0.91, 0.92, 0.93, 0.94, 0.95, 0.97]:
    tp = sum(1 for s, y, *_ in scored if s >= t and y == 1)
    fp = sum(1 for s, y, *_ in scored if s >= t and y == 0)
    fn = sum(1 for s, y, *_ in scored if s < t and y == 1)
    prec = tp / (tp + fp) if tp + fp else 1.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    print(f"  {t:.2f}      {prec:6.1%}   {rec:6.1%}      {fp:2d}            {fn:2d}")

print("\nHardest cases (closest to the boundary):")
for s, y, a, b in sorted(scored, key=lambda x: abs(x[0] - 0.92))[:8]:
    print(f"  {s:.3f}  {'SAME' if y else 'DIFF'}  {a!r} vs {b!r}")
