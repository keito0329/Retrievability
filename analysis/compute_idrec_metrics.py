#!/usr/bin/env python3
"""Compute Recall@K and NDCG@K for SASRec/BSARec from prediction files."""
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATASETS = ["beauty", "ml1m", "sports", "steam", "toys"]
MODELS = ["SASRec", "BSARec"]
KS = [5, 10, 20]
BASE = ROOT / "artifacts" / "raw" / "peruser_metrics" / "idrec"


def ndcg_at_k(answer_id, pred_ids, k):
    preds = pred_ids[:k]
    if answer_id in preds:
        rank = preds.index(answer_id) + 1
        return 1.0 / math.log2(rank + 1)
    return 0.0


def recall_at_k(answer_id, pred_ids, k):
    return 1.0 if answer_id in pred_ids[:k] else 0.0


def compute_metrics(pred_file):
    metrics = {k: {"recall": 0.0, "ndcg": 0.0} for k in KS}
    n = 0
    with open(pred_file) as f:
        for line in f:
            rec = json.loads(line)
            answer = rec["answer_item_id"]
            preds = rec["pred_item_ids"]
            n += 1
            for k in KS:
                metrics[k]["recall"] += recall_at_k(answer, preds, k)
                metrics[k]["ndcg"] += ndcg_at_k(answer, preds, k)
    for k in KS:
        metrics[k]["recall"] /= n
        metrics[k]["ndcg"] /= n
    return metrics, n


results = {}
for model in MODELS:
    results[model] = {}
    for ds in DATASETS:
        pred_file = BASE / model / "test_top100" / f"{ds}_predictions.jsonl"
        if not pred_file.exists():
            print(f"  MISSING: {pred_file}", file=sys.stderr)
            continue
        m, n = compute_metrics(pred_file)
        results[model][ds] = m
        print(f"{model:8s} {ds:12s} n={n}  " +
              "  ".join(f"R@{k}={m[k]['recall']*100:.2f}% N@{k}={m[k]['ndcg']*100:.2f}%" for k in KS))

# Print as CSV
print("\n--- CSV ---")
print("model,dataset,Recall@5,NDCG@5,Recall@10,NDCG@10,Recall@20,NDCG@20")
for model in MODELS:
    for ds in DATASETS:
        if ds not in results[model]:
            continue
        m = results[model][ds]
        print(f"{model},{ds}," +
              f"{m[5]['recall']*100:.4f},{m[5]['ndcg']*100:.4f}," +
              f"{m[10]['recall']*100:.4f},{m[10]['ndcg']*100:.4f}," +
              f"{m[20]['recall']*100:.4f},{m[20]['ndcg']*100:.4f}")
