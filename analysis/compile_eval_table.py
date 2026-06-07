#!/usr/bin/env python3
"""Compile the paper evaluation table under the unified protocol.

Protocol:
  - all official idrec test users
  - filter_seen=True
  - no sampled negatives

Usage:
  python -m analysis.compile_eval_table
  python -m analysis.compile_eval_table --dataset beauty
  python -m analysis.compile_eval_table --dataset beauty sports
"""
import argparse
import json
import math
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
KS = [5, 10, 20]
DS_ORDER = ["beauty", "sports", "toys", "ml1m", "steam"]
MODEL_ORDER = [
    "SASRec",
    "BSARec",
    "TIGER",
    "LIGER-genret",
    "LIGER-dense",
    "LIGER-uni",
    "SASRec+DirectLinear",
    "BSARec+DirectLinear",
    "GLoSS-1B",
    "GLoSS-3B",
    "GLoSS-8B",
]


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------

def ndcg_at_k(answer, preds, k):
    topk = preds[:k]
    if answer not in topk:
        return 0.0
    rank = topk.index(answer) + 1
    return 1.0 / math.log2(rank + 1)


def official_reviewer_ids(dataset):
    maps = ROOT / f"third_party/BSARec/src/data/gloss/gloss_{dataset}_maps/user_id_to_reviewer.json"
    if not maps.exists():
        return None
    data = json.loads(maps.read_text())
    return set(str(v) for v in data.values())


def metric_row(model, dataset, totals, n):
    if n == 0:
        return None
    row = {"model": model, "dataset": dataset, "num_users": n}
    for k in KS:
        row[f"Recall@{k}"] = totals[k]["recall"] / n * 100
        row[f"NDCG@{k}"] = totals[k]["ndcg"] / n * 100
    return row


def load_metric_jsonl(model, dataset, path, reviewer_filter=None):
    if not path.exists():
        return None
    totals = {k: {"recall": 0.0, "ndcg": 0.0} for k in KS}
    n = 0
    with path.open() as f:
        for line in f:
            rec = json.loads(line)
            reviewer_id = str(rec.get("reviewer_id", ""))
            if reviewer_filter is not None and reviewer_id not in reviewer_filter:
                continue
            n += 1
            for k in KS:
                totals[k]["recall"] += float(rec.get(f"recall@{k}", 0.0) or 0.0)
                totals[k]["ndcg"] += float(rec.get(f"ndcg@{k}", 0.0) or 0.0)
    return metric_row(model, dataset, totals, n)


def load_single_k_metric_jsonl(path, k, reviewer_filter=None):
    if not path.exists():
        return None
    total_recall = 0.0
    total_ndcg = 0.0
    n = 0
    with path.open() as f:
        for line in f:
            rec = json.loads(line)
            reviewer_id = str(rec.get("reviewer_id", ""))
            if reviewer_filter is not None and reviewer_id not in reviewer_filter:
                continue
            if f"recall@{k}" not in rec or f"ndcg@{k}" not in rec:
                return None
            n += 1
            total_recall += float(rec.get(f"recall@{k}", 0.0) or 0.0)
            total_ndcg += float(rec.get(f"ndcg@{k}", 0.0) or 0.0)
    if n == 0:
        return None
    return {
        f"Recall@{k}": total_recall / n * 100,
        f"NDCG@{k}": total_ndcg / n * 100,
        f"num_users@{k}": n,
    }


def load_prediction_jsonl(model, dataset, path, reviewer_filter=None):
    if not path.exists():
        return None
    totals = {k: {"recall": 0.0, "ndcg": 0.0} for k in KS}
    n = 0
    with path.open() as f:
        for line in f:
            rec = json.loads(line)
            reviewer_id = str(rec.get("reviewer_id", ""))
            if reviewer_filter is not None and reviewer_id not in reviewer_filter:
                continue
            answer = rec.get("answer_item_id")
            preds = rec.get("pred_item_ids") or []
            n += 1
            for k in KS:
                totals[k]["recall"] += 1.0 if answer in preds[:k] else 0.0
                totals[k]["ndcg"] += ndcg_at_k(answer, preds, k)
    return metric_row(model, dataset, totals, n)


def load_first_existing(model, dataset, paths, reviewer_filter=None):
    for path in paths:
        row = load_metric_jsonl(model, dataset, path, reviewer_filter=reviewer_filter)
        if row is not None:
            row["source_path"] = str(path.relative_to(ROOT))
            return row
    return None


def tiger_result_dir(dataset):
    rel = {
        "beauty": "Amazon_Beauty/tiger_gloss_Beauty_seed_42",
        "sports": "Amazon_Sports_and_Outdoors/tiger_gloss_Sports_and_Outdoors_seed_42",
        "toys": "Amazon_Toys_and_Games/tiger_gloss_Toys_and_Games_seed_42",
        "ml1m": "Amazon_ml1m/tiger_gloss_ml1m_seed_42",
        "steam": "steam_steam/tiger_gloss_steam_seed_42",
    }.get(dataset)
    return ROOT / "third_party/liger/results/tiger" / rel / "results" if rel else None


def liger_result_dir(dataset):
    rel = {
        "beauty": "Amazon_Beauty/liger_Beauty_seed_42",
        "sports": "Amazon_Sports_and_Outdoors/liger_Sports_and_Outdoors_seed_42",
        "toys": "Amazon_Toys_and_Games/liger_Toys_and_Games_seed_42",
        "ml1m": "Amazon_ml1m/liger_ml1m_seed_42",
        "steam": "steam_steam/liger_steam_seed_42",
    }.get(dataset)
    return ROOT / "third_party/liger/results/liger" / rel / "results" if rel else None


def load_direct_linear(k5_csv, k10_csv, k20_csv, official_users, variant="direct_rec5_sum"):
    out = {}
    for k, fpath in [(5, k5_csv), (10, k10_csv), (20, k20_csv)]:
        if not fpath.exists():
            continue
        df = pd.read_csv(fpath)
        sub = df[df.variant == variant]
        for _, rec in sub.iterrows():
            key = (rec["model"], rec["dataset"])
            out.setdefault(key, {
                "model": f"{rec['model']}+DirectLinear",
                "dataset": rec["dataset"],
            })
            out[key][f"Recall@{k}"] = float(rec["recall@10"]) * 100
            out[key][f"NDCG@{k}"] = float(rec["ndcg@10"]) * 100
    result = []
    for row in out.values():
        row["ranking_protocol"] = "candidate/beam"
        row["filter_seen"] = True
        reviewers = official_users.get(row["dataset"])
        row["num_users"] = len(reviewers) if reviewers is not None else None
        row["source_path"] = "artifacts/raw/outputs/rrf_ablation_*_direct*.csv"
        result.append(row)
    return result


# ---------------------------------------------------------------------------
# Build results table
# ---------------------------------------------------------------------------

def build_rows(datasets: list[str], official_users: dict) -> list[dict]:
    rows: list[dict] = []

    for model in ["SASRec", "BSARec"]:
        for ds in datasets:
            pred_file = ROOT / f"artifacts/raw/peruser_metrics/idrec/{model}/test_top100/{ds}_predictions.jsonl"
            row = load_prediction_jsonl(model, ds, pred_file, reviewer_filter=official_users.get(ds))
            if row:
                row["ranking_protocol"] = "full-catalog"
                row["filter_seen"] = True
                row["source_path"] = str(pred_file.relative_to(ROOT))
                rows.append(row)

    for ds in datasets:
        base = tiger_result_dir(ds)
        if base is None:
            continue
        row = load_first_existing(
            "TIGER", ds,
            [base / "peruser_test_all_genret_5_10_20_filtered_seen.jsonl"],
            reviewer_filter=official_users.get(ds),
        )
        if row:
            row["ranking_protocol"] = "candidate/beam"
            row["filter_seen"] = True
            rows.append(row)

    for ds in datasets:
        base = liger_result_dir(ds)
        if base is None:
            continue
        for model, method in [
            ("LIGER-genret", "genret"),
            ("LIGER-dense", "dense"),
            ("LIGER-uni", "uni_gen20"),
        ]:
            row = load_first_existing(
                model, ds,
                [base / f"peruser_test_all_{method}_5_10_20_filtered_seen.jsonl"],
                reviewer_filter=official_users.get(ds),
            )
            if row:
                row["ranking_protocol"] = "full-catalog" if model == "LIGER-dense" else "candidate/beam"
                row["filter_seen"] = True
                rows.append(row)

    rows.extend(load_direct_linear(
        ROOT / "artifacts/raw/outputs/rrf_ablation_k5_direct.csv",
        ROOT / "artifacts/raw/outputs/rrf_ablation_rec5_direct_linear_sum.csv",
        ROOT / "artifacts/raw/outputs/rrf_ablation_k20_direct.csv",
        official_users,
    ))

    gloss_labels = {"llama-1b": "GLoSS-1B", "llama-3b": "GLoSS-3B", "llama-8b": "GLoSS-8B"}
    for llm, label in gloss_labels.items():
        for ds in datasets:
            path = ROOT / f"artifacts/raw/peruser_metrics/gloss/bm25_filtered/{ds}/{llm}/{ds}_test_{llm}.jsonl"
            row = load_metric_jsonl(label, ds, path, reviewer_filter=official_users.get(ds))
            if row:
                k10_path = ROOT / f"artifacts/raw/outputs/recent5_subset_eval/gloss_k10/{ds}/{llm}/{ds}_test_{llm}.jsonl"
                k10 = load_single_k_metric_jsonl(k10_path, 10, reviewer_filter=official_users.get(ds))
                if k10:
                    row["Recall@10"] = k10["Recall@10"]
                    row["NDCG@10"] = k10["NDCG@10"]
                else:
                    row["Recall@10"] = None
                    row["NDCG@10"] = None
                k20_path = ROOT / f"artifacts/raw/outputs/recent5_subset_eval/gloss_k20/{ds}/{llm}/{ds}_test_{llm}.jsonl"
                k20 = load_single_k_metric_jsonl(k20_path, 20, reviewer_filter=official_users.get(ds))
                if k20:
                    row["Recall@20"] = k20["Recall@20"]
                    row["NDCG@20"] = k20["NDCG@20"]
                else:
                    row["Recall@20"] = None
                    row["NDCG@20"] = None
                row["source_path"] = str(path.relative_to(ROOT))
                row["ranking_protocol"] = "candidate/beam"
                row["filter_seen"] = True
                rows.append(row)

    return rows


# ---------------------------------------------------------------------------
# Output formatters
# ---------------------------------------------------------------------------

def _fmt(v) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "N/A"
    return f"{v:.2f}"


def print_table(df_all: pd.DataFrame, datasets: list[str]) -> None:
    header = f"{'Model':<24} {'Dataset':<10} {'N':>6}  {'R@5':>6}  {'N@5':>6}  {'R@10':>6}  {'N@10':>6}  {'R@20':>6}  {'N@20':>6}"
    sep = "-" * len(header)
    print(f"\n{header}")
    print(sep)

    prev_model = None
    for model in MODEL_ORDER:
        for ds in datasets:
            sub = df_all[(df_all.model == model) & (df_all.dataset == ds)]
            if sub.empty:
                continue
            if model != prev_model and prev_model is not None:
                print()
            prev_model = model
            row = sub.iloc[0]
            n = int(row.get("num_users", 0) or 0)
            print(
                f"{model:<24} {ds:<10} {n:>6}  "
                f"{_fmt(row.get('Recall@5')):>6}  {_fmt(row.get('NDCG@5')):>6}  "
                f"{_fmt(row.get('Recall@10')):>6}  {_fmt(row.get('NDCG@10')):>6}  "
                f"{_fmt(row.get('Recall@20')):>6}  {_fmt(row.get('NDCG@20')):>6}"
            )

    print(sep)


def print_markdown(df_all: pd.DataFrame, datasets: list[str]) -> None:
    cols = ["R@5", "N@5", "R@10", "N@10"]
    header = "| Model | Dataset | N | " + " | ".join(cols) + " |"
    sep = "|:------|:--------|--:| " + " | ".join(["---:"] * len(cols)) + " |"
    print(f"\n{header}")
    print(sep)

    for model in MODEL_ORDER:
        for ds in datasets:
            sub = df_all[(df_all.model == model) & (df_all.dataset == ds)]
            if sub.empty:
                continue
            row = sub.iloc[0]
            n = int(row.get("num_users", 0) or 0)
            vals = " | ".join(
                _fmt(row.get(c)) for c in ["Recall@5", "NDCG@5", "Recall@10", "NDCG@10"]
            )
            print(f"| {model} | {ds} | {n:,} | {vals} |")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", nargs="+", choices=DS_ORDER, default=None,
                        help="Filter to specific dataset(s). Default: all.")
    parser.add_argument("--markdown", action="store_true",
                        help="Print Markdown table instead of plain-text table.")
    parser.add_argument("--no-save", action="store_true",
                        help="Skip saving the CSV.")
    args = parser.parse_args(argv)

    datasets = args.dataset or DS_ORDER
    official_users = {ds: official_reviewer_ids(ds) for ds in DS_ORDER}

    rows = build_rows(datasets, official_users)
    if not rows:
        print("[WARN] No results found. Run evaluations first.", file=sys.stderr)
        return

    df_all = pd.DataFrame(rows)

    if not args.no_save:
        out_path = ROOT / "artifacts/raw/outputs/eval_table.csv"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df_all.to_csv(out_path, index=False)
        print(f"Saved: {out_path}")

    if args.markdown:
        print_markdown(df_all, datasets)
    else:
        print_table(df_all, datasets)

    print("\nNotes:")
    print("  SASRec/BSARec/LIGER-dense: full-catalog ranking")
    print("  GLoSS/TIGER/LIGER-genret: candidate/beam ranking")
    print("  Missing rows: evaluation not yet run for that model/dataset")


if __name__ == "__main__":
    main()
