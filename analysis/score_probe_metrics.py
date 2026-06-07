#!/usr/bin/env python3
"""Compute +score probe metrics at @5/@10/@20.

The +score probe keeps the ID top-L candidate set fixed and re-scores only
those candidates with the validation-selected Direct-Linear search score.
This matches the existing id_topL_only_plus_search_score rows in
artifacts/raw/outputs/rrf_ablation_candidate_vs_rerank.csv.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.rrf_ablation import (  # noqa: E402
    add_rank_features,
    cache_paths,
    metrics_at_k_from_scores,
    normalize_candidate_search_sources,
    score_variant,
)

DATASETS = ["beauty", "sports", "toys", "ml1m", "steam"]
MODELS = ["SASRec", "BSARec"]
KS = [5, 10, 20]


def fixed_id_top_l(df: pd.DataFrame) -> pd.DataFrame:
    """Return the fixed ID candidate set used by +score."""
    # Steam caches are already capped at 25 candidates/user; other datasets
    # keep the ID top-50 rows. The base-rank filter is therefore sufficient.
    return df[df["base_rank"] <= 50].copy()


def run(score_csv: Path, datasets: list[str], models: list[str]) -> pd.DataFrame:
    source = pd.read_csv(score_csv)
    source = source[source["method"] == "id_topL_only_plus_search_score"]

    rows: list[dict] = []
    candidate_sources = normalize_candidate_search_sources(["recent5_linear_recency"])
    for dataset in datasets:
        for model in models:
            sub = source[(source["dataset"] == dataset) & (source["model"] == model)]
            if sub.empty:
                continue
            best_w = float(sub.iloc[0]["best_w"])

            _, test_path = cache_paths(dataset, model, candidate_sources)
            if not test_path.exists():
                continue

            df = pd.read_pickle(test_path)
            df = fixed_id_top_l(df)
            if "base_rrf" in df.columns:
                df = df.drop(columns=["base_rrf"])
            # Recompute Direct-Linear normalization inside the fixed ID set.
            df = add_rank_features(df, rank_score_mode="linear")
            scores = score_variant(df, "direct_rec5_sum", best_w)

            row: dict[str, object] = {
                "dataset": dataset,
                "model": model,
                "method": "id_topL_only_plus_search_score",
                "best_w": best_w,
                "test_users": int(df["reviewer_id"].nunique()),
                "test_rows": int(len(df)),
                "source_path": str(test_path.relative_to(ROOT)),
            }
            for k in KS:
                recall, ndcg = metrics_at_k_from_scores(df, scores, k)
                row[f"recall@{k}"] = recall
                row[f"ndcg@{k}"] = ndcg
                row[f"recall@{k}_pct"] = recall * 100.0
                row[f"ndcg@{k}_pct"] = ndcg * 100.0

            # Keep a direct reproducibility check against the existing @10 row.
            row["saved_recall@10"] = float(sub.iloc[0]["recall@10"])
            row["saved_ndcg@10"] = float(sub.iloc[0]["ndcg@10"])
            row["delta_saved_recall@10"] = row["recall@10"] - row["saved_recall@10"]
            row["delta_saved_ndcg@10"] = row["ndcg@10"] - row["saved_ndcg@10"]
            rows.append(row)

    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=DATASETS, choices=DATASETS)
    parser.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    parser.add_argument(
        "--score-csv",
        default=str(ROOT / "artifacts/raw/outputs/rrf_ablation_candidate_vs_rerank.csv"),
    )
    parser.add_argument(
        "--output",
        default=str(ROOT / "artifacts/raw/outputs/score_probe_metrics_k5_k10_k20.csv"),
    )
    args = parser.parse_args()

    df = run(Path(args.score_csv), args.datasets, args.models)
    if df.empty:
        raise SystemExit("No +score rows computed.")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Saved: {out}")

    show = df[
        [
            "dataset",
            "model",
            "test_users",
            "recall@5_pct",
            "ndcg@5_pct",
            "recall@10_pct",
            "ndcg@10_pct",
            "recall@20_pct",
            "ndcg@20_pct",
            "delta_saved_recall@10",
            "delta_saved_ndcg@10",
        ]
    ].copy()
    for col in [
        "recall@5_pct",
        "ndcg@5_pct",
        "recall@10_pct",
        "ndcg@10_pct",
        "recall@20_pct",
        "ndcg@20_pct",
    ]:
        show[col] = show[col].map(lambda x: f"{x:.2f}")
    print(show.to_string(index=False))


if __name__ == "__main__":
    main()
