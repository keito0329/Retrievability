#!/usr/bin/env python3
"""Ablation over RRF scoring variants using pre-built candidate caches.

Tests simpler formulas without re-running candidate generation.

Candidate caches are keyed by the candidate-generation policy.  The legacy
cache uses pos1 + recent5_rrf_recency search candidates.  For rec5-consistent
caches, build them with:
    --candidate-search-sources recent5_rrf_recency
For simple no-offset rank scores, use:
    --candidate-search-sources recent5_reciprocal_recency --rank-score-mode reciprocal
or the smoother depth-linear score:
    --candidate-search-sources recent5_reciprocal_recency --rank-score-mode linear

Variants:
  current   : base_score_norm + w * (pos1_rrf + recent5_rrf)   [current method]
  rec5_only : base_score_norm + w * recent5_rrf                 [drop pos1 signal]
  pos1_only : base_score_norm + w * pos1_rrf                    [only last item]
  base_rrf  : base_rrf        + w * (pos1_rrf + recent5_rrf)   [rank-based base]
  simplest  : base_rrf        + w * recent5_rrf                 [fully rank-based + rec5]
  search_only: pos1_rrf + recent5_rrf                           [BM25 only, no model]

Usage:
    python -m analysis.rrf_ablation
"""
from __future__ import annotations

import argparse
import logging
import re
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.learned_reranker_experiment import (
    ALL_SEARCH_RANKING_SOURCES,
    DEFAULT_CANDIDATE_SEARCH_SOURCES,
    candidate_search_source_label,
    normalize_candidate_search_sources,
)
from analysis.hybrid_candidate_experiment import DEFAULT_RRF_K
from analysis.search_gated_ranker import rrf_from_rank

logger = logging.getLogger(__name__)

CACHE_DIR = ROOT / "artifacts/raw/outputs/search_explainability/candidate_cache"

RRF_K = DEFAULT_RRF_K
W_GRID = [0.1, 0.2, 0.5, 1.0, 2.0, 3.0, 5.0]

CACHE_VERSION = "v2"
PROTOCOL = "official_validation"
BASE_DEPTH = 50
SEARCH_DEPTH = 80
POPULAR_DEPTH = 0
DEFAULT_MAX_CANDIDATES = 120
MAX_CANDIDATES_BY_DATASET = {"steam": 25}

CACHE_FIELD_LABELS_BY_DATASET = {
    "beauty": ("title", "title_brand"),
    "sports": ("title", "title_brand"),
    "toys": ("title", "title_brand"),
    "ml1m": ("title", "title_category"),
    "steam": ("title",),
}


def _safe_label(label: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", label)


def cache_filename(
    dataset: str,
    model: str,
    split_name: str,
    candidate_search_sources: Sequence[str],
) -> str:
    max_candidates = MAX_CANDIDATES_BY_DATASET.get(dataset, DEFAULT_MAX_CANDIDATES)
    field_label = "__".join(CACHE_FIELD_LABELS_BY_DATASET[dataset])
    source_suffix = ""
    candidate_search_sources = normalize_candidate_search_sources(candidate_search_sources)
    if candidate_search_sources != DEFAULT_CANDIDATE_SEARCH_SOURCES:
        source_label = _safe_label(candidate_search_source_label(candidate_search_sources))
        source_suffix = f"_cand{source_label}"
    return (
        f"{CACHE_VERSION}_{PROTOCOL}_{dataset}_{model}_{split_name}"
        f"_base{BASE_DEPTH}_search{SEARCH_DEPTH}_pop{POPULAR_DEPTH}"
        f"_max{max_candidates}_{field_label}{source_suffix}.pkl"
    )


def cache_paths(
    dataset: str,
    model: str,
    candidate_search_sources: Sequence[str],
) -> Tuple[Path, Path]:
    return (
        CACHE_DIR / cache_filename(dataset, model, "train_valid", candidate_search_sources),
        CACHE_DIR / cache_filename(dataset, model, "test", candidate_search_sources),
    )


def score_from_rank(rank: pd.Series, mode: str) -> pd.Series:
    if mode == "rrf60":
        return rrf_from_rank(rank, RRF_K)
    if mode == "reciprocal":
        return rrf_from_rank(rank, 0.0)
    if mode == "linear":
        values = (SEARCH_DEPTH - rank.astype("float32") + 1.0) / float(SEARCH_DEPTH)
        return values.clip(lower=0.0)
    raise ValueError(f"Unknown rank score mode: {mode}")


# ---------------------------------------------------------------------------
# Feature computation
# ---------------------------------------------------------------------------

def add_rank_features(df: pd.DataFrame, rank_score_mode: str) -> pd.DataFrame:
    df = df.copy()
    df["pos1_rrf"]    = score_from_rank(df["pos1_rank"], rank_score_mode)
    df["recent5_rrf"] = score_from_rank(df["recent5_rank"], rank_score_mode)
    df["base_rrf"]    = score_from_rank(df["base_rank"], rank_score_mode)
    # per-user max-normalize base_score_norm
    bsn = df["base_score_norm"].fillna(0.0)
    df["base_score_norm"] = bsn
    df["search_rrf_sum_raw"] = df["pos1_rrf"] + df["recent5_rrf"]
    df["search_norm_sum"] = per_user_max_norm(df, "search_rrf_sum_raw")
    df["search_norm_r5"] = per_user_max_norm(df, "recent5_rrf")
    df["search_norm_p1"] = per_user_max_norm(df, "pos1_rrf")
    if "recent_anchor_recency_rrf_sum" in df.columns:
        df["direct_recent_norm"] = per_user_max_norm(df, "recent_anchor_recency_rrf_sum")
    else:
        df["direct_recent_norm"] = 0.0
    return df


def per_user_max_norm(df: pd.DataFrame, col: str) -> np.ndarray:
    values = df[col].to_numpy(dtype="float32")
    user_max = df.groupby("reviewer_id")[col].transform("max").to_numpy(dtype="float32")
    user_max = np.where(user_max == 0, 1.0, user_max)
    return values / user_max


def score_variant(df: pd.DataFrame, variant: str, w: float) -> np.ndarray:
    """Return per-row scores for a given variant and weight w."""
    p1  = df["pos1_rrf"].to_numpy(dtype="float32")
    r5  = df["recent5_rrf"].to_numpy(dtype="float32")
    br  = df["base_rrf"].to_numpy(dtype="float32")
    bsn = df["base_score_norm"].to_numpy(dtype="float32")
    search_norm_sum = df["search_norm_sum"].to_numpy(dtype="float32")
    search_norm_r5 = df["search_norm_r5"].to_numpy(dtype="float32")
    search_norm_p1 = df["search_norm_p1"].to_numpy(dtype="float32")
    direct_recent = df["direct_recent_norm"].to_numpy(dtype="float32")

    if variant == "current":
        return bsn + w * search_norm_sum
    elif variant == "rec5_only":
        return bsn + w * search_norm_r5
    elif variant == "direct_rec5_sum":
        return bsn + w * direct_recent
    elif variant == "pos1_only":
        return bsn + w * search_norm_p1
    elif variant == "base_rrf+both":
        return br + w * (p1 + r5)
    elif variant == "simplest":
        return br + w * r5
    elif variant == "search_only":
        return p1 + r5
    else:
        raise ValueError(f"Unknown variant: {variant}")


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def recall_at_k(df: pd.DataFrame, score_col: str, k: int = 10) -> float:
    rank = df.groupby("reviewer_id")[score_col].rank(method="first", ascending=False)
    hit = (df["label"].to_numpy(dtype="float32") > 0) & (rank.to_numpy(dtype="float32") <= k)
    users = df["reviewer_id"].nunique()
    return float(hit.sum() / users) if users > 0 else 0.0


def ndcg_at_k(df: pd.DataFrame, score_col: str, k: int = 10) -> float:
    rank = df.groupby("reviewer_id")[score_col].rank(method="first", ascending=False)
    rank_values = rank.to_numpy(dtype="float32")
    label = df["label"].to_numpy(dtype="float32")
    gain = np.where((label > 0) & (rank_values <= k), 1.0 / np.log2(rank_values + 1.0), 0.0)
    users = df["reviewer_id"].nunique()
    return float(gain.sum() / users) if users > 0 else 0.0


def metrics_at_k_from_scores(df: pd.DataFrame, scores: np.ndarray, k: int = 10) -> Tuple[float, float]:
    rank = pd.Series(scores, index=df.index).groupby(df["reviewer_id"]).rank(
        method="first",
        ascending=False,
    )
    rank_values = rank.to_numpy(dtype="float32")
    label = df["label"].to_numpy(dtype="float32")
    hit = (label > 0) & (rank_values <= k)
    gain = np.where(hit, 1.0 / np.log2(rank_values + 1.0), 0.0)
    users = df["reviewer_id"].nunique()
    if users <= 0:
        return 0.0, 0.0
    return float(hit.sum() / users), float(gain.sum() / users)


def evaluate_variant(
    valid_df: pd.DataFrame,
    test_df: pd.DataFrame,
    variant: str,
    k: int = 10,
) -> Dict:
    if variant == "search_only":
        # No w to tune
        valid_scores = score_variant(valid_df, variant, w=1.0)
        valid_r10, valid_n10 = metrics_at_k_from_scores(valid_df, valid_scores, k)
        scores = score_variant(test_df, variant, w=1.0)
        r10, n10 = metrics_at_k_from_scores(test_df, scores, k)
        return {
            "variant": variant,
            "best_w": None,
            "valid_recall@10": valid_r10,
            "valid_ndcg@10": valid_n10,
            "recall@10": r10,
            "ndcg@10": n10,
        }

    best_w, best_ndcg = W_GRID[0], -1.0
    best_valid_recall = 0.0
    for w in W_GRID:
        scores = score_variant(valid_df, variant, w)
        vr, nd = metrics_at_k_from_scores(valid_df, scores, k)
        if nd > best_ndcg:
            best_ndcg, best_w = nd, w
            best_valid_recall = vr

    scores = score_variant(test_df, variant, best_w)
    r10, n10 = metrics_at_k_from_scores(test_df, scores, k)
    return {
        "variant": variant,
        "best_w": best_w,
        "valid_recall@10": best_valid_recall,
        "valid_ndcg@10": best_ndcg,
        "recall@10": r10,
        "ndcg@10": n10,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

VARIANTS = [
    "current",
    "rec5_only",
    "direct_rec5_sum",
    "pos1_only",
    "base_rrf+both",
    "simplest",
    "search_only",
]
VARIANT_LABELS = {
    "current":      "base_score_norm + w*(pos1+rec5)  [current]",
    "rec5_only":    "base_score_norm + w*rec5          [drop pos1]",
    "direct_rec5_sum":"base_score_norm + w*Σrecent5    [direct sum]",
    "pos1_only":    "base_score_norm + w*pos1          [only pos1]",
    "base_rrf+both":"base_rrf        + w*(pos1+rec5)  [rank-base]",
    "simplest":     "base_rrf        + w*rec5          [simplest]",
    "search_only":  "pos1_rrf + rec5_rrf               [BM25 only]",
}


def run_dataset_model(
    dataset: str,
    model: str,
    candidate_search_sources: Sequence[str],
    rank_score_mode: str,
    k: int = 10,
) -> List[Dict]:
    if dataset not in CACHE_FIELD_LABELS_BY_DATASET:
        logger.warning("No cache settings for dataset: %s", dataset)
        return []
    tv_path, test_path = cache_paths(dataset, model, candidate_search_sources)
    if not tv_path.exists() or not test_path.exists():
        logger.warning("Cache missing: %s / %s", tv_path.name, test_path.name)
        return []

    logger.info("Loading %s / %s …", dataset, model)
    tv   = pd.read_pickle(tv_path)
    test = pd.read_pickle(test_path)

    # Overwrite any existing base_rrf to avoid duplicate columns from older caches.
    for df in (tv, test):
        if "base_rrf" in df.columns:
            df.drop(columns=["base_rrf"], inplace=True)
    tv = add_rank_features(tv, rank_score_mode)
    test = add_rank_features(test, rank_score_mode)
    valid_df = tv[tv["split"] == "valid"].copy()

    # Base-only recall (no w search)
    base_scores = score_variant(test, "current", w=0.0)
    base_r10, _ = metrics_at_k_from_scores(test, base_scores, k)

    results = []
    for variant in VARIANTS:
        res = evaluate_variant(valid_df, test, variant, k)
        res["dataset"] = dataset
        res["model"] = model
        res["base_recall@10"] = base_r10
        res["delta@10"] = res["recall@10"] - base_r10
        results.append(res)
        logger.info("  %-14s w=%-4s recall@10=%.4f (Δ%+.4f)",
                    variant, str(res["best_w"]), res["recall@10"], res["delta@10"])
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+",
                        default=["beauty", "sports", "toys", "ml1m", "steam"])
    parser.add_argument("--models", nargs="+", default=["SASRec", "BSARec"])
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--output", default="artifacts/raw/outputs/rrf_ablation.csv")
    parser.add_argument(
        "--candidate-search-sources",
        dest="candidate_search_sources",
        nargs="+",
        choices=list(ALL_SEARCH_RANKING_SOURCES),
        default=list(DEFAULT_CANDIDATE_SEARCH_SOURCES),
        help=(
            "Candidate-generation search sources used by the cache. "
            "Use recent5_reciprocal_recency for the simple no-offset rec5 method."
        ),
    )
    parser.add_argument(
        "--rank-score-mode",
        choices=["rrf60", "reciprocal", "linear"],
        default="rrf60",
        help="Convert ranks with legacy 1/(60+rank), simple 1/rank, or depth-linear rank score.",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args.candidate_search_sources = normalize_candidate_search_sources(
        args.candidate_search_sources
    )

    all_rows = []
    for ds in args.datasets:
        for model in args.models:
            all_rows.extend(
                run_dataset_model(
                    ds,
                    model,
                    args.candidate_search_sources,
                    args.rank_score_mode,
                    args.k,
                )
            )

    df_all = pd.DataFrame(all_rows)
    if df_all.empty:
        logger.error("No results. Check that matching candidate caches exist.")
        sys.exit(1)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    df_all.to_csv(out, index=False)
    logger.info("Saved: %s", out)

    # ---- Print table ----
    DATASETS = args.datasets
    DS_ABBR = {"beauty": "Beauty", "sports": "Sports", "toys": "Toys",
               "ml1m": "ML-1M", "steam": "Steam"}

    for model in args.models:
        sub = df_all[df_all["model"] == model]
        print(f"\n{'='*80}")
        print(f"  Recall@10 — {model}")
        print(f"{'='*80}")
        hdr = f"  {'Variant':<34}" + "".join(f"{DS_ABBR.get(d,d):>9}" for d in DATASETS)
        print(hdr); print("  " + "-" * (len(hdr) - 2))
        for v in VARIANTS:
            row_s = f"  {VARIANT_LABELS[v]:<34}"
            for ds in DATASETS:
                r = sub[(sub["variant"] == v) & (sub["dataset"] == ds)]
                row_s += f"{'':>1}{r.iloc[0]['recall@10']*100:>6.2f}%  " if not r.empty else "      -   "
            print(row_s)

        print(f"\n  Δ vs base_score_norm (w=0)")
        print("  " + "-" * (len(hdr) - 2))
        for v in VARIANTS:
            row_s = f"  {VARIANT_LABELS[v]:<34}"
            for ds in DATASETS:
                r = sub[(sub["variant"] == v) & (sub["dataset"] == ds)]
                if r.empty:
                    row_s += "      -   "
                else:
                    d = r.iloc[0]["delta@10"]
                    row_s += f"  {d*100:>+5.2f}pp  "
            print(row_s)
