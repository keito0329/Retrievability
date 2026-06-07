#!/usr/bin/env python3
"""Hybrid candidate experiments for search vs ID-based recommenders.

This script evaluates deployable combinations of ID-rec model predictions and
BM25 anchor-search candidates. Unlike oracle(pos1-5), all search sources are
chosen from the observed history only.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.cache import load_bm25_cache
from analysis.config import SearchExplainabilityConfig
from analysis.loader import load_user_sequences_idrec

logger = logging.getLogger(__name__)


Prediction = Dict[str, object]
DEFAULT_MISSING_RANK = 1000
DEFAULT_RRF_K = 60.0

SEARCH_SOURCE_POS1 = "pos1"
SEARCH_SOURCE_RECENT5_RRF_RECENCY = "recent5_rrf_recency"
SEARCH_SOURCE_RECENT5_RECIPROCAL_RECENCY = "recent5_reciprocal_recency"
SEARCH_SOURCE_RECENT5_LINEAR_RECENCY = "recent5_linear_recency"
SEARCH_SOURCE_RECENT5_CONCAT = "recent5_concat"


def dedupe(items: Iterable[str]) -> List[str]:
    seen: Set[str] = set()
    out: List[str] = []
    for item in items:
        if not item or item in seen:
            continue
        seen.add(item)
        out.append(item)
    return out


def normalize_neighbors(raw: Dict[str, Sequence[str]]) -> Dict[str, List[str]]:
    return {asin: list(neighbor_list) for asin, neighbor_list in raw.items()}


def load_predictions(
    model: str,
    dataset: str,
    cfg: SearchExplainabilityConfig,
    base_depth: int,
    pred_path: Optional[Path] = None,
) -> Dict[str, Prediction]:
    path = pred_path or cfg.model_pred_path(model, dataset)
    if path is None or not path.exists():
        raise FileNotFoundError(f"Prediction file not found for {model}/{dataset}: {path}")

    preds: Dict[str, Prediction] = {}
    with path.open() as f:
        for line in f:
            row = json.loads(line)
            reviewer_id = str(row["reviewer_id"])
            pred_asins = [str(a) for a in (row.get("pred_asins") or []) if a]
            raw_scores = row.get("pred_scores") or []
            pred_scores = [float(s) for s in raw_scores[:len(pred_asins)]]
            preds[reviewer_id] = {
                "target_asin": str(row.get("answer_asin", "")),
                "base_ranking": dedupe(pred_asins)[:base_depth],
                "base_scores": pred_scores[:base_depth],
            }
    return preds


def anchor_asins(history: Sequence[str], source: str) -> List[Tuple[str, float]]:
    """Return [(anchor_asin, recency_weight)] from newest to oldest."""
    if not history:
        return []
    if source == SEARCH_SOURCE_POS1:
        return [(history[-1], 1.0)]

    if source.startswith("recent"):
        window = int(source.replace("recent", "").split("_", 1)[0])
        anchors = list(reversed(history[-window:]))
    elif source.startswith("history"):
        anchors = list(reversed(history))
    else:
        raise ValueError(f"Unknown search source: {source}")

    weighted = []
    for idx, asin in enumerate(anchors, start=1):
        weight = 1.0 / idx
        weighted.append((asin, weight))
    return weighted


def filtered_neighbors(
    anchor: str,
    neighbors: Dict[str, List[str]],
    seen_items: Set[str],
    depth: int,
) -> List[str]:
    out = []
    for asin in neighbors.get(anchor, []):
        if asin in seen_items:
            continue
        out.append(asin)
        if len(out) >= depth:
            break
    return out


def build_search_ranking(
    history: Sequence[str],
    neighbors: Dict[str, List[str]],
    source: str,
    depth: int,
    rrf_k: float = DEFAULT_RRF_K,
) -> List[str]:
    """Build a non-oracle BM25 search ranking from fixed history anchors."""
    seen_items = set(history)
    anchors = anchor_asins(history, source)
    if not anchors:
        return []

    if source.endswith("_concat") or source == SEARCH_SOURCE_POS1 or source == "history_concat":
        ranked: List[str] = []
        for anchor, _ in anchors:
            ranked.extend(filtered_neighbors(anchor, neighbors, seen_items, depth))
        return dedupe(ranked)

    if source.endswith("_rrf_equal") or source.endswith("_rrf_recency"):
        use_recency = source.endswith("_rrf_recency")
        scores: Dict[str, float] = defaultdict(float)
        first_rank: Dict[str, int] = {}
        for anchor_idx, (anchor, recency_weight) in enumerate(anchors, start=1):
            weight = recency_weight if use_recency else 1.0
            for rank, asin in enumerate(
                filtered_neighbors(anchor, neighbors, seen_items, depth),
                start=1,
            ):
                scores[asin] += weight / (rrf_k + rank)
                first_rank.setdefault(asin, anchor_idx * 100000 + rank)
        return [
            asin for asin, _ in sorted(
                scores.items(),
                key=lambda kv: (-kv[1], first_rank.get(kv[0], 10**12), kv[0]),
            )
        ]

    if source.endswith("_reciprocal_recency"):
        scores: Dict[str, float] = defaultdict(float)
        first_rank: Dict[str, int] = {}
        for anchor_idx, (anchor, recency_weight) in enumerate(anchors, start=1):
            for rank, asin in enumerate(
                filtered_neighbors(anchor, neighbors, seen_items, depth),
                start=1,
            ):
                scores[asin] += recency_weight / rank
                first_rank.setdefault(asin, anchor_idx * 100000 + rank)
        return [
            asin for asin, _ in sorted(
                scores.items(),
                key=lambda kv: (-kv[1], first_rank.get(kv[0], 10**12), kv[0]),
            )
        ]

    if source.endswith("_linear_recency"):
        scores: Dict[str, float] = defaultdict(float)
        first_rank: Dict[str, int] = {}
        denom = float(max(depth, 1))
        for anchor_idx, (anchor, recency_weight) in enumerate(anchors, start=1):
            for rank, asin in enumerate(
                filtered_neighbors(anchor, neighbors, seen_items, depth),
                start=1,
            ):
                scores[asin] += recency_weight * ((denom - rank + 1.0) / denom)
                first_rank.setdefault(asin, anchor_idx * 100000 + rank)
        return [
            asin for asin, _ in sorted(
                scores.items(),
                key=lambda kv: (-kv[1], first_rank.get(kv[0], 10**12), kv[0]),
            )
        ]

    raise ValueError(f"Unknown search source: {source}")


def rrf_fuse(
    base: Sequence[str],
    search: Sequence[str],
    search_weight: float,
    rrf_k: float = DEFAULT_RRF_K,
) -> List[str]:
    base_rank = {asin: idx for idx, asin in enumerate(base, start=1)}
    search_rank = {asin: idx for idx, asin in enumerate(search, start=1)}
    candidates = set(base_rank) | set(search_rank)
    scored = []
    for asin in candidates:
        score = 0.0
        if asin in base_rank:
            score += 1.0 / (rrf_k + base_rank[asin])
        if asin in search_rank:
            score += search_weight / (rrf_k + search_rank[asin])
        scored.append((
            asin,
            score,
            base_rank.get(asin, 10**9),
            search_rank.get(asin, 10**9),
        ))
    scored.sort(key=lambda row: (-row[1], row[2], row[3], row[0]))
    return [asin for asin, _, _, _ in scored]


def interleave(first: Sequence[str], second: Sequence[str]) -> List[str]:
    out = []
    max_len = max(len(first), len(second))
    for idx in range(max_len):
        if idx < len(first):
            out.append(first[idx])
        if idx < len(second):
            out.append(second[idx])
    return dedupe(out)


def combine_rankings(policy: str, base: Sequence[str], search: Sequence[str]) -> List[str]:
    if policy == "base_only":
        return list(base)
    if policy == "search_only":
        return list(search)
    if policy == "interleave_base_first":
        return interleave(base, search)
    if policy == "interleave_search_first":
        return interleave(search, base)
    if policy.startswith("base") and "_search_fill" in policy:
        keep = int(policy.replace("base", "").split("_", 1)[0])
        return dedupe(list(base[:keep]) + list(search) + list(base[keep:]))
    if policy.startswith("search") and "_base_fill" in policy:
        keep = int(policy.replace("search", "").split("_", 1)[0])
        return dedupe(list(search[:keep]) + list(base) + list(search[keep:]))
    if policy.startswith("rrf_w"):
        weight = float(policy.replace("rrf_w", ""))
        return rrf_fuse(base, search, search_weight=weight)
    raise ValueError(f"Unknown hybrid policy: {policy}")


def hit_at_k(ranking: Sequence[str], target: str, k: int) -> float:
    return 1.0 if target and target in ranking[:k] else 0.0


def ndcg_at_k(ranking: Sequence[str], target: str, k: int) -> float:
    if not target:
        return 0.0
    for idx, asin in enumerate(ranking[:k], start=1):
        if asin == target:
            return 1.0 / math.log2(idx + 1)
    return 0.0


def mrr_at_k(ranking: Sequence[str], target: str, k: int) -> float:
    if not target:
        return 0.0
    for idx, asin in enumerate(ranking[:k], start=1):
        if asin == target:
            return 1.0 / idx
    return 0.0


def evaluate_policy(
    examples: Sequence[dict],
    policy: str,
    k: int,
    selected_for_hybrid: Optional[Set[str]] = None,
) -> dict:
    hits = []
    ndcgs = []
    mrrs = []
    base_hits = []
    search_hits = []
    union_topk_hits = []
    candidate_oracle_hits = []
    routed = 0

    for ex in examples:
        reviewer_id = ex["reviewer_id"]
        base = ex["base_ranking"]
        search = ex["search_ranking"]
        target = ex["target_asin"]
        if selected_for_hybrid is None or reviewer_id in selected_for_hybrid:
            ranking = combine_rankings(policy, base, search)
            routed += 1
        else:
            ranking = list(base)
        hits.append(hit_at_k(ranking, target, k))
        ndcgs.append(ndcg_at_k(ranking, target, k))
        mrrs.append(mrr_at_k(ranking, target, k))
        base_hits.append(hit_at_k(base, target, k))
        search_hits.append(hit_at_k(search, target, k))
        union_topk_hits.append(hit_at_k(list(base[:k]) + list(search[:k]), target, k * 2))
        candidate_oracle_hits.append(
            hit_at_k(list(base) + list(search), target, len(base) + len(search))
        )

    n_users = len(examples)
    return {
        "n_users": n_users,
        "routed_frac": routed / n_users if n_users else 0.0,
        f"recall@{k}": float(np.mean(hits)) if hits else 0.0,
        f"ndcg@{k}": float(np.mean(ndcgs)) if ndcgs else 0.0,
        f"mrr@{k}": float(np.mean(mrrs)) if mrrs else 0.0,
        f"base_recall@{k}": float(np.mean(base_hits)) if base_hits else 0.0,
        f"search_recall@{k}": float(np.mean(search_hits)) if search_hits else 0.0,
        f"union_topk_oracle_recall@{k}": float(np.mean(union_topk_hits)) if union_topk_hits else 0.0,
        "candidate_oracle_recall": float(np.mean(candidate_oracle_hits)) if candidate_oracle_hits else 0.0,
    }


def policies() -> List[str]:
    out = ["base_only", "search_only"]
    out += [f"base{keep}_search_fill" for keep in (1, 2, 3, 4)]
    out += [f"search{keep}_base_fill" for keep in (1, 2, 3, 4)]
    out += ["interleave_base_first", "interleave_search_first"]
    out += [f"rrf_w{weight}" for weight in (0.25, 0.5, 1.0, 2.0, 4.0)]
    return out


def load_router_scores(
    dataset: str,
    cfg: SearchExplainabilityConfig,
    router_model: str,
    k: int,
) -> pd.DataFrame:
    path = cfg.output_dir(dataset) / "router_scores.csv"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    label = f"label_search_easy_pos1@{k}"
    return df[(df["label"] == label) & (df["router_model"] == router_model)].copy()


def select_top_fraction(scores: pd.DataFrame, fraction: float) -> Set[str]:
    if scores.empty or fraction <= 0:
        return set()
    n_select = max(1, int(math.ceil(len(scores) * fraction)))
    ranked = scores.sort_values("score", ascending=False).head(n_select)
    return set(ranked["reviewer_id"].astype(str))


def build_examples(
    dataset: str,
    model: str,
    cfg: SearchExplainabilityConfig,
    neighbors: Dict[str, List[str]],
    source: str,
    search_depth: int,
    base_depth: int,
) -> List[dict]:
    seqs = {seq["reviewer_id"]: seq for seq in load_user_sequences_idrec(dataset, cfg)}
    preds = load_predictions(model, dataset, cfg, base_depth=base_depth)

    examples = []
    mismatch = 0
    for reviewer_id, seq in seqs.items():
        pred = preds.get(reviewer_id)
        if pred is None:
            continue
        target = str(seq["target_asin"])
        if pred.get("target_asin") and pred["target_asin"] != target:
            mismatch += 1
            target = str(pred["target_asin"])
        history = [str(a) for a in seq.get("history_asins", []) if a]
        examples.append({
            "reviewer_id": str(reviewer_id),
            "target_asin": target,
            "base_ranking": pred["base_ranking"],
            "search_ranking": build_search_ranking(
                history=history,
                neighbors=neighbors,
                source=source,
                depth=search_depth,
            ),
        })
    if mismatch:
        logger.warning("%s/%s has %d target mismatches between sequence and prediction files",
                       dataset, model, mismatch)
    return examples


def evaluate_dataset(
    dataset: str,
    cfg: SearchExplainabilityConfig,
    models: Sequence[str],
    sources: Sequence[str],
    search_depths: Sequence[int],
    base_depth: int,
    k: int,
    router_model: str,
    router_fractions: Sequence[float],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    logger.info("Loading BM25 cache for %s", dataset)
    neighbors = normalize_neighbors(load_bm25_cache(dataset, cfg))
    rows = []
    gated_rows = []
    router_scores = load_router_scores(dataset, cfg, router_model=router_model, k=k)

    for model in models:
        for source in sources:
            for search_depth in search_depths:
                logger.info("Evaluating %s/%s source=%s depth=%d",
                            dataset, model, source, search_depth)
                examples = build_examples(
                    dataset=dataset,
                    model=model,
                    cfg=cfg,
                    neighbors=neighbors,
                    source=source,
                    search_depth=search_depth,
                    base_depth=base_depth,
                )
                base_all_metrics = evaluate_policy(examples, policy="base_only", k=k)
                for policy in policies():
                    metrics = evaluate_policy(examples, policy=policy, k=k)
                    row = {
                        "dataset": dataset,
                        "model": model,
                        "search_source": source,
                        "search_depth": search_depth,
                        "base_depth": base_depth,
                        "policy": policy,
                        "scope": "all_users",
                        "router_model": "",
                        "router_fraction": 0.0,
                    }
                    row.update(metrics)
                    row[f"delta_recall@{k}"] = row[f"recall@{k}"] - row[f"base_recall@{k}"]
                    row[f"delta_ndcg@{k}"] = row[f"ndcg@{k}"] - base_all_metrics[f"ndcg@{k}"]
                    rows.append(row)

                if not router_scores.empty:
                    score_ids = set(router_scores["reviewer_id"].astype(str))
                    scored_examples = [ex for ex in examples if ex["reviewer_id"] in score_ids]
                    if scored_examples:
                        base_metrics = evaluate_policy(scored_examples, policy="base_only", k=k)
                        for fraction in router_fractions:
                            selected = select_top_fraction(router_scores, fraction)
                            for policy in policies():
                                if policy in {"base_only", "search_only"}:
                                    continue
                                metrics = evaluate_policy(
                                    scored_examples,
                                    policy=policy,
                                    k=k,
                                    selected_for_hybrid=selected,
                                )
                                row = {
                                    "dataset": dataset,
                                    "model": model,
                                    "search_source": source,
                                    "search_depth": search_depth,
                                    "base_depth": base_depth,
                                    "policy": policy,
                                    "scope": "router_test",
                                    "router_model": router_model,
                                    "router_fraction": fraction,
                                }
                                row.update(metrics)
                                row[f"delta_recall@{k}"] = (
                                    row[f"recall@{k}"] - base_metrics[f"recall@{k}"]
                                )
                                row[f"delta_ndcg@{k}"] = (
                                    row[f"ndcg@{k}"] - base_metrics[f"ndcg@{k}"]
                                )
                                gated_rows.append(row)

    return pd.DataFrame(rows), pd.DataFrame(gated_rows)


def best_rows(df: pd.DataFrame, k: int, group_cols: Sequence[str]) -> pd.DataFrame:
    if df.empty:
        return df
    sort_cols = [f"delta_recall@{k}", f"delta_ndcg@{k}", f"recall@{k}"]
    idx = df.sort_values(sort_cols, ascending=False).groupby(list(group_cols)).head(1).index
    return df.loc[idx].sort_values(list(group_cols)).reset_index(drop=True)


def format_markdown_table(df: pd.DataFrame, floatfmt: str = ".4f") -> str:
    if df.empty:
        return ""
    headers = list(df.columns)
    rows = []
    for row in df.itertuples(index=False):
        values = []
        for val in row:
            if isinstance(val, float):
                values.append(format(val, floatfmt))
            else:
                values.append(str(val))
        rows.append(values)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for values in rows:
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def write_report(
    full_df: pd.DataFrame,
    gated_df: pd.DataFrame,
    out_path: Path,
    k: int,
) -> None:
    lines = [
        "# Hybrid Candidate Accuracy Experiments",
        "",
        "This report evaluates deployable BM25 anchor-search candidates mixed with ID-rec predictions.",
        "Search sources are fixed from observed history only; no target-aware oracle is used.",
        "",
        "## Best all-user policies",
        "",
    ]

    best_full = best_rows(full_df, k, ["dataset", "model"])
    if not best_full.empty:
        cols = [
            "dataset", "model", "search_source", "search_depth", "policy",
            f"recall@{k}", f"base_recall@{k}", f"delta_recall@{k}",
            f"ndcg@{k}", f"delta_ndcg@{k}", "candidate_oracle_recall",
        ]
        lines.append(format_markdown_table(best_full[cols]))
    else:
        lines.append("_No all-user results._")

    lines.extend(["", "## Best router-gated policies", ""])
    best_gated = best_rows(gated_df, k, ["dataset", "model"])
    if not best_gated.empty:
        cols = [
            "dataset", "model", "search_source", "search_depth", "policy",
            "router_fraction", f"recall@{k}", f"base_recall@{k}",
            f"delta_recall@{k}", f"ndcg@{k}", f"delta_ndcg@{k}",
            "candidate_oracle_recall",
        ]
        lines.append(format_markdown_table(best_gated[cols]))
    else:
        lines.append("_No router-gated results. Run `analysis.router_features` first._")

    lines.extend([
        "",
        "## Interpretation",
        "",
        "- If `candidate_oracle_recall` is substantially above both base and search recall, a learned reranker has room to improve beyond fixed fusion.",
        "- Positive router-gated deltas indicate that history-only routing can reduce the damage from search candidates on search-hard cases.",
        "- Strong base models should generally use search as candidate augmentation or reranking evidence, not as a hard replacement.",
        "",
    ])
    out_path.write_text("\n".join(lines) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/search_explainability.yaml")
    parser.add_argument("--datasets", nargs="+", default=None)
    parser.add_argument("--models", nargs="+", default=["SASRec", "BSARec"])
    parser.add_argument(
        "--search_sources",
        nargs="+",
        default=[
            "pos1",
            "recent5_concat",
            "recent5_rrf_equal",
            "recent5_rrf_recency",
            "history_concat",
        ],
    )
    parser.add_argument("--search_depths", nargs="+", type=int, default=[20, 50])
    parser.add_argument("--base_depth", type=int, default=20)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--router_model", default="random_forest_balanced")
    parser.add_argument(
        "--router_fractions",
        nargs="+",
        type=float,
        default=[0.05, 0.10, 0.20, 0.30, 0.50],
    )
    parser.add_argument("--log_level", default="INFO")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper()),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    cfg = SearchExplainabilityConfig(args.config)
    datasets = args.datasets or cfg.dataset_names()

    all_full = []
    all_gated = []
    for dataset in datasets:
        full_df, gated_df = evaluate_dataset(
            dataset=dataset,
            cfg=cfg,
            models=args.models,
            sources=args.search_sources,
            search_depths=args.search_depths,
            base_depth=args.base_depth,
            k=args.k,
            router_model=args.router_model,
            router_fractions=args.router_fractions,
        )
        out_dir = cfg.output_dir(dataset)
        out_dir.mkdir(parents=True, exist_ok=True)
        full_path = out_dir / "hybrid_candidate_eval.csv"
        gated_path = out_dir / "hybrid_router_gated_eval.csv"
        full_df.to_csv(full_path, index=False)
        gated_df.to_csv(gated_path, index=False)
        logger.info("Wrote %s", full_path)
        logger.info("Wrote %s", gated_path)
        all_full.append(full_df)
        all_gated.append(gated_df)

    summary_dir = cfg.output_dir() / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    full_all = pd.concat(all_full, ignore_index=True) if all_full else pd.DataFrame()
    gated_all = pd.concat(all_gated, ignore_index=True) if all_gated else pd.DataFrame()
    full_all.to_csv(summary_dir / "hybrid_candidate_eval_all.csv", index=False)
    gated_all.to_csv(summary_dir / "hybrid_router_gated_eval_all.csv", index=False)
    write_report(
        full_df=full_all,
        gated_df=gated_all,
        out_path=summary_dir / "hybrid_candidate_report.md",
        k=args.k,
    )
    logger.info("Wrote hybrid candidate summaries to %s", summary_dir)


if __name__ == "__main__":
    main()
