#!/usr/bin/env python3
"""Learned candidate reranking for ID-rec + anchor-search candidates.

This is an exploratory user-split experiment. It trains a reranker on held-out
users from the available test-target prediction files, then reports on disjoint
held-out users. For a paper-final number, the same code path should be trained
on validation interactions and evaluated once on the official test target.
"""
from __future__ import annotations

import argparse
import logging
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.cache import load_bm25_cache
from analysis.config import SearchExplainabilityConfig
from analysis.hybrid_candidate_experiment import (
    DEFAULT_MISSING_RANK,
    DEFAULT_RRF_K,
    SEARCH_SOURCE_POS1,
    SEARCH_SOURCE_RECENT5_CONCAT,
    SEARCH_SOURCE_RECENT5_LINEAR_RECENCY,
    SEARCH_SOURCE_RECENT5_RECIPROCAL_RECENCY,
    SEARCH_SOURCE_RECENT5_RRF_RECENCY,
    build_search_ranking,
    dedupe,
    load_predictions,
    ndcg_at_k,
)
from analysis.loader import load_item_metadata, load_user_sequences_idrec

logger = logging.getLogger(__name__)

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in",
    "into", "is", "it", "its", "of", "on", "or", "the", "to", "with",
    "without", "new", "pack", "set", "pcs", "piece", "pieces", "oz", "ml",
    "inch", "size", "black", "white",
}
MISSING_RANK = DEFAULT_MISSING_RANK
RRF_K = DEFAULT_RRF_K
TITLE_FIELD_LABEL = "title"

CANDIDATE_SEARCH_SOURCE_TO_RANKING_KEY = {
    SEARCH_SOURCE_POS1: "pos1",
    SEARCH_SOURCE_RECENT5_RRF_RECENCY: "recent_rrf",
    SEARCH_SOURCE_RECENT5_RECIPROCAL_RECENCY: "recent_reciprocal",
    SEARCH_SOURCE_RECENT5_LINEAR_RECENCY: "recent_linear",
    SEARCH_SOURCE_RECENT5_CONCAT: "recent_concat",
}
DEFAULT_CANDIDATE_SEARCH_SOURCES = (
    SEARCH_SOURCE_POS1,
    SEARCH_SOURCE_RECENT5_RRF_RECENCY,
)
RECENT5_LEGACY_CANDIDATE_SEARCH_SOURCES = (
    SEARCH_SOURCE_RECENT5_RRF_RECENCY,
)
RECENT5_ONLY_CANDIDATE_SEARCH_SOURCES = (
    SEARCH_SOURCE_RECENT5_LINEAR_RECENCY,
)
ALL_SEARCH_RANKING_SOURCES = tuple(CANDIDATE_SEARCH_SOURCE_TO_RANKING_KEY)

HISTORY_ROUTER_FEATURES = [
    "history_len",
    "history_len_log",
    "recent5_leaf_top_share",
    "recent5_brand_top_share",
    "recent5_leaf_entropy",
    "recent5_brand_entropy",
    "recent5_last_to_prev_title_jaccard_mean",
    "recent5_last_to_prev_title_jaccard_max",
    "recent5_adjacent_bm25_link_rate@20",
]


def title_tokens(text: object) -> Set[str]:
    tokens = re.findall(r"[a-z0-9]+", str(text).lower())
    return {t for t in tokens if len(t) > 1 and t not in STOPWORDS}


def jaccard(a: Set[str], b: Set[str]) -> float:
    if not a and not b:
        return 0.0
    return len(a & b) / len(a | b)


def safe_mean(values: Iterable[float]) -> float:
    vals = [float(v) for v in values if v is not None and not math.isnan(float(v))]
    return float(np.mean(vals)) if vals else 0.0


def safe_max(values: Iterable[float]) -> float:
    vals = [float(v) for v in values if v is not None and not math.isnan(float(v))]
    return float(np.max(vals)) if vals else 0.0


def top_share(values: Sequence[str]) -> float:
    vals = [v for v in values if v]
    if not vals:
        return 0.0
    return max(Counter(vals).values()) / len(vals)


def entropy(values: Sequence[str]) -> float:
    vals = [v for v in values if v]
    if not vals:
        return 0.0
    counts = np.array(list(Counter(vals).values()), dtype=float)
    probs = counts / counts.sum()
    return float(-(probs * np.log(probs)).sum())


def category_leaf(category: object) -> str:
    parts = [p.strip() for p in str(category or "").split(">") if p.strip()]
    return parts[-1] if parts else ""


def category_depth(category: object) -> int:
    return len([p for p in str(category or "").split(">") if p.strip()])


class MetadataView:
    def __init__(self, metadata: pd.DataFrame) -> None:
        self.title = metadata["title"].fillna("").astype(str).to_dict()
        self.brand = (
            metadata["brand"].fillna("").astype(str).to_dict()
            if "brand" in metadata.columns else {}
        )
        self.category = (
            metadata["category"].fillna("").astype(str).to_dict()
            if "category" in metadata.columns else {}
        )
        self.leaf = {asin: category_leaf(cat) for asin, cat in self.category.items()}
        self.depth = {asin: category_depth(cat) for asin, cat in self.category.items()}
        self.tokens = {asin: title_tokens(title) for asin, title in self.title.items()}

    def item_brand(self, asin: str) -> str:
        return self.brand.get(asin, "")

    def item_leaf(self, asin: str) -> str:
        return self.leaf.get(asin, "")

    def item_depth(self, asin: str) -> int:
        return self.depth.get(asin, 0)

    def item_tokens(self, asin: str) -> Set[str]:
        return self.tokens.get(asin, set())


def normalize_neighbors(raw: Dict[str, Sequence[str]]) -> Dict[str, List[str]]:
    return {asin: list(neighbor_list) for asin, neighbor_list in raw.items()}


def field_set_label(fields: Sequence[str]) -> str:
    return "_".join(fields)


def parse_field_set(spec: str) -> List[str]:
    return [field for field in re.split(r"[+,]", spec.strip()) if field]


def normalize_candidate_search_sources(sources: Sequence[str] | None) -> Tuple[str, ...]:
    if not sources:
        return DEFAULT_CANDIDATE_SEARCH_SOURCES
    normalized = tuple(str(source).strip() for source in sources if str(source).strip())
    invalid = [source for source in normalized if source not in CANDIDATE_SEARCH_SOURCE_TO_RANKING_KEY]
    if invalid:
        valid = ", ".join(ALL_SEARCH_RANKING_SOURCES)
        raise ValueError(f"Unknown candidate search source(s): {invalid}. Valid sources: {valid}")
    return normalized or DEFAULT_CANDIDATE_SEARCH_SOURCES


def candidate_search_source_label(sources: Sequence[str]) -> str:
    return "__".join(normalize_candidate_search_sources(sources))


def primary_recent_ranking_key(candidate_search_sources: Sequence[str]) -> str:
    sources = normalize_candidate_search_sources(candidate_search_sources)
    if (
        SEARCH_SOURCE_RECENT5_LINEAR_RECENCY in sources
        and SEARCH_SOURCE_RECENT5_RRF_RECENCY not in sources
    ):
        return "recent_linear"
    if (
        SEARCH_SOURCE_RECENT5_RECIPROCAL_RECENCY in sources
        and SEARCH_SOURCE_RECENT5_RRF_RECENCY not in sources
    ):
        return "recent_reciprocal"
    return "recent_rrf"


def build_field_text(row: dict, fields: Sequence[str]) -> str:
    prefixes = {
        "title": "Title: ",
        "category": "Category: ",
        "description": "Description: ",
        "brand": "Brand: ",
    }
    parts = []
    for field in fields:
        value = row.get(field, "")
        if value is not None and str(value).strip():
            parts.append(prefixes.get(field, f"{field}: ") + str(value))
    return ", ".join(parts)


def load_or_build_field_neighbors(
    dataset: str,
    cfg: SearchExplainabilityConfig,
    fields: Sequence[str],
) -> Dict[str, List[str]]:
    """Load or build item-to-item BM25 cache for a metadata field set."""
    if list(fields) == ["title"]:
        return normalize_neighbors(load_bm25_cache(dataset, cfg))

    import bm25s

    label = field_set_label(fields)
    cache_path = cfg.cache_dir(dataset) / f"bm25_{label}" / f"item_top{cfg.top_m}.parquet"
    if cache_path.exists():
        df = pd.read_parquet(cache_path)
        return {
            asin: list(neighbor_list)
            for asin, neighbor_list in zip(df["anchor_asin"], df["neighbors"])
        }

    logger.info("Building BM25 field cache for %s/%s", dataset, label)
    metadata = load_item_metadata(dataset, cfg).reset_index()
    corpus_asins = metadata["asin"].astype(str).tolist()
    corpus_texts = [
        build_field_text(row, fields)
        for row in metadata.to_dict(orient="records")
    ]
    tokens = bm25s.tokenize(corpus_texts, stopwords="en", show_progress=False)
    retriever = bm25s.BM25()
    retriever.index(tokens)
    asin_arr = np.array(corpus_asins)
    rows = []
    batch_size = 512
    for start in range(0, len(corpus_texts), batch_size):
        end = min(start + batch_size, len(corpus_texts))
        q_tokens = bm25s.tokenize(corpus_texts[start:end], stopwords="en", show_progress=False)
        res, _ = retriever.retrieve(q_tokens, k=min(cfg.top_m + 1, len(corpus_texts)), show_progress=False)
        for i, anchor_asin in enumerate(corpus_asins[start:end]):
            neighbors = [
                str(asin_arr[idx]) for idx in res[i].tolist()
                if str(asin_arr[idx]) != str(anchor_asin)
            ][:cfg.top_m]
            rows.append({"anchor_asin": anchor_asin, "neighbors": neighbors})
        logger.info("  field cache %s: %d/%d items", label, end, len(corpus_texts))

    df = pd.DataFrame(rows)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache_path, index=False)
    return {
        asin: list(neighbor_list)
        for asin, neighbor_list in zip(df["anchor_asin"], df["neighbors"])
    }


def history_item_counts(sequences: Sequence[dict]) -> Counter:
    counts = Counter()
    for seq in sequences:
        counts.update(seq.get("history_asins", []))
    return counts


def build_popular_index(
    pop_counts: Counter,
    meta: MetadataView,
    max_per_key: int = 300,
) -> Tuple[Dict[str, List[str]], Dict[str, List[str]]]:
    by_leaf: Dict[str, List[Tuple[str, int]]] = defaultdict(list)
    by_brand: Dict[str, List[Tuple[str, int]]] = defaultdict(list)
    for asin, count in pop_counts.items():
        leaf = meta.item_leaf(asin)
        brand = meta.item_brand(asin)
        if leaf:
            by_leaf[leaf].append((asin, count))
        if brand:
            by_brand[brand].append((asin, count))

    leaf_ranked = {
        key: [asin for asin, _ in sorted(items, key=lambda x: (-x[1], x[0]))[:max_per_key]]
        for key, items in by_leaf.items()
    }
    brand_ranked = {
        key: [asin for asin, _ in sorted(items, key=lambda x: (-x[1], x[0]))[:max_per_key]]
        for key, items in by_brand.items()
    }
    return leaf_ranked, brand_ranked


def top_popular_candidates(
    keys: Sequence[str],
    popular_index: Dict[str, List[str]],
    seen_items: Set[str],
    depth: int,
) -> List[str]:
    out = []
    for key in keys:
        if not key:
            continue
        added = 0
        for asin in popular_index.get(key, []):
            if asin in seen_items:
                continue
            out.append(asin)
            added += 1
            if added >= depth:
                break
    return dedupe(out)


def rank_dict(items: Sequence[str]) -> Dict[str, int]:
    return {asin: idx for idx, asin in enumerate(items, start=1)}


def rank_feature(rank: int) -> float:
    return rank_feature_with_offset(rank, RRF_K)


def rank_feature_with_offset(rank: int, offset: float) -> float:
    return 0.0 if rank >= MISSING_RANK else 1.0 / (offset + rank)


def linear_rank_feature(rank: int, depth: int) -> float:
    if rank >= MISSING_RANK:
        return 0.0
    return max(0.0, (float(depth) - float(rank) + 1.0) / float(max(depth, 1)))


def bm25_anchor_stats(
    history: Sequence[str],
    neighbors: Dict[str, List[str]],
    depth: int,
    feature_fn=rank_feature,
) -> Dict[str, dict]:
    """Return per-candidate retrieval stats over recent 5 anchors."""
    seen_items = set(history)
    stats: Dict[str, dict] = {}
    recent = list(reversed(history[-5:]))
    for anchor_pos, anchor in enumerate(recent, start=1):
        added = 0
        for raw_rank, asin in enumerate(neighbors.get(anchor, []), start=1):
            if asin in seen_items:
                continue
            added += 1
            if added > depth:
                break
            entry = stats.setdefault(asin, {
                "recent_anchor_hit_count": 0,
                "recent_anchor_rrf_sum": 0.0,
                "recent_anchor_recency_rrf_sum": 0.0,
                "recent_anchor_best_pos": MISSING_RANK,
                "recent_anchor_best_rank": MISSING_RANK,
            })
            entry["recent_anchor_hit_count"] += 1
            entry["recent_anchor_rrf_sum"] += feature_fn(added)
            entry["recent_anchor_recency_rrf_sum"] += (1.0 / anchor_pos) * feature_fn(added)
            entry["recent_anchor_best_pos"] = min(entry["recent_anchor_best_pos"], anchor_pos)
            entry["recent_anchor_best_rank"] = min(entry["recent_anchor_best_rank"], added)
    return stats


def source_rank_stats(
    rank_maps: Sequence[Dict[str, int]],
    asin: str,
    feature_fn=rank_feature,
) -> Tuple[float, float, float]:
    ranks = [rank_map.get(asin, MISSING_RANK) for rank_map in rank_maps]
    hit_ranks = [rank for rank in ranks if rank < MISSING_RANK]
    if not hit_ranks:
        return 0.0, float(MISSING_RANK), 0.0
    return (
        float(sum(feature_fn(rank) for rank in hit_ranks)),
        float(min(hit_ranks)),
        float(len(hit_ranks)),
    )


def adjacent_bm25_link_rate(
    recent: Sequence[str],
    neighbors: Dict[str, List[str]],
    top_k: int = 20,
) -> float:
    if len(recent) < 2:
        return 0.0
    hits = []
    for a, b in zip(recent[:-1], recent[1:]):
        a_top = set(neighbors.get(a, [])[:top_k])
        b_top = set(neighbors.get(b, [])[:top_k])
        hits.append(1.0 if (b in a_top or a in b_top) else 0.0)
    return safe_mean(hits)


def build_user_candidate_rows(
    dataset: str,
    model: str,
    cfg: SearchExplainabilityConfig,
    aux_models: Sequence[str],
    search_depth: int,
    base_depth: int,
    popular_depth: int,
    max_candidates: int,
    search_field_sets: Sequence[Sequence[str]],
    candidate_search_sources: Sequence[str] = DEFAULT_CANDIDATE_SEARCH_SOURCES,
    prediction_split: str = "test",
    pred_path: Optional[Path] = None,
) -> pd.DataFrame:
    logger.info("Loading inputs for %s/%s", dataset, model)
    seqs = {
        seq["reviewer_id"]: seq
        for seq in load_user_sequences_idrec(dataset, cfg, split=prediction_split)
    }
    preds = load_predictions(model, dataset, cfg, base_depth=base_depth, pred_path=pred_path)
    aux_preds = {
        aux_model: load_predictions(aux_model, dataset, cfg, base_depth=base_depth)
        for aux_model in aux_models
    }
    metadata = load_item_metadata(dataset, cfg)
    meta = MetadataView(metadata)
    search_field_sets = list(search_field_sets) or [["title"]]
    candidate_search_sources = normalize_candidate_search_sources(candidate_search_sources)
    recent_key = primary_recent_ranking_key(candidate_search_sources)
    if recent_key == "recent_linear":
        rank_score = lambda rank: linear_rank_feature(rank, search_depth)
    else:
        rank_offset = 0.0 if recent_key == "recent_reciprocal" else RRF_K
        rank_score = lambda rank: rank_feature_with_offset(rank, rank_offset)
    logger.info(
        "Candidate search sources for %s/%s: %s",
        dataset,
        model,
        ", ".join(candidate_search_sources),
    )
    search_neighbors = {
        field_set_label(fields): load_or_build_field_neighbors(dataset, cfg, fields)
        for fields in search_field_sets
    }
    neighbors = search_neighbors.get(TITLE_FIELD_LABEL) or next(iter(search_neighbors.values()))
    pop_counts = history_item_counts(list(seqs.values()))
    popular_by_leaf, popular_by_brand = build_popular_index(pop_counts, meta)

    _CHUNK = 30_000  # flush to DataFrame every N users to cap peak memory
    chunks: List[pd.DataFrame] = []
    rows: Dict[str, List[object]] = defaultdict(list)
    for user_idx, (reviewer_id, seq) in enumerate(seqs.items(), start=1):
        pred = preds.get(reviewer_id)
        if pred is None:
            continue
        history = [str(a) for a in seq.get("history_asins", []) if a]
        if not history:
            continue
        target = str(pred.get("target_asin") or seq["target_asin"])
        seen_items = set(history)
        recent = history[-5:]
        last = history[-1]
        base = list(pred["base_ranking"])[:base_depth]
        base_scores = list(pred.get("base_scores") or [])[:len(base)]
        base_score_map = {
            asin: float(base_scores[idx])
            for idx, asin in enumerate(base)
            if idx < len(base_scores)
        }
        finite_base_scores = [score for score in base_score_map.values() if np.isfinite(score)]
        score_min = min(finite_base_scores) if finite_base_scores else 0.0
        score_max = max(finite_base_scores) if finite_base_scores else 0.0
        aux_rankings = {
            aux_model: list(aux_pred.get(reviewer_id, {}).get("base_ranking", []))[:base_depth]
            for aux_model, aux_pred in aux_preds.items()
        }
        aux_candidates = []
        for aux_ranking in aux_rankings.values():
            aux_candidates.extend(aux_ranking)
        search_rankings = {}
        search_candidates = []
        for label, field_neighbors in search_neighbors.items():
            field_pos1 = build_search_ranking(
                history,
                field_neighbors,
                SEARCH_SOURCE_POS1,
                depth=search_depth,
            )
            field_recent_rrf = build_search_ranking(
                history,
                field_neighbors,
                SEARCH_SOURCE_RECENT5_RRF_RECENCY,
                depth=search_depth,
            )
            field_recent_reciprocal = build_search_ranking(
                history,
                field_neighbors,
                SEARCH_SOURCE_RECENT5_RECIPROCAL_RECENCY,
                depth=search_depth,
            )
            field_recent_linear = build_search_ranking(
                history,
                field_neighbors,
                SEARCH_SOURCE_RECENT5_LINEAR_RECENCY,
                depth=search_depth,
            )
            field_recent_concat = build_search_ranking(
                history,
                field_neighbors,
                SEARCH_SOURCE_RECENT5_CONCAT,
                depth=search_depth,
            )
            search_rankings[label] = {
                "pos1": field_pos1,
                "recent_rrf": field_recent_rrf,
                "recent_reciprocal": field_recent_reciprocal,
                "recent_linear": field_recent_linear,
                "recent_concat": field_recent_concat,
            }
            for source in candidate_search_sources:
                search_candidates.extend(
                    search_rankings[label][CANDIDATE_SEARCH_SOURCE_TO_RANKING_KEY[source]]
                )

        recent_leaves = [meta.item_leaf(a) for a in reversed(recent)]
        recent_brands = [meta.item_brand(a) for a in reversed(recent)]
        leaf_pop = top_popular_candidates(
            recent_leaves, popular_by_leaf, seen_items, depth=popular_depth
        )
        brand_pop = top_popular_candidates(
            recent_brands, popular_by_brand, seen_items, depth=popular_depth
        )

        candidates = dedupe(base + aux_candidates + search_candidates + leaf_pop + brand_pop)
        if max_candidates > 0:
            candidates = candidates[:max_candidates]

        base_rank = rank_dict(base)
        aux_rank_maps = {
            aux_model: rank_dict(aux_ranking)
            for aux_model, aux_ranking in aux_rankings.items()
        }
        title_search = search_rankings.get(TITLE_FIELD_LABEL) or next(iter(search_rankings.values()))
        pos1_rank = rank_dict(title_search["pos1"])
        recent_rank = rank_dict(title_search[recent_key])
        concat_rank = rank_dict(title_search["recent_concat"])
        multi_pos1_rank_maps = [
            rank_dict(source["pos1"]) for source in search_rankings.values()
        ]
        multi_recent_rank_maps = [
            rank_dict(source[recent_key]) for source in search_rankings.values()
        ]
        multi_all_rank_maps = multi_pos1_rank_maps + multi_recent_rank_maps
        field_sources = [
            source for label, source in search_rankings.items()
            if label != "title"
        ]
        field_pos1_rank_maps = [
            rank_dict(source["pos1"]) for source in field_sources
        ]
        field_recent_rank_maps = [
            rank_dict(source[recent_key]) for source in field_sources
        ]
        field_all_rank_maps = field_pos1_rank_maps + field_recent_rank_maps
        leaf_rank = rank_dict(leaf_pop)
        brand_rank = rank_dict(brand_pop)
        anchor_stats = bm25_anchor_stats(history, neighbors, search_depth, rank_score)

        recent_tokens = [meta.item_tokens(a) for a in recent]
        recent_leaf_values = [meta.item_leaf(a) for a in recent]
        recent_brand_values = [meta.item_brand(a) for a in recent]
        last_tokens = meta.item_tokens(last)
        last_leaf = meta.item_leaf(last)
        last_brand = meta.item_brand(last)
        last_prev_jaccards = [jaccard(last_tokens, ts) for ts in recent_tokens[:-1]]

        hist_features = {
            "history_len": float(len(history)),
            "history_len_log": math.log1p(len(history)),
            "recent5_leaf_top_share": top_share(recent_leaf_values),
            "recent5_brand_top_share": top_share(recent_brand_values),
            "recent5_leaf_entropy": entropy(recent_leaf_values),
            "recent5_brand_entropy": entropy(recent_brand_values),
            "recent5_last_to_prev_title_jaccard_mean": safe_mean(last_prev_jaccards),
            "recent5_last_to_prev_title_jaccard_max": safe_max(last_prev_jaccards),
            "recent5_adjacent_bm25_link_rate@20": adjacent_bm25_link_rate(
                recent, neighbors, top_k=20
            ),
        }

        for asin in candidates:
            br = base_rank.get(asin, MISSING_RANK)
            aux_ranks = [rank_map.get(asin, MISSING_RANK) for rank_map in aux_rank_maps.values()]
            aux_rrf_sum = sum(rank_score(rank) for rank in aux_ranks)
            aux_min_rank = min(aux_ranks) if aux_ranks else MISSING_RANK
            aux_source_count = sum(rank < MISSING_RANK for rank in aux_ranks)
            p1r = pos1_rank.get(asin, MISSING_RANK)
            r5r = recent_rank.get(asin, MISSING_RANK)
            cr = concat_rank.get(asin, MISSING_RANK)
            multi_pos1_rrf, multi_pos1_best_rank, multi_pos1_hit_count = source_rank_stats(
                multi_pos1_rank_maps, asin, rank_score
            )
            multi_recent_rrf, multi_recent_best_rank, multi_recent_hit_count = source_rank_stats(
                multi_recent_rank_maps, asin, rank_score
            )
            multi_search_rrf, multi_search_best_rank, multi_search_hit_count = source_rank_stats(
                multi_all_rank_maps, asin, rank_score
            )
            field_pos1_rrf, field_pos1_best_rank, field_pos1_hit_count = source_rank_stats(
                field_pos1_rank_maps, asin, rank_score
            )
            field_recent_rrf, field_recent_best_rank, field_recent_hit_count = source_rank_stats(
                field_recent_rank_maps, asin, rank_score
            )
            field_search_rrf, field_search_best_rank, field_search_hit_count = source_rank_stats(
                field_all_rank_maps, asin, rank_score
            )
            lr = leaf_rank.get(asin, MISSING_RANK)
            sr = brand_rank.get(asin, MISSING_RANK)
            cand_tokens = meta.item_tokens(asin)
            cand_leaf = meta.item_leaf(asin)
            cand_brand = meta.item_brand(asin)
            cand_recent_jaccards = [jaccard(cand_tokens, ts) for ts in recent_tokens]
            anchor = anchor_stats.get(asin, {})
            source_count = sum(rank < MISSING_RANK for rank in (br, p1r, r5r, lr, sr))
            source_count += aux_source_count

            search_rrf_sum = rank_score(p1r) + rank_score(r5r)
            pop_rrf_sum = rank_score(lr) + rank_score(sr)
            base_score_raw = base_score_map.get(asin, 0.0)
            base_score_norm = (
                (base_score_raw - score_min) / (score_max - score_min)
                if asin in base_score_map and score_max > score_min
                else 0.0
            )
            row = {
                "dataset": dataset,
                "model": model,
                "reviewer_id": reviewer_id,
                "candidate_asin": asin,
                "target_asin": target,
                "label": 1 if asin == target else 0,
                "base_rank": br,
                "base_rrf": rank_score(br),
                "base_top1": 1.0 if br <= 1 else 0.0,
                "base_top3": 1.0 if br <= 3 else 0.0,
                "base_top5": 1.0 if br <= 5 else 0.0,
                "base_top10": 1.0 if br <= 10 else 0.0,
                "base_score_raw": base_score_raw,
                "base_score_norm": base_score_norm,
                "aux_rank_min": aux_min_rank,
                "aux_rrf_sum": aux_rrf_sum,
                "aux_source_count": float(aux_source_count),
                "aux_top5": 1.0 if aux_min_rank <= 5 else 0.0,
                "aux_top10": 1.0 if aux_min_rank <= 10 else 0.0,
                "pos1_rank": p1r,
                "pos1_rrf": rank_score(p1r),
                "pos1_top5": 1.0 if p1r <= 5 else 0.0,
                "pos1_top20": 1.0 if p1r <= 20 else 0.0,
                "recent5_rank": r5r,
                "recent5_rrf": rank_score(r5r),
                "recent5_top5": 1.0 if r5r <= 5 else 0.0,
                "recent5_top20": 1.0 if r5r <= 20 else 0.0,
                "recent5_concat_rank": cr,
                "recent5_concat_rrf": rank_score(cr),
                "multi_pos1_rrf": multi_pos1_rrf,
                "multi_pos1_best_rank": multi_pos1_best_rank,
                "multi_pos1_hit_count": multi_pos1_hit_count,
                "multi_recent_rrf": multi_recent_rrf,
                "multi_recent_best_rank": multi_recent_best_rank,
                "multi_recent_hit_count": multi_recent_hit_count,
                "multi_search_rrf": multi_search_rrf,
                "multi_search_best_rank": multi_search_best_rank,
                "multi_search_hit_count": multi_search_hit_count,
                "field_pos1_rrf": field_pos1_rrf,
                "field_pos1_best_rank": field_pos1_best_rank,
                "field_pos1_hit_count": field_pos1_hit_count,
                "field_recent_rrf": field_recent_rrf,
                "field_recent_best_rank": field_recent_best_rank,
                "field_recent_hit_count": field_recent_hit_count,
                "field_search_rrf": field_search_rrf,
                "field_search_best_rank": field_search_best_rank,
                "field_search_hit_count": field_search_hit_count,
                "leaf_pop_rank": lr,
                "leaf_pop_rrf": rank_score(lr),
                "brand_pop_rank": sr,
                "brand_pop_rrf": rank_score(sr),
                "source_count": float(source_count),
                "search_rrf_max": max(rank_score(p1r), rank_score(r5r)),
                "search_rrf_sum": rank_score(p1r) + rank_score(r5r),
                "candidate_pop_log": math.log1p(pop_counts.get(asin, 0)),
                "candidate_title_token_count": float(len(cand_tokens)),
                "candidate_category_depth": float(meta.item_depth(asin)),
                "candidate_same_leaf_last": 1.0 if cand_leaf and cand_leaf == last_leaf else 0.0,
                "candidate_same_brand_last": 1.0 if cand_brand and cand_brand == last_brand else 0.0,
                "candidate_same_leaf_recent_share": (
                    sum(1 for leaf in recent_leaf_values if leaf and leaf == cand_leaf) / len(recent)
                ),
                "candidate_same_brand_recent_share": (
                    sum(1 for brand in recent_brand_values if brand and brand == cand_brand) / len(recent)
                ),
                "candidate_last_title_jaccard": jaccard(cand_tokens, last_tokens),
                "candidate_recent_title_jaccard_mean": safe_mean(cand_recent_jaccards),
                "candidate_recent_title_jaccard_max": safe_max(cand_recent_jaccards),
                "recent_anchor_hit_count": float(anchor.get("recent_anchor_hit_count", 0)),
                "recent_anchor_rrf_sum": float(anchor.get("recent_anchor_rrf_sum", 0.0)),
                "recent_anchor_recency_rrf_sum": float(
                    anchor.get("recent_anchor_recency_rrf_sum", 0.0)
                ),
                "recent_anchor_best_pos": float(
                    anchor.get("recent_anchor_best_pos", MISSING_RANK)
                ),
                "recent_anchor_best_rank": float(
                    anchor.get("recent_anchor_best_rank", MISSING_RANK)
                ),
            }
            row.update(hist_features)
            for col, value in row.items():
                rows[col].append(value)

        if user_idx % 5000 == 0:
            logger.info("  built candidates for %d/%d users", user_idx, len(seqs))

        if user_idx % _CHUNK == 0:
            chunks.append(optimize_candidate_dtypes(pd.DataFrame(dict(rows))))
            rows = defaultdict(list)

    if rows:
        chunks.append(optimize_candidate_dtypes(pd.DataFrame(dict(rows))))
    df = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()
    logger.info(
        "Built %d candidate rows for %s/%s (%d users, positive-user coverage %.2f%%)",
        len(df),
        dataset,
        model,
        df["reviewer_id"].nunique() if not df.empty else 0,
        100.0 * df.groupby("reviewer_id")["label"].max().mean() if not df.empty else 0.0,
    )
    return df


def split_users(
    df: pd.DataFrame,
    seed: int,
    train_frac: float = 0.6,
    valid_frac: float = 0.2,
) -> Dict[str, str]:
    # Keep splits independent of the candidate generator. Stratifying by
    # candidate coverage would make field-aware and title-only search use
    # slightly different test users, which is not acceptable for method choice.
    rng = random.Random(seed)
    users = sorted(df["reviewer_id"].unique())
    rng.shuffle(users)
    n_train = int(len(users) * train_frac)
    n_valid = int(len(users) * valid_frac)
    train_users = users[:n_train]
    valid_users = users[n_train:n_train + n_valid]
    test_users = users[n_train + n_valid:]

    split = {u: "train" for u in train_users}
    split.update({u: "valid" for u in valid_users})
    split.update({u: "test" for u in test_users})
    return split


def feature_columns(df: pd.DataFrame) -> List[str]:
    excluded = {
        "dataset", "model", "reviewer_id", "candidate_asin", "target_asin",
        "label", "split",
    }
    return [
        col for col in df.columns
        if col not in excluded and pd.api.types.is_numeric_dtype(df[col])
    ]


def optimize_candidate_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Reduce memory for large candidate frames."""
    for col in df.columns:
        if pd.api.types.is_float_dtype(df[col]):
            df[col] = df[col].astype("float32")
        elif pd.api.types.is_integer_dtype(df[col]):
            if col == "label":
                df[col] = df[col].astype("int8")
            elif col.endswith("_rank") or col in {"recent_anchor_best_pos", "recent_anchor_best_rank"}:
                df[col] = df[col].astype("int16")
            else:
                df[col] = df[col].astype("int32")
    for col in ("dataset", "model"):
        if col in df.columns:
            df[col] = df[col].astype("category")
    return df


def sample_training_rows(
    train_df: pd.DataFrame,
    neg_per_user: int,
    seed: int,
) -> pd.DataFrame:
    rng = random.Random(seed)
    sampled_idx = []
    hard_negative_cols = [
        "base_top5", "pos1_top5", "recent5_top5",
    ]
    for _, group in train_df.groupby("reviewer_id", sort=False):
        positives = group[group["label"] == 1]
        hard_negatives = group[
            (group["label"] == 0) & (group[hard_negative_cols].max(axis=1) > 0)
        ]
        negatives = group[(group["label"] == 0) & ~(group.index.isin(hard_negatives.index))]
        idx = list(positives.index) + list(hard_negatives.index)
        remaining = max(0, neg_per_user - len(hard_negatives))
        if remaining and len(negatives) > 0:
            candidates = list(negatives.index)
            idx.extend(rng.sample(candidates, min(remaining, len(candidates))))
        sampled_idx.extend(idx)
    return train_df.loc[sampled_idx].copy()


def make_models(seed: int, enabled: Sequence[str]) -> Dict[str, object]:
    from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    available = {
        "logistic_l2_balanced": make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                C=0.5,
                solver="lbfgs",
            ),
        ),
        "hist_gbdt": HistGradientBoostingClassifier(
            max_iter=180,
            learning_rate=0.05,
            max_leaf_nodes=31,
            l2_regularization=0.02,
            random_state=seed,
        ),
        "extra_trees": ExtraTreesClassifier(
            n_estimators=240,
            max_depth=14,
            min_samples_leaf=20,
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
        ),
    }
    if not enabled or "none" in enabled:
        return {}
    return {name: available[name] for name in enabled if name in available}


def sample_weights(y: np.ndarray) -> np.ndarray:
    pos = float(y.sum())
    neg = float(len(y) - y.sum())
    if pos <= 0:
        return np.ones(len(y), dtype=float)
    pos_weight = min(neg / pos, 100.0)
    return np.where(y > 0, pos_weight, 1.0).astype(float)


def fit_predict_models(
    df: pd.DataFrame,
    features: Sequence[str],
    seed: int,
    neg_per_user: int,
    enabled_models: Sequence[str],
) -> Tuple[pd.DataFrame, List[dict]]:
    models = make_models(seed, enabled_models)
    if not models:
        logger.info("Skipping ML rerankers; evaluating heuristic rankers only")
        return df.copy(), []

    train_df = sample_training_rows(df[df["split"] == "train"], neg_per_user, seed)
    logger.info(
        "Training on %d sampled candidate rows (%d positives)",
        len(train_df),
        int(train_df["label"].sum()),
    )
    X_train = train_df[list(features)].fillna(0.0).astype(float)
    y_train = train_df["label"].astype(int).to_numpy()
    weights = sample_weights(y_train)

    scored = df.copy()
    model_rows = []
    for name, model in models.items():
        logger.info("Fitting reranker: %s", name)
        if name in {"hist_gbdt"}:
            model.fit(X_train, y_train, sample_weight=weights)
        else:
            model.fit(X_train, y_train)
        X_all = scored[list(features)].fillna(0.0).astype(float)
        scores = model.predict_proba(X_all)[:, 1]
        col = f"score_{name}"
        scored[col] = scores
        model_rows.append({"reranker": name, "score_col": col})
    return scored, model_rows


def final_ranking(group: pd.DataFrame, score_col: str, policy: str) -> List[str]:
    work = group.copy()
    work["tie_break"] = (
        work["base_rrf"] + work["search_rrf_sum"] + 0.25 * work["leaf_pop_rrf"]
        + 0.25 * work["brand_pop_rrf"]
    )
    if policy == "base_only":
        ranked = work.sort_values(["base_rank", "candidate_asin"], ascending=[True, True])
    elif policy.startswith("base") and policy.endswith("_then_rerank"):
        keep = int(policy.replace("base", "").split("_", 1)[0])
        kept = work[work["base_rank"] <= keep].sort_values("base_rank")
        rest = work[~work.index.isin(kept.index)].sort_values(
            [score_col, "tie_break", "base_rrf", "candidate_asin"],
            ascending=[False, False, False, True],
        )
        ranked = pd.concat([kept, rest], ignore_index=True)
    else:
        ranked = work.sort_values(
            [score_col, "tie_break", "base_rrf", "candidate_asin"],
            ascending=[False, False, False, True],
        )
    return ranked["candidate_asin"].tolist()


def evaluate_score(
    df: pd.DataFrame,
    score_col: str,
    policy: str,
    k: int,
) -> dict:
    hits = []
    ndcgs = []
    mrrs = []
    oracle_hits = []
    for _, group in df.groupby("reviewer_id", sort=False):
        target = str(group["target_asin"].iloc[0])
        ranking = final_ranking(group, score_col, policy)
        hit = 1.0 if target in ranking[:k] else 0.0
        hits.append(hit)
        ndcgs.append(ndcg_at_k(ranking, target, k))
        rr = 0.0
        for idx, asin in enumerate(ranking[:k], start=1):
            if asin == target:
                rr = 1.0 / idx
                break
        mrrs.append(rr)
        oracle_hits.append(1.0 if int(group["label"].max()) > 0 else 0.0)
    n_users = df["reviewer_id"].nunique()
    return {
        "n_users": n_users,
        f"recall@{k}": float(np.mean(hits)) if hits else 0.0,
        f"ndcg@{k}": float(np.mean(ndcgs)) if ndcgs else 0.0,
        f"mrr@{k}": float(np.mean(mrrs)) if mrrs else 0.0,
        "candidate_oracle_recall": float(np.mean(oracle_hits)) if oracle_hits else 0.0,
    }


def evaluate_score_per_user(
    df: pd.DataFrame,
    score_col: str,
    policy: str,
    k: int,
    prefix: str,
) -> pd.DataFrame:
    rows = []
    for reviewer_id, group in df.groupby("reviewer_id", sort=False):
        target = str(group["target_asin"].iloc[0])
        ranking = final_ranking(group, score_col, policy)
        hit = 1.0 if target in ranking[:k] else 0.0
        ndcg = ndcg_at_k(ranking, target, k)
        rr = 0.0
        for idx, asin in enumerate(ranking[:k], start=1):
            if asin == target:
                rr = 1.0 / idx
                break
        rows.append({
            "reviewer_id": reviewer_id,
            f"{prefix}_hit@{k}": hit,
            f"{prefix}_ndcg@{k}": ndcg,
            f"{prefix}_mrr@{k}": rr,
        })
    return pd.DataFrame(rows)


def heuristic_score_values(df: pd.DataFrame, kind: str, weight: float) -> pd.Series:
    search_gate = (
        0.40 * np.minimum(df["recent5_adjacent_bm25_link_rate@20"] * 3.0, 1.0)
        + 0.30 * np.minimum(df["recent5_last_to_prev_title_jaccard_mean"] * 5.0, 1.0)
        + 0.20 * df["recent5_leaf_top_share"]
        + 0.10 * df["recent5_brand_top_share"]
    )
    candidate_evidence = (
        df["search_rrf_sum"]
        + df["recent_anchor_recency_rrf_sum"]
        + 0.005 * df["candidate_recent_title_jaccard_max"]
        + 0.002 * df["candidate_same_leaf_recent_share"]
        + 0.002 * df["candidate_same_brand_recent_share"]
    )
    if kind == "rrf":
        return df["base_rrf"] + weight * df["search_rrf_sum"]
    if kind == "rrf_pop":
        return (
            df["base_rrf"]
            + weight * df["search_rrf_sum"]
            + 0.25 * (df["leaf_pop_rrf"] + df["brand_pop_rrf"])
        )
    if kind == "pos1":
        return df["base_rrf"] + weight * df["pos1_rrf"]
    if kind == "recent5":
        return df["base_rrf"] + weight * df["recent5_rrf"]
    if kind == "adaptive":
        return df["base_rrf"] + weight * search_gate * df["search_rrf_sum"]
    if kind == "evidence":
        return df["base_rrf"] + weight * candidate_evidence
    if kind == "adaptive_evidence":
        return df["base_rrf"] + weight * search_gate * candidate_evidence
    if kind == "field_rrf":
        return df["base_rrf"] + weight * df["multi_search_rrf"]
    if kind == "field_adaptive":
        return df["base_rrf"] + weight * search_gate * df["multi_search_rrf"]
    if kind == "field_evidence":
        field_evidence = (
            df["multi_search_rrf"]
            + 0.005 * df["candidate_recent_title_jaccard_max"]
            + 0.002 * df["candidate_same_leaf_recent_share"]
            + 0.002 * df["candidate_same_brand_recent_share"]
        )
        return df["base_rrf"] + weight * field_evidence
    if kind == "aux":
        return df["base_rrf"] + weight * df["aux_rrf_sum"]
    if kind == "rrf_aux":
        return df["base_rrf"] + weight * (df["search_rrf_sum"] + df["aux_rrf_sum"])
    if kind == "aux_search":
        return (
            df["base_rrf"]
            + weight * df["aux_rrf_sum"]
            + 0.5 * weight * df["search_rrf_sum"]
        )
    raise ValueError(f"Unknown heuristic kind: {kind}")


def parse_heuristic_name(reranker: str) -> Tuple[str, float]:
    match = re.match(r"heuristic_(.+)_w([0-9.]+)$", reranker)
    if not match:
        raise ValueError(f"Cannot parse heuristic reranker name: {reranker}")
    return match.group(1), float(match.group(2))


def evaluate_all(
    scored: pd.DataFrame,
    model_rows: Sequence[dict],
    k: int,
    heuristic_weights: Sequence[float],
    heuristic_kinds: Sequence[str],
    rerank_policies: Sequence[str],
) -> pd.DataFrame:
    policies = list(rerank_policies)
    heuristic_specs = []
    for weight in heuristic_weights:
        label = str(weight)
        for kind in heuristic_kinds:
            heuristic_specs.append((f"heuristic_{kind}_w{label}", kind, weight))

    rows = []
    base_source = {"reranker": "base_only", "score_col": "base_rrf", "policies": ["base_only"]}
    for split in ("valid", "test"):
        split_df = scored[scored["split"] == split].copy()
        for policy in base_source["policies"]:
            metrics = evaluate_score(split_df, base_source["score_col"], policy, k)
            row = {
                "dataset": split_df["dataset"].iloc[0],
                "model": split_df["model"].iloc[0],
                "split": split,
                "reranker": base_source["reranker"],
                "policy": policy,
                "score_col": base_source["score_col"],
            }
            row.update(metrics)
            rows.append(row)

        for reranker, kind, weight in heuristic_specs:
            logger.info("Evaluating %s split=%s", reranker, split)
            split_df["_tmp_score"] = heuristic_score_values(split_df, kind, weight).to_numpy()
            for policy in policies:
                metrics = evaluate_score(split_df, "_tmp_score", policy, k)
                row = {
                    "dataset": split_df["dataset"].iloc[0],
                    "model": split_df["model"].iloc[0],
                    "split": split,
                    "reranker": reranker,
                    "policy": policy,
                    "score_col": "_tmp_score",
                }
                row.update(metrics)
                rows.append(row)

        for src in ({**row, "policies": policies} for row in model_rows):
            for policy in src["policies"]:
                metrics = evaluate_score(split_df, src["score_col"], policy, k)
                row = {
                    "dataset": split_df["dataset"].iloc[0],
                    "model": split_df["model"].iloc[0],
                    "split": split,
                    "reranker": src["reranker"],
                    "policy": policy,
                    "score_col": src["score_col"],
                }
                row.update(metrics)
                rows.append(row)
    eval_df = pd.DataFrame(rows)
    base_by_split = eval_df[eval_df["reranker"] == "base_only"].set_index("split")
    for metric in (f"recall@{k}", f"ndcg@{k}", f"mrr@{k}"):
        eval_df[f"delta_{metric}"] = eval_df.apply(
            lambda row: row[metric] - base_by_split.loc[row["split"], metric],
            axis=1,
        )
    return eval_df


def choose_on_valid(eval_df: pd.DataFrame, k: int) -> pd.DataFrame:
    valid = eval_df[(eval_df["split"] == "valid") & (eval_df["reranker"] != "base_only")]
    valid = valid.sort_values(
        [f"recall@{k}", f"ndcg@{k}", f"mrr@{k}"],
        ascending=False,
    )
    if valid.empty:
        return pd.DataFrame()
    best = valid.iloc[0]
    test = eval_df[
        (eval_df["split"] == "test")
        & (eval_df["reranker"] == best["reranker"])
        & (eval_df["policy"] == best["policy"])
    ].copy()
    test["selected_by_valid_recall"] = True
    test[f"valid_recall@{k}"] = best[f"recall@{k}"]
    test[f"valid_ndcg@{k}"] = best[f"ndcg@{k}"]
    return test


def build_router_models(seed: int) -> Dict[str, object]:
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return {
        "logistic_gain": make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                C=0.5,
                solver="lbfgs",
            ),
        ),
        "hist_gbdt_gain": HistGradientBoostingClassifier(
            max_iter=120,
            learning_rate=0.05,
            max_leaf_nodes=15,
            l2_regularization=0.05,
            random_state=seed,
        ),
    }


def aggregate_dynamic_metrics(
    df: pd.DataFrame,
    score_col: str,
    threshold: float,
    k: int,
) -> dict:
    route = df[score_col] >= threshold
    hit = np.where(route, df[f"policy_hit@{k}"], df[f"base_hit@{k}"])
    ndcg = np.where(route, df[f"policy_ndcg@{k}"], df[f"base_ndcg@{k}"])
    mrr = np.where(route, df[f"policy_mrr@{k}"], df[f"base_mrr@{k}"])
    return {
        "n_users": int(len(df)),
        "route_search_frac": float(route.mean()) if len(df) else 0.0,
        f"recall@{k}": float(np.mean(hit)) if len(df) else 0.0,
        f"ndcg@{k}": float(np.mean(ndcg)) if len(df) else 0.0,
        f"mrr@{k}": float(np.mean(mrr)) if len(df) else 0.0,
        f"base_recall@{k}": float(df[f"base_hit@{k}"].mean()) if len(df) else 0.0,
        f"base_ndcg@{k}": float(df[f"base_ndcg@{k}"].mean()) if len(df) else 0.0,
        f"policy_recall@{k}": float(df[f"policy_hit@{k}"].mean()) if len(df) else 0.0,
        f"policy_ndcg@{k}": float(df[f"policy_ndcg@{k}"].mean()) if len(df) else 0.0,
    }


def dynamic_router_experiment(
    scored: pd.DataFrame,
    eval_df: pd.DataFrame,
    k: int,
    seed: int,
    top_policies: int,
    budgets: Sequence[float],
    max_route_frac: float,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Train history-only routers to decide base-only vs search-rerank per user."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    valid_policies = (
        eval_df[(eval_df["split"] == "valid") & (eval_df["reranker"] != "base_only")]
        .sort_values([f"ndcg@{k}", f"recall@{k}", f"mrr@{k}"], ascending=False)
        .head(top_policies)
    )
    if valid_policies.empty:
        return pd.DataFrame(), pd.DataFrame()

    user_features = (
        scored.drop_duplicates("reviewer_id")
        [["reviewer_id", "split", "dataset", "model"] + HISTORY_ROUTER_FEATURES]
        .copy()
    )
    for col in HISTORY_ROUTER_FEATURES:
        user_features[col] = user_features[col].fillna(0.0).astype("float32")

    base_metrics = evaluate_score_per_user(
        scored, score_col="base_rrf", policy="base_only", k=k, prefix="base"
    )

    rows = []
    selected_rows = []
    thresholds = np.linspace(0.05, 0.95, 19)

    for candidate in valid_policies.itertuples(index=False):
        reranker = candidate.reranker
        policy = candidate.policy
        work = scored.copy()
        if str(candidate.score_col) == "_tmp_score":
            kind, weight = parse_heuristic_name(reranker)
            work["_dynamic_policy_score"] = heuristic_score_values(work, kind, weight).to_numpy()
            score_col = "_dynamic_policy_score"
        else:
            score_col = candidate.score_col

        policy_metrics = evaluate_score_per_user(
            work, score_col=score_col, policy=policy, k=k, prefix="policy"
        )
        data = user_features.merge(base_metrics, on="reviewer_id").merge(
            policy_metrics, on="reviewer_id"
        )
        data["gain_label"] = (
            data[f"policy_ndcg@{k}"] > data[f"base_ndcg@{k}"]
        ).astype("int8")

        train_df = data[data["split"] == "train"]
        valid_df = data[data["split"] == "valid"]
        test_df = data[data["split"] == "test"]
        if train_df["gain_label"].nunique() < 2:
            logger.warning("Skipping dynamic router for %s/%s: one-class gain label", reranker, policy)
            continue

        X_train = train_df[HISTORY_ROUTER_FEATURES].astype(float)
        y_train = train_df["gain_label"].astype(int)
        for router_name, router in build_router_models(seed).items():
            logger.info("Training dynamic router %s for %s/%s", router_name, reranker, policy)
            router.fit(X_train, y_train)
            for split_name, split_df in (("valid", valid_df), ("test", test_df)):
                scores = router.predict_proba(split_df[HISTORY_ROUTER_FEATURES].astype(float))[:, 1]
                split_scored = split_df.copy()
                split_scored["router_score"] = scores
                try:
                    auc = roc_auc_score(split_scored["gain_label"], scores)
                except ValueError:
                    auc = float("nan")
                try:
                    ap = average_precision_score(split_scored["gain_label"], scores)
                except ValueError:
                    ap = float("nan")
                for threshold in thresholds:
                    metrics = aggregate_dynamic_metrics(
                        split_scored, "router_score", float(threshold), k
                    )
                    row = {
                        "dataset": split_scored["dataset"].iloc[0],
                        "model": split_scored["model"].iloc[0],
                        "split": split_name,
                        "router": router_name,
                        "candidate_reranker": reranker,
                        "candidate_policy": policy,
                        "threshold": float(threshold),
                        "routing_mode": "prob_threshold",
                        "budget": float("nan"),
                        "gain_prevalence": float(split_scored["gain_label"].mean()),
                        "router_auc": auc,
                        "router_ap": ap,
                    }
                    row.update(metrics)
                    row[f"delta_recall@{k}"] = row[f"recall@{k}"] - row[f"base_recall@{k}"]
                    row[f"delta_ndcg@{k}"] = row[f"ndcg@{k}"] - row[f"base_ndcg@{k}"]
                    rows.append(row)

            valid_scored = valid_df.copy()
            valid_scored["router_score"] = router.predict_proba(
                valid_scored[HISTORY_ROUTER_FEATURES].astype(float)
            )[:, 1]
            test_scored = test_df.copy()
            test_scored["router_score"] = router.predict_proba(
                test_scored[HISTORY_ROUTER_FEATURES].astype(float)
            )[:, 1]
            for budget in budgets:
                if budget <= 0 or budget >= 1:
                    continue
                threshold = float(np.quantile(valid_scored["router_score"], 1.0 - budget))
                for split_name, split_scored in (("valid", valid_scored), ("test", test_scored)):
                    try:
                        auc = roc_auc_score(split_scored["gain_label"], split_scored["router_score"])
                    except ValueError:
                        auc = float("nan")
                    try:
                        ap = average_precision_score(
                            split_scored["gain_label"], split_scored["router_score"]
                        )
                    except ValueError:
                        ap = float("nan")
                    metrics = aggregate_dynamic_metrics(
                        split_scored, "router_score", threshold, k
                    )
                    row = {
                        "dataset": split_scored["dataset"].iloc[0],
                        "model": split_scored["model"].iloc[0],
                        "split": split_name,
                        "router": router_name,
                        "candidate_reranker": reranker,
                        "candidate_policy": policy,
                        "threshold": threshold,
                        "routing_mode": "budget",
                        "budget": float(budget),
                        "gain_prevalence": float(split_scored["gain_label"].mean()),
                        "router_auc": auc,
                        "router_ap": ap,
                    }
                    row.update(metrics)
                    row[f"delta_recall@{k}"] = row[f"recall@{k}"] - row[f"base_recall@{k}"]
                    row[f"delta_ndcg@{k}"] = row[f"ndcg@{k}"] - row[f"base_ndcg@{k}"]
                    rows.append(row)

    dynamic_df = pd.DataFrame(rows)
    if dynamic_df.empty:
        return dynamic_df, dynamic_df

    valid_candidates = dynamic_df[
        (dynamic_df["split"] == "valid")
        & (dynamic_df["routing_mode"] == "budget")
        & (dynamic_df["route_search_frac"] <= max_route_frac + 1e-9)
    ]
    if valid_candidates.empty:
        valid_candidates = dynamic_df[dynamic_df["split"] == "valid"]

    valid_best = (
        valid_candidates
        .sort_values([f"ndcg@{k}", f"recall@{k}", "route_search_frac"], ascending=[False, False, True])
        .head(1)
    )
    if not valid_best.empty:
        best = valid_best.iloc[0]
        selected = dynamic_df[
            (dynamic_df["split"] == "test")
            & (dynamic_df["router"] == best["router"])
            & (dynamic_df["candidate_reranker"] == best["candidate_reranker"])
            & (dynamic_df["candidate_policy"] == best["candidate_policy"])
            & (dynamic_df["threshold"] == best["threshold"])
            & (dynamic_df["routing_mode"] == best["routing_mode"])
        ].copy()
        selected[f"valid_recall@{k}"] = best[f"recall@{k}"]
        selected[f"valid_ndcg@{k}"] = best[f"ndcg@{k}"]
        selected["valid_route_search_frac"] = best["route_search_frac"]
        selected_rows.append(selected)

    selected_df = pd.concat(selected_rows, ignore_index=True) if selected_rows else pd.DataFrame()
    return dynamic_df, selected_df


def format_markdown_table(df: pd.DataFrame, floatfmt: str = ".4f") -> str:
    if df.empty:
        return ""
    headers = list(df.columns)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in df.itertuples(index=False):
        values = []
        for val in row:
            if isinstance(val, float):
                values.append(format(val, floatfmt))
            else:
                values.append(str(val))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def write_report(summary_df: pd.DataFrame, out_path: Path, k: int) -> None:
    selected = summary_df[summary_df.get("selected_by_valid_recall", False) == True].copy()
    lines = [
        "# Learned Reranker Experiment",
        "",
        "Exploratory user-split reranker results. These are useful for method search,",
        "but paper-final numbers should train on validation interactions and reserve the official test target.",
        "",
        "## Valid-selected test results",
        "",
    ]
    if selected.empty:
        lines.append("_No selected rows._")
    else:
        cols = [
            "dataset", "model", "reranker", "policy",
            f"recall@{k}", f"delta_recall@{k}",
            f"ndcg@{k}", f"delta_ndcg@{k}",
            "candidate_oracle_recall", f"valid_recall@{k}",
        ]
        lines.append(format_markdown_table(selected[cols]))
    lines.extend([
        "",
        "## Interpretation",
        "",
        "- The selected row uses validation users only for method selection, then reports disjoint test users.",
        "- If learned reranking does not beat the best heuristic, the candidate set is useful but current features are insufficient.",
        "- Large candidate-oracle gaps indicate remaining room for stronger rankers or better base scores.",
        "",
    ])
    out_path.write_text("\n".join(lines) + "\n")


def write_dynamic_report(dynamic_selected: pd.DataFrame, out_path: Path, k: int) -> None:
    lines = [
        "# Dynamic Search Router Experiment",
        "",
        "History-only routers decide per user whether to keep BSARec base ranking or use a search-aware reranker.",
        "The gain label is whether the candidate search policy improves NDCG@K over BSARec on training users.",
        "",
        "## Valid-selected test results",
        "",
    ]
    if dynamic_selected.empty:
        lines.append("_No dynamic router result._")
    else:
        cols = [
            "dataset", "model", "router", "candidate_reranker", "candidate_policy",
            "routing_mode", "budget", "threshold", "route_search_frac",
            f"recall@{k}", f"base_recall@{k}",
            f"delta_recall@{k}", f"ndcg@{k}", f"delta_ndcg@{k}",
            "gain_prevalence", "router_auc", "router_ap", f"valid_ndcg@{k}",
        ]
        lines.append(format_markdown_table(dynamic_selected[cols]))
    lines.append("")
    out_path.write_text("\n".join(lines))


def run_dataset_model(
    dataset: str,
    model: str,
    cfg: SearchExplainabilityConfig,
    args: argparse.Namespace,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    candidates = build_user_candidate_rows(
        dataset=dataset,
        model=model,
        cfg=cfg,
        aux_models=args.aux_models,
        search_depth=args.search_depth,
        base_depth=args.base_depth,
        popular_depth=args.popular_depth,
        max_candidates=args.max_candidates,
        search_field_sets=[parse_field_set(spec) for spec in args.search_field_sets],
    )
    split = split_users(candidates, seed=args.seed)
    candidates["split"] = candidates["reviewer_id"].map(split)
    features = feature_columns(candidates)
    logger.info("Using %d numeric features", len(features))
    scored, model_rows = fit_predict_models(
        candidates,
        features=features,
        seed=args.seed,
        neg_per_user=args.neg_per_user,
        enabled_models=args.ml_models,
    )
    eval_df = evaluate_all(
        scored,
        model_rows,
        k=args.k,
        heuristic_weights=args.heuristic_weights,
        heuristic_kinds=args.heuristic_kinds,
        rerank_policies=args.rerank_policies,
    )
    selected_df = choose_on_valid(eval_df, k=args.k)
    if args.dynamic_router:
        dynamic_df, dynamic_selected_df = dynamic_router_experiment(
            scored=scored,
            eval_df=eval_df,
            k=args.k,
            seed=args.seed,
            top_policies=args.dynamic_top_policies,
            budgets=args.dynamic_budgets,
            max_route_frac=args.dynamic_max_route_frac,
        )
    else:
        dynamic_df, dynamic_selected_df = pd.DataFrame(), pd.DataFrame()
    return eval_df, selected_df, dynamic_df, dynamic_selected_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/search_explainability.yaml")
    parser.add_argument("--datasets", nargs="+", default=["beauty", "toys", "sports"])
    parser.add_argument("--models", nargs="+", default=["BSARec"])
    parser.add_argument(
        "--aux_models",
        nargs="+",
        default=[],
        help="Additional ID-rec prediction lists used as candidate/evidence sources.",
    )
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--base_depth", type=int, default=20)
    parser.add_argument("--search_depth", type=int, default=50)
    parser.add_argument("--popular_depth", type=int, default=20)
    parser.add_argument("--max_candidates", type=int, default=160)
    parser.add_argument("--neg_per_user", type=int, default=24)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument(
        "--heuristic_weights",
        nargs="+",
        type=float,
        default=[0.25, 0.5, 1.0],
    )
    parser.add_argument(
        "--heuristic_kinds",
        nargs="+",
        default=["rrf", "pos1", "recent5", "adaptive", "evidence", "adaptive_evidence"],
    )
    parser.add_argument(
        "--search_field_sets",
        nargs="+",
        default=["title"],
        help="BM25 field sets used as anchor-search sources, e.g. title title+brand.",
    )
    parser.add_argument("--dynamic_router", action="store_true")
    parser.add_argument("--dynamic_top_policies", type=int, default=4)
    parser.add_argument(
        "--dynamic_budgets",
        nargs="+",
        type=float,
        default=[0.05, 0.10, 0.20, 0.30, 0.50],
    )
    parser.add_argument("--dynamic_max_route_frac", type=float, default=0.30)
    parser.add_argument(
        "--rerank_policies",
        nargs="+",
        default=["base2_then_rerank", "base3_then_rerank", "base4_then_rerank"],
    )
    parser.add_argument(
        "--ml_models",
        nargs="+",
        default=["logistic_l2_balanced", "hist_gbdt"],
        help="ML rerankers to fit. Use 'none' for heuristic-only.",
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
    all_eval = []
    all_selected = []
    all_dynamic = []
    all_dynamic_selected = []
    for dataset in args.datasets:
        for model in args.models:
            eval_df, selected_df, dynamic_df, dynamic_selected_df = run_dataset_model(
                dataset, model, cfg, args
            )
            out_dir = cfg.output_dir(dataset)
            out_dir.mkdir(parents=True, exist_ok=True)
            eval_path = out_dir / f"learned_reranker_{model}.csv"
            selected_path = out_dir / f"learned_reranker_{model}_selected.csv"
            dynamic_path = out_dir / f"dynamic_router_{model}.csv"
            dynamic_selected_path = out_dir / f"dynamic_router_{model}_selected.csv"
            eval_df.to_csv(eval_path, index=False)
            selected_df.to_csv(selected_path, index=False)
            dynamic_df.to_csv(dynamic_path, index=False)
            dynamic_selected_df.to_csv(dynamic_selected_path, index=False)
            logger.info("Wrote %s", eval_path)
            logger.info("Wrote %s", selected_path)
            logger.info("Wrote %s", dynamic_path)
            logger.info("Wrote %s", dynamic_selected_path)
            all_eval.append(eval_df)
            all_selected.append(selected_df)
            if not dynamic_df.empty:
                all_dynamic.append(dynamic_df)
            if not dynamic_selected_df.empty:
                all_dynamic_selected.append(dynamic_selected_df)

    summary_dir = cfg.output_dir() / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    eval_all = pd.concat(all_eval, ignore_index=True) if all_eval else pd.DataFrame()
    selected_all = pd.concat(all_selected, ignore_index=True) if all_selected else pd.DataFrame()
    dynamic_all = pd.concat(all_dynamic, ignore_index=True) if all_dynamic else pd.DataFrame()
    dynamic_selected_all = (
        pd.concat(all_dynamic_selected, ignore_index=True)
        if all_dynamic_selected else pd.DataFrame()
    )
    eval_all.to_csv(summary_dir / "learned_reranker_eval_all.csv", index=False)
    selected_all.to_csv(summary_dir / "learned_reranker_selected_all.csv", index=False)
    dynamic_all.to_csv(summary_dir / "dynamic_router_eval_all.csv", index=False)
    dynamic_selected_all.to_csv(summary_dir / "dynamic_router_selected_all.csv", index=False)
    write_report(
        summary_df=selected_all,
        out_path=summary_dir / "learned_reranker_report.md",
        k=args.k,
    )
    write_dynamic_report(
        dynamic_selected=dynamic_selected_all,
        out_path=summary_dir / "dynamic_router_report.md",
        k=args.k,
    )
    logger.info("Wrote learned reranker summaries to %s", summary_dir)


if __name__ == "__main__":
    main()
