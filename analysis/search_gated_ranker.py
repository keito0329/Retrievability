#!/usr/bin/env python3
"""Utility-aware search-gated ranker.

This script adds a SIGIR-style learning mechanism on top of the existing
BSARec + anchor-search candidate pipeline.  It learns a gate that controls how
much BM25 anchor evidence should affect each candidate score, using a ranking
loss rather than a post-hoc search_easy classifier.

Two protocols are supported:
  * user_holdout: exploratory split over the existing test-target candidates.
  * official_validation: train/tune on validation-target predictions and
    evaluate once on official test-target predictions.
"""
from __future__ import annotations

import argparse
import gc
import logging
import math
import random
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.config import SearchExplainabilityConfig
from analysis.hybrid_candidate_experiment import DEFAULT_MISSING_RANK, DEFAULT_RRF_K, ndcg_at_k
from analysis.learned_reranker_experiment import (
    ALL_SEARCH_RANKING_SOURCES,
    DEFAULT_CANDIDATE_SEARCH_SOURCES,
    HISTORY_ROUTER_FEATURES,
    build_user_candidate_rows,
    candidate_search_source_label,
    evaluate_score,
    feature_columns,
    field_set_label,
    final_ranking,
    normalize_candidate_search_sources,
    format_markdown_table,
    parse_field_set,
    split_users,
)

logger = logging.getLogger(__name__)


BASE_FEATURE_PREFS = [
    "base_rrf",
    "base_score_norm",
    "base_top1",
    "base_top3",
    "base_top5",
    "base_top10",
    "candidate_pop_log",
]

SEARCH_FEATURE_PREFS = [
    "pos1_rrf",
    "recent5_rrf",
    "recent5_concat_rrf",
    "search_rrf_sum",
    "search_rrf_max",
    "multi_pos1_rrf",
    "multi_recent_rrf",
    "multi_search_rrf",
    "leaf_pop_rrf",
    "brand_pop_rrf",
    "recent_anchor_rrf_sum",
    "recent_anchor_recency_rrf_sum",
]

GATE_FEATURE_PREFS = [
    *HISTORY_ROUTER_FEATURES,
    "source_count",
    "field_pos1_hit_count",
    "field_recent_hit_count",
    "field_search_hit_count",
    "field_pos1_best_rank",
    "field_recent_best_rank",
    "field_search_best_rank",
    "multi_pos1_hit_count",
    "multi_recent_hit_count",
    "multi_search_hit_count",
    "multi_pos1_best_rank",
    "multi_recent_best_rank",
    "multi_search_best_rank",
    "recent_anchor_hit_count",
    "recent_anchor_best_pos",
    "recent_anchor_best_rank",
    "candidate_same_leaf_last",
    "candidate_same_brand_last",
    "candidate_same_leaf_recent_share",
    "candidate_same_brand_recent_share",
    "candidate_last_title_jaccard",
    "candidate_recent_title_jaccard_mean",
    "candidate_recent_title_jaccard_max",
    "candidate_title_token_count",
    "candidate_category_depth",
]

META_COLS = {
    "dataset",
    "model",
    "reviewer_id",
    "candidate_asin",
    "target_asin",
    "label",
    "split",
}

LEGACY_SCORERS = {"gated_linear", "gated_mlp", "gated_mlp_other"}
FIXED_EVIDENCE_SCORERS = {
    "base_prior_only",
    "base_plus_delta",
    "fixed_search_no_gate",
    "normalized_search_gate",
    "normalized_search_gate_no_cost",
    "random_search_evidence",
    "concat_mlp_baseline",
    "scalar_w",
    "two_scalar",
    "linear_gate",
}
GRID_SCORERS = {"rrf_w_grid"}
SCORER_CHOICES = sorted(LEGACY_SCORERS | FIXED_EVIDENCE_SCORERS | GRID_SCORERS)
GATED_FIXED_EVIDENCE_SCORERS = {
    "normalized_search_gate",
    "normalized_search_gate_no_cost",
    "random_search_evidence",
    "linear_gate",
}

EVIDENCE_RANK_COLS = [
    "pos1_rank",
    "recent5_rank",
    "recent5_concat_rank",
    "multi_pos1_best_rank",
    "multi_recent_best_rank",
    "multi_search_best_rank",
    "recent_anchor_best_rank",
]
EVIDENCE_AGREEMENT_COLS = [
    "multi_pos1_hit_count",
    "multi_recent_hit_count",
    "multi_search_hit_count",
    "recent_anchor_hit_count",
]
EVIDENCE_DIAGNOSTIC_COLS = [
    *EVIDENCE_RANK_COLS,
    "field_pos1_best_rank",
    "field_recent_best_rank",
    "field_search_best_rank",
    "field_pos1_hit_count",
    "field_recent_hit_count",
    "field_search_hit_count",
    *EVIDENCE_AGREEMENT_COLS,
    "search_evidence_raw",
    "search_evidence",
]


def uses_fixed_search_evidence(scorer: str) -> bool:
    return scorer in FIXED_EVIDENCE_SCORERS


def uses_gate(scorer: str) -> bool:
    return scorer in {"gated_linear", "gated_mlp", "gated_mlp_other"} | GATED_FIXED_EVIDENCE_SCORERS


def uses_other_tower(scorer: str, use_other_features: bool) -> bool:
    return scorer == "gated_mlp_other" or (
        scorer in {"gated_linear", "gated_mlp"} and use_other_features
    )


def rrf_from_rank(rank: pd.Series, rrf_k: float) -> pd.Series:
    rank = pd.to_numeric(rank, errors="coerce").fillna(DEFAULT_MISSING_RANK).astype("float32")
    return np.where(
        rank < DEFAULT_MISSING_RANK,
        1.0 / (float(rrf_k) + rank),
        0.0,
    ).astype("float32")


def existing_cols(df: pd.DataFrame, cols: Sequence[str]) -> List[str]:
    return [col for col in cols if col in df.columns]


def extra_feature_cols(df: pd.DataFrame, used: Sequence[str]) -> List[str]:
    used_set = set(used) | META_COLS
    return [
        col for col in feature_columns(df)
        if col not in used_set and pd.api.types.is_numeric_dtype(df[col])
    ]


def prune_candidate_frame(
    df: pd.DataFrame,
    base_cols: Sequence[str],
    search_cols: Sequence[str],
    gate_cols: Sequence[str],
    other_cols: Sequence[str],
) -> pd.DataFrame:
    """Drop candidate features unused by the learned model/evaluator.

    Full field-aware candidate construction can create several million rows.
    Keeping only the columns needed for training, scoring, and top-K evaluation
    lowers peak memory before official test scoring.
    """
    keep = {
        "reviewer_id",
        "candidate_asin",
        "target_asin",
        "label",
        "split",
        "base_rank",
        "base_rrf",
        "search_rrf_sum",
        "leaf_pop_rrf",
        "brand_pop_rrf",
        *base_cols,
        *search_cols,
        *gate_cols,
        *other_cols,
        *EVIDENCE_DIAGNOSTIC_COLS,
    }
    cols = [col for col in df.columns if col in keep]
    out = df[cols].copy()
    return out


def default_validation_pred_path(model: str, dataset: str, root: Path) -> Path:
    return root / "artifacts" / "raw" / "peruser_metrics" / "idrec" / model / "validation" / f"{dataset}_predictions.jsonl"


def format_optional_path(template: str | None, dataset: str, model: str, root: Path) -> Path | None:
    if not template:
        return None
    return root / template.format(dataset=dataset, model=model)


def append_missing_training_positives(df: pd.DataFrame) -> pd.DataFrame:
    """Append diagnostic-only positives for train users missing the target.

    This is intentionally restricted to the training split. Evaluation never
    appends the target, so candidate oracle metrics remain meaningful.
    """
    train = df[df["split"] == "train"]
    missing_users = [
        reviewer_id
        for reviewer_id, group in train.groupby("reviewer_id", sort=False)
        if int(group["label"].max()) == 0
    ]
    if not missing_users:
        return df

    rows = []
    numeric_cols = feature_columns(df)
    for reviewer_id in missing_users:
        group = train[train["reviewer_id"] == reviewer_id]
        if group.empty:
            continue
        base_row = group.iloc[0].copy()
        target = str(base_row["target_asin"])
        base_row["candidate_asin"] = target
        base_row["label"] = 1
        for col in numeric_cols:
            if col in HISTORY_ROUTER_FEATURES:
                continue
            if col.endswith("_rank") or col in {"base_rank", "recent_anchor_best_pos", "recent_anchor_best_rank"}:
                base_row[col] = DEFAULT_MISSING_RANK
            else:
                base_row[col] = 0.0
        rows.append(base_row)
    if not rows:
        return df
    out = pd.concat([df, pd.DataFrame(rows)], ignore_index=True)
    logger.warning(
        "Appended %d synthetic training positives for diagnostic missing-target policy",
        len(rows),
    )
    return out


def apply_missing_target_policy(df: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    if args.missing_target_policy == "append_positive_for_training":
        return append_missing_training_positives(df)
    return df


def compute_search_evidence(df: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    """Compute fixed, nonnegative, per-user normalized search evidence.

    This evidence is used by reviewer-safe scorer variants. It is never fitted
    as an MLP output; the learned model can only control it through a gate or a
    single scalar beta in the fixed-search ablation.
    """
    if "search_evidence" in df.columns:
        return df

    mode = args.search_evidence_mode
    if mode == "full":
        mode = "rrf_with_agreement"

    if mode in {"rrf", "rrf_with_agreement"}:
        rank_cols = EVIDENCE_RANK_COLS
        agreement_cols = EVIDENCE_AGREEMENT_COLS
    elif mode == "pos1_title":
        rank_cols = ["pos1_rank"]
        agreement_cols = []
    elif mode == "pos1_field":
        rank_cols = ["field_pos1_best_rank"]
        agreement_cols = []
    elif mode == "recent5_rrf_title":
        rank_cols = ["recent5_rank"]
        agreement_cols = []
    elif mode == "recent5_rrf_field":
        rank_cols = ["field_recent_best_rank"]
        agreement_cols = []
    elif mode == "source_agreement_only":
        rank_cols = []
        agreement_cols = [
            "multi_pos1_hit_count",
            "multi_recent_hit_count",
            "multi_search_hit_count",
            "recent_anchor_hit_count",
            "field_pos1_hit_count",
            "field_recent_hit_count",
            "field_search_hit_count",
        ]
    else:
        raise ValueError(f"Unknown search_evidence_mode: {args.search_evidence_mode}")

    raw = np.zeros(len(df), dtype="float32")
    for col in rank_cols:
        if col in df.columns:
            raw += rrf_from_rank(df[col], args.rrf_k)

    if mode in {"rrf_with_agreement", "source_agreement_only"}:
        unit = 1.0 / (float(args.rrf_k) + 1.0)
        for col in agreement_cols:
            if col in df.columns:
                vals = pd.to_numeric(df[col], errors="coerce").fillna(0.0).astype("float32")
                raw += (unit * np.minimum(vals.to_numpy(dtype="float32"), 5.0) / 5.0).astype("float32")

    out = df.copy()
    out["search_evidence_raw"] = raw.astype("float32")

    if args.normalize_search_evidence == "none":
        evidence = raw
    elif args.normalize_search_evidence == "max":
        denom = out.groupby("reviewer_id")["search_evidence_raw"].transform("max").to_numpy(dtype="float32")
        evidence = np.divide(raw, denom, out=np.zeros_like(raw), where=denom > 0)
    elif args.normalize_search_evidence == "minmax":
        grouped = out.groupby("reviewer_id")["search_evidence_raw"]
        minv = grouped.transform("min").to_numpy(dtype="float32")
        maxv = grouped.transform("max").to_numpy(dtype="float32")
        denom = maxv - minv
        evidence = np.divide(raw - minv, denom, out=np.zeros_like(raw), where=denom > 0)
    else:
        raise ValueError(f"Unknown normalize_search_evidence: {args.normalize_search_evidence}")

    evidence = np.clip(evidence, 0.0, 1.0).astype("float32")
    if args.scorer == "random_search_evidence":
        rng = np.random.default_rng(args.seed)
        randomized = np.zeros_like(evidence)
        for _, idx in out.groupby("reviewer_id", sort=False).groups.items():
            idx_arr = np.asarray(list(idx), dtype=np.int64)
            vals = evidence[idx_arr].copy()
            rng.shuffle(vals)
            randomized[idx_arr] = vals
        evidence = randomized
    out["search_evidence"] = evidence
    return out


def coverage_summary(df: pd.DataFrame, split: str) -> dict:
    work = df[df["split"] == split] if "split" in df.columns else df
    if work.empty:
        return {
            f"{split}_users": 0,
            f"{split}_users_with_target": 0,
            f"{split}_candidate_miss_users": 0,
            f"{split}_candidate_oracle": 0.0,
        }
    per_user = work.groupby("reviewer_id")["label"].max()
    covered = int((per_user > 0).sum())
    total = int(len(per_user))
    return {
        f"{split}_users": total,
        f"{split}_users_with_target": covered,
        f"{split}_candidate_miss_users": total - covered,
        f"{split}_candidate_oracle": float(covered / total) if total else 0.0,
    }


def candidate_cache_path(
    dataset: str,
    model: str,
    split_name: str,
    args: argparse.Namespace,
    search_field_sets: Sequence[Sequence[str]],
) -> Optional[Path]:
    if not args.candidate_cache_dir:
        return None
    field_label = "__".join(field_set_label(fields) for fields in search_field_sets) or "title"
    safe_field_label = re.sub(r"[^A-Za-z0-9_.-]+", "_", field_label)
    candidate_sources = normalize_candidate_search_sources(
        getattr(args, "candidate_search_sources", None)
    )
    source_suffix = ""
    if candidate_sources != DEFAULT_CANDIDATE_SEARCH_SOURCES:
        source_label = candidate_search_source_label(candidate_sources)
        safe_source_label = re.sub(r"[^A-Za-z0-9_.-]+", "_", source_label)
        source_suffix = f"_cand{safe_source_label}"
    name = (
        f"v2_{args.protocol}_{dataset}_{model}_{split_name}"
        f"_base{args.base_depth}_search{args.search_depth}_pop{args.popular_depth}"
        f"_max{args.max_candidates}_{safe_field_label}{source_suffix}.pkl"
    )
    return Path(args.candidate_cache_dir) / name


def build_train_eval_frame(
    dataset: str,
    model: str,
    cfg: SearchExplainabilityConfig,
    args: argparse.Namespace,
) -> pd.DataFrame:
    search_field_sets = [parse_field_set(spec) for spec in args.search_field_sets]
    candidate_search_sources = normalize_candidate_search_sources(
        getattr(args, "candidate_search_sources", None)
    )
    cache_path = candidate_cache_path(dataset, model, "train_valid", args, search_field_sets)
    if cache_path is not None and cache_path.exists() and not args.refresh_candidate_cache:
        logger.info("Loading candidate cache: %s", cache_path)
        return pd.read_pickle(cache_path)

    if args.protocol == "user_holdout":
        candidates = build_user_candidate_rows(
            dataset=dataset,
            model=model,
            cfg=cfg,
            aux_models=[],
            search_depth=args.search_depth,
            base_depth=args.base_depth,
            popular_depth=args.popular_depth,
            max_candidates=args.max_candidates,
            search_field_sets=search_field_sets,
            candidate_search_sources=candidate_search_sources,
        )
        split = split_users(
            candidates,
            seed=args.seed,
            train_frac=args.train_frac,
            valid_frac=args.valid_frac,
        )
        candidates["split"] = candidates["reviewer_id"].map(split)
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            candidates.to_pickle(cache_path)
            logger.info("Wrote candidate cache: %s", cache_path)
        return candidates

    val_pred_path = format_optional_path(
        args.validation_pred_path,
        dataset=dataset,
        model=model,
        root=cfg.root,
    ) or default_validation_pred_path(model, dataset, cfg.root)
    if not val_pred_path.exists():
        raise FileNotFoundError(
            f"Validation predictions are required for official_validation: {val_pred_path}"
        )

    train_valid = build_user_candidate_rows(
        dataset=dataset,
        model=model,
        cfg=cfg,
        aux_models=[],
        search_depth=args.search_depth,
        base_depth=args.base_depth,
        popular_depth=args.popular_depth,
        max_candidates=args.max_candidates,
        search_field_sets=search_field_sets,
        candidate_search_sources=candidate_search_sources,
        prediction_split="validation",
        pred_path=val_pred_path,
    )
    split = split_users(
        train_valid,
        seed=args.seed,
        train_frac=args.train_frac,
        valid_frac=1.0 - args.train_frac,
    )
    train_valid["split"] = train_valid["reviewer_id"].map(
        lambda rid: "train" if split.get(rid) == "train" else "valid"
    )
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        train_valid.to_pickle(cache_path)
        logger.info("Wrote candidate cache: %s", cache_path)
    return train_valid


def build_test_frame(
    dataset: str,
    model: str,
    cfg: SearchExplainabilityConfig,
    args: argparse.Namespace,
    train_eval: pd.DataFrame,
) -> pd.DataFrame:
    if args.protocol == "user_holdout":
        return train_eval[train_eval["split"] == "test"].copy()

    search_field_sets = [parse_field_set(spec) for spec in args.search_field_sets]
    candidate_search_sources = normalize_candidate_search_sources(
        getattr(args, "candidate_search_sources", None)
    )
    cache_path = candidate_cache_path(dataset, model, "test", args, search_field_sets)
    if cache_path is not None and cache_path.exists() and not args.refresh_candidate_cache:
        logger.info("Loading candidate cache: %s", cache_path)
        return pd.read_pickle(cache_path)

    test_pred_path = format_optional_path(
        args.test_pred_path,
        dataset=dataset,
        model=model,
        root=cfg.root,
    )
    test = build_user_candidate_rows(
        dataset=dataset,
        model=model,
        cfg=cfg,
        aux_models=[],
        search_depth=args.search_depth,
        base_depth=args.base_depth,
        popular_depth=args.popular_depth,
        max_candidates=args.max_candidates,
        search_field_sets=search_field_sets,
        candidate_search_sources=candidate_search_sources,
        prediction_split="test",
        pred_path=test_pred_path,
    )
    test["split"] = "test"
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        test.to_pickle(cache_path)
        logger.info("Wrote candidate cache: %s", cache_path)
    return test


class Standardizer:
    def __init__(self, columns: Sequence[str]) -> None:
        self.columns = list(columns)
        self.mean: np.ndarray | None = None
        self.std: np.ndarray | None = None

    def fit(self, df: pd.DataFrame) -> "Standardizer":
        arr = df[self.columns].fillna(0.0).astype("float32").to_numpy()
        self.mean = arr.mean(axis=0)
        self.std = arr.std(axis=0)
        self.std[self.std < 1e-6] = 1.0
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if self.mean is None or self.std is None:
            raise RuntimeError("Standardizer is not fitted")
        arr = df[self.columns].fillna(0.0).astype("float32").to_numpy()
        return ((arr - self.mean) / self.std).astype("float32")


def build_groups(df: pd.DataFrame) -> Dict[str, np.ndarray]:
    groups = {}
    for reviewer_id, group in df.groupby("reviewer_id", sort=False):
        groups[str(reviewer_id)] = group.index.to_numpy(dtype=np.int64)
    return groups


def make_listwise_arrays(
    df: pd.DataFrame,
    groups: Dict[str, np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build padded user-candidate tensors for listwise softmax training."""
    usable_groups: List[Tuple[np.ndarray, int]] = []
    max_len = 0
    for idx in groups.values():
        labels = df.loc[idx, "label"].to_numpy(dtype=np.int8)
        pos = np.flatnonzero(labels == 1)
        if len(pos) == 0 or len(idx) < 2:
            continue
        usable_groups.append((idx, int(pos[0])))
        max_len = max(max_len, len(idx))

    if not usable_groups:
        return (
            np.zeros((0, 0), dtype=np.int64),
            np.zeros((0, 0), dtype=bool),
            np.zeros((0,), dtype=np.int64),
        )

    group_idx = np.zeros((len(usable_groups), max_len), dtype=np.int64)
    group_mask = np.zeros((len(usable_groups), max_len), dtype=bool)
    pos_col = np.zeros((len(usable_groups),), dtype=np.int64)
    for row, (idx, pos) in enumerate(usable_groups):
        group_idx[row, :len(idx)] = idx
        group_mask[row, :len(idx)] = True
        pos_col[row] = pos
    return group_idx, group_mask, pos_col


def make_pair_indices(
    df: pd.DataFrame,
    groups: Dict[str, np.ndarray],
    neg_per_pos: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    pos_indices: List[int] = []
    neg_indices: List[int] = []
    hard_cols = existing_cols(
        df,
        [
            "base_rrf",
            "multi_search_rrf",
            "search_rrf_sum",
            "recent_anchor_recency_rrf_sum",
            "candidate_recent_title_jaccard_max",
        ],
    )
    for idx in groups.values():
        labels = df.loc[idx, "label"].to_numpy(dtype=np.int8)
        positives = idx[labels == 1]
        negatives = idx[labels == 0]
        if len(positives) == 0 or len(negatives) == 0:
            continue
        pos = int(positives[0])
        weights = None
        if hard_cols:
            hard = df.loc[negatives, hard_cols].fillna(0.0).astype("float32").sum(axis=1).to_numpy()
            hard = np.maximum(hard, 0.0)
            if hard.sum() > 0:
                weights = hard / hard.sum()
        replace = len(negatives) < neg_per_pos
        sampled = rng.choice(negatives, size=min(neg_per_pos, len(negatives)) if not replace else neg_per_pos,
                             replace=replace, p=weights)
        pos_indices.extend([pos] * len(sampled))
        neg_indices.extend([int(n) for n in sampled])
    return np.array(pos_indices, dtype=np.int64), np.array(neg_indices, dtype=np.int64)


def import_torch():
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is required for search_gated_ranker. Run inside the BSARec/Docker environment."
        ) from exc
    return torch, nn, F


def make_model(
    n_base: int,
    n_search: int,
    n_gate: int,
    n_other: int,
    hidden: int,
    dropout: float,
    base_prior_weight: float,
    freeze_base_prior_weight: bool,
    scorer: str,
):
    torch, nn, _ = import_torch()

    def make_score_tower(n_in: int):
        if scorer == "gated_linear":
            layer = nn.Linear(n_in, 1)
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
            return layer
        if scorer == "gated_mlp":
            tower = nn.Sequential(
                nn.Linear(n_in, hidden),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, 1),
            )
            nn.init.zeros_(tower[-1].weight)
            nn.init.zeros_(tower[-1].bias)
            return tower
        if scorer == "gated_mlp_other":
            tower = nn.Sequential(
                nn.Linear(n_in, hidden),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, 1),
            )
            nn.init.zeros_(tower[-1].weight)
            nn.init.zeros_(tower[-1].bias)
            return tower
        if scorer in FIXED_EVIDENCE_SCORERS:
            tower = nn.Sequential(
                nn.Linear(n_in, hidden),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, 1),
            )
            nn.init.zeros_(tower[-1].weight)
            nn.init.zeros_(tower[-1].bias)
            return tower
        raise ValueError(f"Unknown scorer: {scorer}")

    class SearchGatedRanker(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.scorer = scorer
            self.base = (
                make_score_tower(n_base)
                if scorer not in {"base_prior_only", "scalar_w", "two_scalar", "linear_gate"}
                else None
            )
            self.search = (
                make_score_tower(n_search)
                if scorer in {"gated_linear", "gated_mlp", "gated_mlp_other"}
                else None
            )
            self.concat = (
                make_score_tower(n_base + n_search)
                if scorer == "concat_mlp_baseline"
                else None
            )
            self.other = (
                make_score_tower(n_other)
                if scorer in {"gated_linear", "gated_mlp", "gated_mlp_other"} and n_other > 0
                else None
            )
            # search_beta_raw init: 0.0 for fixed_search_no_gate (delta_base protects base
            # signal); -1.0 for scalar_w/two_scalar (softplus(-1)≈0.31, below base_score_norm
            # of rank-50 ≈0.5, so base top items are protected while gradient can still flow).
            _search_init = -1.0 if scorer in {"scalar_w", "two_scalar"} else 0.0
            self.search_beta_raw = (
                nn.Parameter(torch.tensor(_search_init, dtype=torch.float32))
                if scorer in {"fixed_search_no_gate", "scalar_w", "two_scalar"}
                else None
            )
            base_prior = torch.tensor(float(base_prior_weight), dtype=torch.float32)
            if freeze_base_prior_weight:
                self.register_buffer("base_prior_scale", base_prior)
            else:
                self.base_prior_scale = nn.Parameter(base_prior)
            if scorer == "linear_gate":
                self.gate = nn.Linear(n_gate, 1)
                nn.init.zeros_(self.gate.weight)
                nn.init.zeros_(self.gate.bias)
            elif uses_gate(scorer):
                self.gate = nn.Sequential(
                    nn.Linear(n_gate, hidden),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden, 1),
                )
            else:
                self.gate = None

        def forward(self, xb, xs, xg, base_prior=None, xo=None, search_evidence=None):
            if base_prior is None:
                base_prior = xb.new_zeros((xb.shape[0],))
            if search_evidence is None:
                search_evidence = xb.new_zeros((xb.shape[0],))

            if self.gate is None:
                gate = xb.new_zeros((xb.shape[0],))
            else:
                gate = torch.sigmoid(self.gate(xg)).squeeze(-1)

            score = self.base_prior_scale * base_prior
            if self.scorer == "base_prior_only":
                return score, gate
            if self.scorer == "concat_mlp_baseline":
                return score + self.concat(torch.cat([xb, xs], dim=-1)).squeeze(-1), gate

            base_score = self.base(xb).squeeze(-1) if self.base is not None else 0.0
            score = score + base_score

            if self.scorer in {"base_plus_delta"}:
                return score, gate
            if self.scorer == "fixed_search_no_gate":
                beta = torch.nn.functional.softplus(self.search_beta_raw)
                return score + beta * search_evidence, gate
            if self.scorer in {"scalar_w", "two_scalar"}:
                beta = torch.nn.functional.softplus(self.search_beta_raw)
                return score + beta * search_evidence, gate
            if self.scorer in GATED_FIXED_EVIDENCE_SCORERS:
                return score + gate * search_evidence, gate

            search_score = self.search(xs).squeeze(-1)
            score = score + gate * search_score
            if base_prior is not None:
                score = score
            if self.other is not None and xo is not None:
                score = score + self.other(xo).squeeze(-1)
            return score, gate

    return SearchGatedRanker()


def tensorize(df: pd.DataFrame, columns: Sequence[str], standardizer: Standardizer):
    torch, _, _ = import_torch()
    return torch.from_numpy(standardizer.transform(df[columns]))


def gate_cost_from_tensors(gate, mask, evidence, args: argparse.Namespace, cost_lambda: float):
    if args.scorer == "normalized_search_gate_no_cost" or float(cost_lambda) == 0.0:
        return gate.sum() * 0.0
    if args.scorer in LEGACY_SCORERS:
        return gate[mask].mean() if mask.any() else gate.sum() * 0.0
    if args.gate_cost_mode == "mean_gate":
        return gate[mask].mean() if mask.any() else gate.sum() * 0.0

    search_mask = mask & (evidence > 0)
    if not bool(search_mask.any()):
        return gate.sum() * 0.0
    if args.gate_cost_mode == "search_candidates_mean_gate":
        return gate[search_mask].mean()
    if args.gate_cost_mode == "effective_contribution":
        return (gate[search_mask] * evidence[search_mask]).mean()
    raise ValueError(f"Unknown gate_cost_mode: {args.gate_cost_mode}")


def train_listwise_epoch(
    model,
    tensors: Dict[str, object],
    group_idx_np: np.ndarray,
    group_mask_np: np.ndarray,
    pos_col_np: np.ndarray,
    optimizer,
    cost_lambda: float,
    args: argparse.Namespace,
    rng: np.random.Generator,
) -> float:
    torch, _, F = import_torch()
    device = torch.device(args.device)
    order = rng.permutation(len(group_idx_np))
    total_loss = 0.0
    total_groups = 0
    model.train()
    for start in range(0, len(order), args.batch_size):
        batch = order[start:start + args.batch_size]
        idx = torch.as_tensor(group_idx_np[batch], dtype=torch.long, device=device)
        mask = torch.as_tensor(group_mask_np[batch], dtype=torch.bool, device=device)
        target_col = torch.as_tensor(pos_col_np[batch], dtype=torch.long, device=device)
        flat = idx.reshape(-1)
        score, gate = model(
            tensors["xb"][flat],
            tensors["xs"][flat],
            tensors["xg"][flat],
            tensors["base_prior"][flat],
            tensors["xo"][flat] if tensors["xo"] is not None else None,
            tensors["search_evidence"][flat],
        )
        score = score.reshape(idx.shape).masked_fill(~mask, -1e9)
        gate = gate.reshape(idx.shape)
        evidence = tensors["search_evidence"][flat].reshape(idx.shape)
        rank_loss = F.cross_entropy(score, target_col)
        gate_cost = gate_cost_from_tensors(gate, mask, evidence, args, cost_lambda)
        loss = rank_loss + float(cost_lambda) * gate_cost
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        total_loss += float(loss.detach().cpu()) * len(batch)
        total_groups += len(batch)
    return total_loss / max(total_groups, 1)


def train_pairwise_epoch(
    model,
    tensors: Dict[str, object],
    pos_idx: np.ndarray,
    neg_idx: np.ndarray,
    optimizer,
    cost_lambda: float,
    args: argparse.Namespace,
    rng: np.random.Generator,
) -> float:
    torch, _, F = import_torch()
    device = torch.device(args.device)
    order = rng.permutation(len(pos_idx))
    total_loss = 0.0
    total_pairs = 0
    model.train()
    for start in range(0, len(pos_idx), args.batch_size):
        batch = order[start:start + args.batch_size]
        p = torch.as_tensor(pos_idx[batch], dtype=torch.long, device=device)
        n = torch.as_tensor(neg_idx[batch], dtype=torch.long, device=device)
        pos_score, pos_gate = model(
            tensors["xb"][p],
            tensors["xs"][p],
            tensors["xg"][p],
            tensors["base_prior"][p],
            tensors["xo"][p] if tensors["xo"] is not None else None,
            tensors["search_evidence"][p],
        )
        neg_score, neg_gate = model(
            tensors["xb"][n],
            tensors["xs"][n],
            tensors["xg"][n],
            tensors["base_prior"][n],
            tensors["xo"][n] if tensors["xo"] is not None else None,
            tensors["search_evidence"][n],
        )
        rank_loss = F.softplus(-(pos_score - neg_score)).mean()
        pair_gate = torch.cat([pos_gate, neg_gate], dim=0)
        pair_evidence = torch.cat([tensors["search_evidence"][p], tensors["search_evidence"][n]], dim=0)
        pair_mask = torch.ones_like(pair_gate, dtype=torch.bool)
        gate_cost = gate_cost_from_tensors(pair_gate, pair_mask, pair_evidence, args, cost_lambda)
        loss = rank_loss + float(cost_lambda) * gate_cost
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        total_loss += float(loss.detach().cpu()) * len(batch)
        total_pairs += len(batch)
    return total_loss / max(total_pairs, 1)


def train_one_model(
    df: pd.DataFrame,
    base_cols: Sequence[str],
    search_cols: Sequence[str],
    gate_cols: Sequence[str],
    other_cols: Sequence[str],
    args: argparse.Namespace,
    cost_lambda: float,
) -> Tuple[object, Dict[str, Standardizer], Dict[str, np.ndarray]]:
    torch, _, F = import_torch()
    device = torch.device(args.device)

    train_df = df[df["split"] == "train"].copy()
    train_df = train_df.reset_index(drop=True)
    train_groups = build_groups(train_df)
    if args.objective == "listwise":
        group_idx_np, group_mask_np, pos_col_np = make_listwise_arrays(train_df, train_groups)
        if len(group_idx_np) == 0:
            raise RuntimeError("No positive candidate groups available for listwise training")
        unit_count = len(group_idx_np)
        pos_idx = neg_idx = None
    else:
        pos_idx, neg_idx = make_pair_indices(
            train_df,
            train_groups,
            neg_per_pos=args.neg_per_pos,
            seed=args.seed,
        )
        if len(pos_idx) == 0:
            raise RuntimeError("No positive candidate pairs available for pairwise training")
        unit_count = len(pos_idx)
        group_idx_np = group_mask_np = pos_col_np = None

    stds = {
        "base": Standardizer(base_cols).fit(train_df),
        "search": Standardizer(search_cols).fit(train_df),
        "gate": Standardizer(gate_cols).fit(train_df),
    }
    if other_cols:
        stds["other"] = Standardizer(other_cols).fit(train_df)

    xb = tensorize(train_df, base_cols, stds["base"]).to(device)
    xs = tensorize(train_df, search_cols, stds["search"]).to(device)
    xg = tensorize(train_df, gate_cols, stds["gate"]).to(device)
    xo = tensorize(train_df, other_cols, stds["other"]).to(device) if other_cols else None
    _base_prior_col = getattr(args, "base_prior_col", "base_rrf")
    base_prior = torch.from_numpy(
        train_df[_base_prior_col].fillna(0.0).astype("float32").to_numpy()
    ).to(device)
    search_evidence = torch.from_numpy(
        train_df.get("search_evidence", pd.Series(0.0, index=train_df.index))
        .fillna(0.0)
        .astype("float32")
        .to_numpy()
    ).to(device)

    model = make_model(
        n_base=len(base_cols),
        n_search=len(search_cols),
        n_gate=len(gate_cols),
        n_other=len(other_cols),
        hidden=args.hidden,
        dropout=args.dropout,
        base_prior_weight=args.base_prior_weight,
        freeze_base_prior_weight=args.freeze_base_prior_weight or args.scorer == "scalar_w",
        scorer=args.scorer,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    rng = np.random.default_rng(args.seed)
    best_state = None
    best_valid = -1.0
    stale = 0
    train_user_count = train_df["reviewer_id"].nunique()
    train_covered_count = int((train_df.groupby("reviewer_id")["label"].max() > 0).sum())
    tensors = {
        "xb": xb,
        "xs": xs,
        "xg": xg,
        "xo": xo,
        "base_prior": base_prior,
        "search_evidence": search_evidence,
    }

    for epoch in range(1, args.epochs + 1):
        if args.objective == "listwise":
            epoch_loss = train_listwise_epoch(
                model,
                tensors,
                group_idx_np,
                group_mask_np,
                pos_col_np,
                opt,
                cost_lambda,
                args,
                rng,
            )
        else:
            epoch_loss = train_pairwise_epoch(
                model,
                tensors,
                pos_idx,
                neg_idx,
                opt,
                cost_lambda,
                args,
                rng,
            )

        if epoch % args.eval_every == 0 or epoch == args.epochs:
            scored_valid = score_dataframe(
                model=model,
                df=df[df["split"] == "valid"].copy(),
                base_cols=base_cols,
                search_cols=search_cols,
                gate_cols=gate_cols,
                other_cols=other_cols,
                stds=stds,
                batch_size=args.score_batch_size,
                device=args.device,
                base_prior_col=_base_prior_col,
            )
            valid_metrics = evaluate_score(scored_valid, "gated_score", args.policy, args.k)
            valid_ndcg = valid_metrics[f"ndcg@{args.k}"]
            logger.info(
                "objective=%s lambda=%s epoch=%d loss=%.5f valid_recall=%.4f valid_ndcg=%.4f gate=%.4f base_scale=%.4f",
                args.objective,
                cost_lambda,
                epoch,
                epoch_loss,
                valid_metrics[f"recall@{args.k}"],
                valid_ndcg,
                scored_valid["search_gate"].mean(),
                float(model.base_prior_scale.detach().cpu()),
            )
            if valid_ndcg > best_valid:
                best_valid = valid_ndcg
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                stale = 0
            else:
                stale += 1
                if stale >= args.patience:
                    break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, stds, {
        "train_units": np.array([unit_count], dtype=np.int64),
        "train_users": np.array([train_user_count], dtype=np.int64),
        "train_users_with_target": np.array([train_covered_count], dtype=np.int64),
        "skipped_train_users": np.array([train_user_count - train_covered_count], dtype=np.int64),
    }


def score_dataframe(
    model,
    df: pd.DataFrame,
    base_cols: Sequence[str],
    search_cols: Sequence[str],
    gate_cols: Sequence[str],
    other_cols: Sequence[str],
    stds: Dict[str, Standardizer],
    batch_size: int,
    device: str,
    base_prior_col: str = "base_rrf",
) -> pd.DataFrame:
    torch, _, _ = import_torch()
    dev = torch.device(device)
    model.eval()
    xb = tensorize(df, base_cols, stds["base"])
    xs = tensorize(df, search_cols, stds["search"])
    xg = tensorize(df, gate_cols, stds["gate"])
    xo = tensorize(df, other_cols, stds["other"]) if other_cols else None
    base_prior = torch.from_numpy(
        df[base_prior_col].fillna(0.0).astype("float32").to_numpy()
    )
    search_evidence = torch.from_numpy(
        df.get("search_evidence", pd.Series(0.0, index=df.index))
        .fillna(0.0)
        .astype("float32")
        .to_numpy()
    )
    scores = []
    gates = []
    with torch.no_grad():
        for start in range(0, len(df), batch_size):
            end = min(start + batch_size, len(df))
            score, gate = model(
                xb[start:end].to(dev),
                xs[start:end].to(dev),
                xg[start:end].to(dev),
                base_prior[start:end].to(dev),
                xo[start:end].to(dev) if xo is not None else None,
                search_evidence[start:end].to(dev),
            )
            scores.append(score.cpu().numpy())
            gates.append(gate.cpu().numpy())
    out = df.copy()
    out["gated_score"] = np.concatenate(scores).astype("float32") if scores else []
    out["search_gate"] = np.concatenate(gates).astype("float32") if gates else []
    out["search_contribution"] = (
        out["search_gate"].astype("float32")
        * out.get("search_evidence", pd.Series(0.0, index=out.index)).astype("float32")
    )
    return out


def evaluate_gate_usage(df: pd.DataFrame, gate_threshold: float) -> dict:
    per_user = df.groupby("reviewer_id")["search_gate"].agg(["mean", "max"])
    return {
        "mean_candidate_gate": float(df["search_gate"].mean()) if len(df) else 0.0,
        "mean_user_gate": float(per_user["mean"].mean()) if len(per_user) else 0.0,
        "active_user_frac": float((per_user["max"] >= gate_threshold).mean()) if len(per_user) else 0.0,
    }


def safe_corr(a: pd.Series, b: pd.Series) -> float:
    a = pd.to_numeric(a, errors="coerce").fillna(0.0)
    b = pd.to_numeric(b, errors="coerce").fillna(0.0)
    if len(a) < 2 or float(a.std()) == 0.0 or float(b.std()) == 0.0:
        return 0.0
    return float(a.corr(b))


def evaluate_gate_diagnostics(df: pd.DataFrame) -> dict:
    if df.empty or "search_gate" not in df.columns:
        return {}
    evidence = df.get("search_evidence", pd.Series(0.0, index=df.index)).astype("float32")
    gate = df["search_gate"].astype("float32")
    contribution = df.get("search_contribution", gate * evidence).astype("float32")

    search_mask = evidence > 0
    non_search_mask = ~search_mask
    pos1_mask = (
        (df["pos1_rank"] < DEFAULT_MISSING_RANK) if "pos1_rank" in df.columns
        else pd.Series(False, index=df.index)
    )
    recent_mask = (
        (df["recent5_rank"] < DEFAULT_MISSING_RANK) if "recent5_rank" in df.columns
        else pd.Series(False, index=df.index)
    )
    multi_mask = (
        (df["multi_search_hit_count"] >= 2) if "multi_search_hit_count" in df.columns
        else pd.Series(False, index=df.index)
    )
    base_mask = (
        (df["base_rank"] < DEFAULT_MISSING_RANK) if "base_rank" in df.columns
        else pd.Series(False, index=df.index)
    )
    base_only_mask = base_mask & non_search_mask
    search_only_mask = search_mask & ~base_mask
    base_search_mask = base_mask & search_mask

    def masked_mean(values: pd.Series, mask: pd.Series) -> float:
        return float(values[mask].mean()) if bool(mask.any()) else 0.0

    def add_mask_stats(out: dict, prefix: str, mask: pd.Series) -> None:
        out[f"n_{prefix}_candidates"] = int(mask.sum()) if len(mask) else 0
        out[f"mean_gate_{prefix}_candidates"] = masked_mean(gate, mask)
        out[f"mean_evidence_{prefix}_candidates"] = masked_mean(evidence, mask)
        out[f"mean_contribution_{prefix}_candidates"] = masked_mean(contribution, mask)

    out = {
        "mean_gate_all_candidates": float(gate.mean()) if len(gate) else 0.0,
        "mean_gate_search_candidates": masked_mean(gate, search_mask),
        "mean_gate_non_search_candidates": masked_mean(gate, non_search_mask),
        "mean_gate_pos1_candidates": masked_mean(gate, pos1_mask),
        "mean_gate_recent5_rrf_candidates": masked_mean(gate, recent_mask),
        "mean_gate_multi_source_candidates": masked_mean(gate, multi_mask),
        "corr_search_evidence_gate": safe_corr(evidence, gate),
        "corr_search_evidence_contribution": safe_corr(evidence, contribution),
        "mean_search_evidence": float(evidence.mean()) if len(evidence) else 0.0,
        "mean_search_contribution": float(contribution.mean()) if len(contribution) else 0.0,
    }
    add_mask_stats(out, "base_only", base_only_mask)
    add_mask_stats(out, "search_only", search_only_mask)
    add_mask_stats(out, "base_search", base_search_mask)
    add_mask_stats(out, "pos1", pos1_mask)
    add_mask_stats(out, "recent5_rrf", recent_mask)
    add_mask_stats(out, "multi_source", multi_mask)
    return out


def add_recovery_damage_metrics(row: dict, df: pd.DataFrame, args: argparse.Namespace) -> None:
    base_hits = evaluate_with_policy(df, "base_rrf", "base_only", args.k)
    proposed_hits = evaluate_with_policy(df, "gated_score", args.policy, args.k)
    merged = base_hits.merge(
        proposed_hits,
        on="reviewer_id",
        suffixes=("_base", "_proposed"),
        how="inner",
    )
    if merged.empty:
        row[f"base_hit_users@{args.k}"] = 0
        row[f"base_miss_users@{args.k}"] = 0
        row[f"recovered_users@{args.k}"] = 0
        row[f"damaged_users@{args.k}"] = 0
        row[f"recovery@{args.k}"] = 0.0
        row[f"damage@{args.k}"] = 0.0
        row[f"conditional_recovery@{args.k}"] = 0.0
        row[f"conditional_damage@{args.k}"] = 0.0
        return

    base_hit = merged["hit_base"] > 0
    proposed_hit = merged["hit_proposed"] > 0
    base_miss = ~base_hit
    recovered = base_miss & proposed_hit
    damaged = base_hit & ~proposed_hit
    n_users = int(len(merged))
    n_base_hit = int(base_hit.sum())
    n_base_miss = int(base_miss.sum())
    n_recovered = int(recovered.sum())
    n_damaged = int(damaged.sum())
    row[f"base_hit_users@{args.k}"] = n_base_hit
    row[f"base_miss_users@{args.k}"] = n_base_miss
    row[f"recovered_users@{args.k}"] = n_recovered
    row[f"damaged_users@{args.k}"] = n_damaged
    row[f"recovery@{args.k}"] = float(n_recovered / n_users) if n_users else 0.0
    row[f"damage@{args.k}"] = float(n_damaged / n_users) if n_users else 0.0
    row[f"conditional_recovery@{args.k}"] = (
        float(n_recovered / n_base_miss) if n_base_miss else 0.0
    )
    row[f"conditional_damage@{args.k}"] = (
        float(n_damaged / n_base_hit) if n_base_hit else 0.0
    )


def add_subset_metrics(row: dict, df: pd.DataFrame, args: argparse.Namespace) -> None:
    covered_users = set(
        df.groupby("reviewer_id")["label"].max().loc[lambda s: s > 0].index
    )
    all_users = set(df["reviewer_id"].unique())
    miss_users = all_users - covered_users

    def eval_subset(users: set, prefix: str) -> None:
        if not users:
            row[f"{prefix}_n_users"] = 0
            row[f"{prefix}_recall@{args.k}"] = 0.0
            row[f"{prefix}_ndcg@{args.k}"] = 0.0
            row[f"{prefix}_base_recall@{args.k}"] = 0.0
            row[f"{prefix}_base_ndcg@{args.k}"] = 0.0
            row[f"{prefix}_delta_recall@{args.k}"] = 0.0
            return
        subset = df[df["reviewer_id"].isin(users)]
        base = evaluate_score(subset, "base_rrf", "base_only", args.k)
        proposed = evaluate_score(subset, "gated_score", args.policy, args.k)
        row[f"{prefix}_n_users"] = int(subset["reviewer_id"].nunique())
        row[f"{prefix}_recall@{args.k}"] = proposed[f"recall@{args.k}"]
        row[f"{prefix}_ndcg@{args.k}"] = proposed[f"ndcg@{args.k}"]
        row[f"{prefix}_base_recall@{args.k}"] = base[f"recall@{args.k}"]
        row[f"{prefix}_base_ndcg@{args.k}"] = base[f"ndcg@{args.k}"]
        row[f"{prefix}_delta_recall@{args.k}"] = (
            proposed[f"recall@{args.k}"] - base[f"recall@{args.k}"]
        )

    eval_subset(covered_users, "covered")
    eval_subset(miss_users, "miss")


def user_searchability_scores(df: pd.DataFrame) -> pd.Series:
    user_features = df.groupby("reviewer_id", sort=False).first()
    adj = user_features.get(
        "recent5_adjacent_bm25_link_rate@20",
        pd.Series(0.0, index=user_features.index),
    ).astype("float32")
    jac = user_features.get(
        "recent5_last_to_prev_title_jaccard_mean",
        pd.Series(0.0, index=user_features.index),
    ).astype("float32")
    leaf = user_features.get(
        "recent5_leaf_top_share",
        pd.Series(0.0, index=user_features.index),
    ).astype("float32")
    brand = user_features.get(
        "recent5_brand_top_share",
        pd.Series(0.0, index=user_features.index),
    ).astype("float32")
    score = (
        0.40 * np.minimum(adj * 3.0, 1.0)
        + 0.30 * np.minimum(jac * 5.0, 1.0)
        + 0.20 * leaf
        + 0.10 * brand
    )
    return pd.Series(score.to_numpy(dtype="float32"), index=user_features.index, name="searchability_score")


def evaluate_user_hits(df: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    base_hits = evaluate_with_policy(df, "base_rrf", "base_only", args.k)
    proposed_hits = evaluate_with_policy(df, "gated_score", args.policy, args.k)
    merged = base_hits.merge(
        proposed_hits,
        on="reviewer_id",
        suffixes=("_base", "_proposed"),
        how="inner",
    )
    if merged.empty:
        return merged
    merged["searchability_score"] = merged["reviewer_id"].map(user_searchability_scores(df)).fillna(0.0)
    per_user_diag = df.groupby("reviewer_id").agg(
        mean_gate=("search_gate", "mean"),
        max_gate=("search_gate", "max"),
        mean_search_evidence=("search_evidence", "mean"),
        mean_search_contribution=("search_contribution", "mean"),
        max_search_contribution=("search_contribution", "max"),
        search_candidate_frac=("search_evidence", lambda s: float((s > 0).mean())),
        candidate_count=("candidate_asin", "size"),
        candidate_oracle=("label", "max"),
    )
    merged = merged.merge(per_user_diag, left_on="reviewer_id", right_index=True, how="left")
    merged["recovered"] = ((merged["hit_base"] <= 0) & (merged["hit_proposed"] > 0)).astype(int)
    merged["damaged"] = ((merged["hit_base"] > 0) & (merged["hit_proposed"] <= 0)).astype(int)
    merged["delta_hit"] = merged["hit_proposed"] - merged["hit_base"]
    merged["delta_ndcg"] = merged["ndcg_proposed"] - merged["ndcg_base"]
    return merged


def evaluate_searchability_bins(df: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    user_hits = evaluate_user_hits(df, args)
    if user_hits.empty:
        return pd.DataFrame()
    labels = ["bottom20", "20-40", "40-60", "60-80", "top20"]
    ranked = user_hits["searchability_score"].rank(method="first")
    try:
        user_hits["searchability_bin"] = pd.qcut(ranked, q=5, labels=labels)
    except ValueError:
        user_hits["searchability_bin"] = "all"

    rows = []
    for bin_name, group in user_hits.groupby("searchability_bin", sort=False):
        n_users = len(group)
        base_hits = group["hit_base"] > 0
        proposed_hits = group["hit_proposed"] > 0
        recovered = (~base_hits) & proposed_hits
        damaged = base_hits & (~proposed_hits)
        rows.append({
            "searchability_bin": str(bin_name),
            "n_users": int(n_users),
            "mean_searchability_score": float(group["searchability_score"].mean()),
            "mean_gate": float(group["mean_gate"].mean()),
            "mean_search_evidence": float(group["mean_search_evidence"].mean()),
            "mean_search_contribution": float(group["mean_search_contribution"].mean()),
            "max_search_contribution": float(group["max_search_contribution"].mean()),
            "search_candidate_frac": float(group["search_candidate_frac"].mean()),
            f"base_recall@{args.k}": float(group["hit_base"].mean()),
            f"recall@{args.k}": float(group["hit_proposed"].mean()),
            f"delta_recall@{args.k}": float(group["delta_hit"].mean()),
            f"base_ndcg@{args.k}": float(group["ndcg_base"].mean()),
            f"ndcg@{args.k}": float(group["ndcg_proposed"].mean()),
            f"delta_ndcg@{args.k}": float(group["delta_ndcg"].mean()),
            f"recovery@{args.k}": float(recovered.mean()),
            f"damage@{args.k}": float(damaged.mean()),
            "candidate_oracle_recall": float(group["candidate_oracle"].mean()),
        })
    return pd.DataFrame(rows)


def evaluate_with_policy(df: pd.DataFrame, score_col: str, policy: str, k: int) -> pd.DataFrame:
    rows = []
    for reviewer_id, group in df.groupby("reviewer_id", sort=False):
        target = str(group["target_asin"].iloc[0])
        ranking = final_ranking(group, score_col, policy)
        rows.append({
            "reviewer_id": reviewer_id,
            "hit": 1.0 if target in ranking[:k] else 0.0,
            "ndcg": ndcg_at_k(ranking, target, k),
        })
    return pd.DataFrame(rows)


def _score_rrf_grid(df: pd.DataFrame, w: float) -> pd.DataFrame:
    """Score candidates as base_score_norm + w * per_user_norm(search_rrf_sum).

    Both signals are in [0, 1], so w directly controls the search weight:
      w=0: pure ID-rec, w=1: equal weight, w>1: search dominates.
    """
    out = df.copy()
    # Base signal: normalized recommender score in [0, 1]
    base_sig = out["base_score_norm"].fillna(0.0)
    # Search signal: per-user max-normalized search_rrf_sum
    raw_search = out["search_rrf_sum"].fillna(0.0)
    user_max = out.groupby("reviewer_id")["search_rrf_sum"].transform("max").fillna(1.0).replace(0.0, 1.0)
    search_sig = (raw_search / user_max).fillna(0.0)
    out["gated_score"] = base_sig + w * search_sig
    out["search_gate"] = float(w)
    out["search_evidence"] = search_sig
    out["search_contribution"] = w * search_sig
    return out


def run_rrf_grid_dataset_model(
    dataset: str,
    model_name: str,
    cfg: SearchExplainabilityConfig,
    args: argparse.Namespace,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Training-free RRF grid-search scorer: base_rrf + w * search_rrf_sum."""
    w_values = getattr(args, "w_grid", None) or [0.5, 1.0, 2.0, 3.0, 5.0]
    train_eval = build_train_eval_frame(dataset, model_name, cfg, args)
    train_eval = train_eval.reset_index(drop=True)
    logger.info(
        "%s/%s train+valid candidates (rrf_grid): %d rows, %d users",
        dataset, model_name, len(train_eval), train_eval["reviewer_id"].nunique(),
    )

    best_w = w_values[0]
    best_valid_ndcg = -1.0
    valid_df = train_eval[train_eval["split"] == "valid"].copy()
    for w in w_values:
        scored = _score_rrf_grid(valid_df, w)
        metrics = evaluate_score(scored, "gated_score", args.policy, args.k)
        ndcg = metrics[f"ndcg@{args.k}"]
        logger.info("rrf_grid w=%.3f valid_recall=%.4f valid_ndcg=%.4f", w, metrics[f"recall@{args.k}"], ndcg)
        if ndcg > best_valid_ndcg:
            best_valid_ndcg = ndcg
            best_w = w

    logger.info("rrf_grid selected w=%.3f (valid_ndcg=%.4f)", best_w, best_valid_ndcg)

    # Build and score test frame
    if args.protocol == "official_validation":
        del train_eval
        gc.collect()
        test_df = build_test_frame(dataset, model_name, cfg, args, pd.DataFrame()).reset_index(drop=True)
    else:
        test_df = build_test_frame(dataset, model_name, cfg, args, train_eval).reset_index(drop=True)

    scored_test = _score_rrf_grid(test_df, best_w)
    scored_valid_best = _score_rrf_grid(valid_df, best_w)

    base_test = evaluate_score(scored_test, "base_rrf", "base_only", args.k)
    gated_test = evaluate_score(scored_test, "gated_score", args.policy, args.k)
    gated_valid = evaluate_score(scored_valid_best, "gated_score", args.policy, args.k)

    row: dict = {
        "dataset": dataset,
        "model": model_name,
        "protocol": args.protocol,
        "split": "test",
        "gate_scope": "none",
        "scorer": "rrf_w_grid",
        "objective": "grid",
        "policy": args.policy,
        "gate_cost_mode": "none",
        "search_evidence_mode": "rrf_sum",
        "normalize_search_evidence": "none",
        "missing_target_policy": args.missing_target_policy,
        "cost_lambda": best_w,
        "selected_w": best_w,
        "train_units": 0,
        "train_users": 0,
        "train_users_with_target": 0,
        "skipped_train_users": 0,
        "skip_rate": 0.0,
        "base_prior_scale": 1.0,
        "mean_candidate_gate": float(best_w),
        "mean_user_gate": float(best_w),
        "active_user_frac": 1.0,
        "valid_users": valid_df["reviewer_id"].nunique(),
        f"valid_recall@{args.k}": gated_valid[f"recall@{args.k}"],
        f"valid_ndcg@{args.k}": gated_valid[f"ndcg@{args.k}"],
        f"base_recall@{args.k}": base_test[f"recall@{args.k}"],
        f"base_ndcg@{args.k}": base_test[f"ndcg@{args.k}"],
    }
    row.update(gated_test)
    row[f"delta_recall@{args.k}"] = row[f"recall@{args.k}"] - row[f"base_recall@{args.k}"]
    row[f"delta_ndcg@{args.k}"] = row[f"ndcg@{args.k}"] - row[f"base_ndcg@{args.k}"]
    row.update(coverage_summary(scored_test, "test"))

    for ek in sorted(set(getattr(args, "extra_ks", [])) - {args.k}):
        b = evaluate_score(scored_test, "base_rrf", "base_only", ek)
        g = evaluate_score(scored_test, "gated_score", args.policy, ek)
        row[f"base_recall@{ek}"] = b[f"recall@{ek}"]
        row[f"base_ndcg@{ek}"] = b[f"ndcg@{ek}"]
        row[f"recall@{ek}"] = g[f"recall@{ek}"]
        row[f"ndcg@{ek}"] = g[f"ndcg@{ek}"]
        row[f"delta_recall@{ek}"] = g[f"recall@{ek}"] - b[f"recall@{ek}"]
        row[f"delta_ndcg@{ek}"] = g[f"ndcg@{ek}"] - b[f"ndcg@{ek}"]

    result_df = pd.DataFrame([row])
    selected_df = pd.DataFrame([row])
    bin_df = evaluate_searchability_bins(scored_test, args)
    if not bin_df.empty:
        bin_df.insert(0, "dataset", dataset)
        bin_df.insert(1, "model", model_name)
        bin_df.insert(2, "scorer", "rrf_w_grid")
        bin_df.insert(3, "search_evidence_mode", "rrf_sum")
        bin_df.insert(4, "cost_lambda", best_w)
    return result_df, selected_df, bin_df, pd.DataFrame()


def run_dataset_model(
    dataset: str,
    model_name: str,
    cfg: SearchExplainabilityConfig,
    args: argparse.Namespace,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if args.scorer in GRID_SCORERS:
        return run_rrf_grid_dataset_model(dataset, model_name, cfg, args)
    train_eval = build_train_eval_frame(dataset, model_name, cfg, args)
    train_eval = train_eval.reset_index(drop=True)
    train_eval = apply_missing_target_policy(train_eval, args)
    if uses_fixed_search_evidence(args.scorer):
        train_eval = compute_search_evidence(train_eval, args)
    logger.info(
        "%s/%s train+valid candidates: %d rows, %d users, positive coverage %.2f%%",
        dataset,
        model_name,
        len(train_eval),
        train_eval["reviewer_id"].nunique(),
        100.0 * train_eval.groupby("reviewer_id")["label"].max().mean(),
    )

    base_cols = existing_cols(train_eval, BASE_FEATURE_PREFS)
    search_cols = existing_cols(train_eval, SEARCH_FEATURE_PREFS)
    gate_cols = (
        existing_cols(train_eval, HISTORY_ROUTER_FEATURES)
        if args.gate_scope == "user"
        else existing_cols(train_eval, GATE_FEATURE_PREFS)
    )
    used = base_cols + search_cols + gate_cols
    other_cols = (
        extra_feature_cols(train_eval, used)
        if uses_other_tower(args.scorer, args.use_other_features)
        else []
    )
    if args.scorer in FIXED_EVIDENCE_SCORERS:
        other_cols = []
    if not base_cols or not search_cols or not gate_cols:
        raise RuntimeError(
            f"Missing feature groups: base={base_cols}, search={search_cols}, gate={gate_cols}"
        )
    train_eval = prune_candidate_frame(
        train_eval,
        base_cols=base_cols,
        search_cols=search_cols,
        gate_cols=gate_cols,
        other_cols=other_cols,
    )
    gc.collect()
    logger.info(
        "Feature groups: base=%d search=%d gate=%d other=%d",
        len(base_cols),
        len(search_cols),
        len(gate_cols),
        len(other_cols),
    )

    rows = []
    valid_candidates = []
    for cost_lambda in args.cost_lambdas:
        learned_model, stds, aux = train_one_model(
            train_eval,
            base_cols=base_cols,
            search_cols=search_cols,
            gate_cols=gate_cols,
            other_cols=other_cols,
            args=args,
            cost_lambda=cost_lambda,
        )
        scored_valid = score_dataframe(
            model=learned_model,
            df=train_eval[train_eval["split"] == "valid"].copy(),
            base_cols=base_cols,
            search_cols=search_cols,
            gate_cols=gate_cols,
            other_cols=other_cols,
            stds=stds,
            batch_size=args.score_batch_size,
            device=args.device,
            base_prior_col=getattr(args, "base_prior_col", "base_rrf"),
        )
        base_metrics = evaluate_score(scored_valid, "base_rrf", "base_only", args.k)
        gated_metrics = evaluate_score(scored_valid, "gated_score", args.policy, args.k)
        gate_usage = evaluate_gate_usage(scored_valid, args.gate_threshold)
        valid_row = {
            "dataset": dataset,
            "model": model_name,
            "protocol": args.protocol,
            "split": "valid",
            "gate_scope": args.gate_scope,
            "scorer": args.scorer,
            "objective": args.objective,
            "policy": args.policy,
            "gate_cost_mode": args.gate_cost_mode,
            "search_evidence_mode": args.search_evidence_mode,
            "normalize_search_evidence": args.normalize_search_evidence,
            "missing_target_policy": args.missing_target_policy,
            "cost_lambda": float(cost_lambda),
            "train_units": int(aux["train_units"][0]),
            "train_users": int(aux["train_users"][0]),
            "train_users_with_target": int(aux["train_users_with_target"][0]),
            "skipped_train_users": int(aux["skipped_train_users"][0]),
            "skip_rate": (
                float(aux["skipped_train_users"][0]) / max(float(aux["train_users"][0]), 1.0)
            ),
            "base_prior_scale": float(learned_model.base_prior_scale.detach().cpu()),
            f"base_recall@{args.k}": base_metrics[f"recall@{args.k}"],
            f"base_ndcg@{args.k}": base_metrics[f"ndcg@{args.k}"],
        }
        valid_row.update(gated_metrics)
        valid_row.update(gate_usage)
        valid_row.update(coverage_summary(scored_valid, "valid"))
        valid_row.update(evaluate_gate_diagnostics(scored_valid))
        add_subset_metrics(valid_row, scored_valid, args)
        add_recovery_damage_metrics(valid_row, scored_valid, args)
        valid_row[f"delta_recall@{args.k}"] = (
            valid_row[f"recall@{args.k}"] - valid_row[f"base_recall@{args.k}"]
        )
        valid_row[f"delta_ndcg@{args.k}"] = (
            valid_row[f"ndcg@{args.k}"] - valid_row[f"base_ndcg@{args.k}"]
        )
        rows.append(valid_row)
        valid_candidates.append({
            "row": valid_row,
            "model": learned_model,
            "stds": stds,
            "aux": aux,
        })

    result_df = pd.DataFrame(rows)
    selected_df = pd.DataFrame()
    bin_df = pd.DataFrame()
    user_hit_df = pd.DataFrame()
    if valid_candidates:
        best = sorted(
            valid_candidates,
            key=lambda item: (
                item["row"][f"ndcg@{args.k}"],
                item["row"][f"recall@{args.k}"],
                -item["row"]["mean_candidate_gate"],
            ),
            reverse=True,
        )[0]
        if args.protocol == "official_validation":
            del train_eval
            gc.collect()
            test_candidates = build_test_frame(
                dataset, model_name, cfg, args, pd.DataFrame()
            ).reset_index(drop=True)
        else:
            test_candidates = build_test_frame(
                dataset, model_name, cfg, args, train_eval
            ).reset_index(drop=True)
        if uses_fixed_search_evidence(args.scorer):
            test_candidates = compute_search_evidence(test_candidates, args)
        test_candidates = prune_candidate_frame(
            test_candidates,
            base_cols=base_cols,
            search_cols=search_cols,
            gate_cols=gate_cols,
            other_cols=other_cols,
        )
        gc.collect()
        logger.info(
            "%s/%s test candidates: %d rows, %d users, positive coverage %.2f%%",
            dataset,
            model_name,
            len(test_candidates),
            test_candidates["reviewer_id"].nunique(),
            100.0 * test_candidates.groupby("reviewer_id")["label"].max().mean(),
        )
        scored_test = score_dataframe(
            model=best["model"],
            df=test_candidates,
            base_cols=base_cols,
            search_cols=search_cols,
            gate_cols=gate_cols,
            other_cols=other_cols,
            stds=best["stds"],
            batch_size=args.score_batch_size,
            device=args.device,
            base_prior_col=getattr(args, "base_prior_col", "base_rrf"),
        )
        base_metrics = evaluate_score(scored_test, "base_rrf", "base_only", args.k)
        gated_metrics = evaluate_score(scored_test, "gated_score", args.policy, args.k)
        gate_usage = evaluate_gate_usage(scored_test, args.gate_threshold)
        test_row = dict(best["row"])
        test_row["split"] = "test"
        test_row[f"valid_recall@{args.k}"] = best["row"][f"recall@{args.k}"]
        test_row[f"valid_ndcg@{args.k}"] = best["row"][f"ndcg@{args.k}"]
        test_row["valid_candidate_oracle_recall"] = best["row"].get("candidate_oracle_recall", 0.0)
        test_row[f"base_recall@{args.k}"] = base_metrics[f"recall@{args.k}"]
        test_row[f"base_ndcg@{args.k}"] = base_metrics[f"ndcg@{args.k}"]
        for metric_name, metric_value in gated_metrics.items():
            test_row[metric_name] = metric_value
        test_row.update(gate_usage)
        test_row.update(coverage_summary(scored_test, "test"))
        test_row.update(evaluate_gate_diagnostics(scored_test))
        add_subset_metrics(test_row, scored_test, args)
        add_recovery_damage_metrics(test_row, scored_test, args)
        test_row[f"delta_recall@{args.k}"] = (
            test_row[f"recall@{args.k}"] - test_row[f"base_recall@{args.k}"]
        )
        test_row[f"delta_ndcg@{args.k}"] = (
            test_row[f"ndcg@{args.k}"] - test_row[f"base_ndcg@{args.k}"]
        )
        for ek in sorted(set(args.extra_ks) - {args.k}):
            base_ek = evaluate_score(scored_test, "base_rrf", "base_only", ek)
            gated_ek = evaluate_score(scored_test, "gated_score", args.policy, ek)
            test_row[f"base_recall@{ek}"] = base_ek[f"recall@{ek}"]
            test_row[f"base_ndcg@{ek}"] = base_ek[f"ndcg@{ek}"]
            test_row[f"recall@{ek}"] = gated_ek[f"recall@{ek}"]
            test_row[f"ndcg@{ek}"] = gated_ek[f"ndcg@{ek}"]
            test_row[f"delta_recall@{ek}"] = gated_ek[f"recall@{ek}"] - base_ek[f"recall@{ek}"]
            test_row[f"delta_ndcg@{ek}"] = gated_ek[f"ndcg@{ek}"] - base_ek[f"ndcg@{ek}"]
        bin_df = evaluate_searchability_bins(scored_test, args)
        if not bin_df.empty:
            bin_df.insert(0, "dataset", dataset)
            bin_df.insert(1, "model", model_name)
            bin_df.insert(2, "scorer", args.scorer)
            bin_df.insert(3, "search_evidence_mode", args.search_evidence_mode)
            bin_df.insert(4, "cost_lambda", float(best["row"]["cost_lambda"]))
        if args.save_user_diagnostics:
            user_hit_df = evaluate_user_hits(scored_test, args)
            if not user_hit_df.empty:
                user_hit_df.insert(0, "dataset", dataset)
                user_hit_df.insert(1, "model", model_name)
                user_hit_df.insert(2, "scorer", args.scorer)
                user_hit_df.insert(3, "search_evidence_mode", args.search_evidence_mode)
                user_hit_df.insert(4, "cost_lambda", float(best["row"]["cost_lambda"]))
        rows.append(test_row)
        result_df = pd.DataFrame(rows)
        selected_df = pd.DataFrame([test_row])
    return result_df, selected_df, bin_df, user_hit_df


def write_report(selected: pd.DataFrame, out_path: Path, k: int) -> None:
    lines = [
        "# Search-Gated Utility Ranker",
        "",
        "This is a utility-aware dynamic fusion experiment. The gate is trained with",
        "a ranking loss and controls how much anchor-search evidence contributes",
        "to the final candidate score. With `objective=listwise` and `policy=learned_full`,",
        "the final order is produced entirely by learned scores rather than fixed preserve-N rules.",
        "",
        "## Valid-selected test results",
        "",
    ]
    if selected.empty:
        lines.append("_No selected rows._")
    else:
        cols = [
            "dataset",
            "model",
            "protocol",
            "gate_scope",
            "scorer",
            "objective",
            "cost_lambda",
            "policy",
            f"recall@{k}",
            f"base_recall@{k}",
            f"delta_recall@{k}",
            f"ndcg@{k}",
            f"delta_ndcg@{k}",
            "mean_candidate_gate",
            "active_user_frac",
            f"valid_ndcg@{k}",
        ]
        lines.append(format_markdown_table(selected[cols]))
    lines.extend([
        "",
        "## Reviewer-facing interpretation",
        "",
        "- The gate is learned from ranking utility, not from target-aware oracle searchability.",
        "- `official_validation` is the paper-clean protocol: validation target for training/tuning, official test target for final reporting.",
        "- `cost_lambda` produces an accuracy/search-reliance trade-off without fixed slot allocation.",
        "",
    ])
    out_path.write_text("\n".join(lines) + "\n")


def write_normalized_outputs(
    results: pd.DataFrame,
    selected: pd.DataFrame,
    summary_dir: Path,
    k: int,
    output_prefix: str = "normalized_search_gate",
    candidate_search_sources: Sequence[str] = DEFAULT_CANDIDATE_SEARCH_SOURCES,
) -> None:
    results_path = summary_dir / f"{output_prefix}_results.csv"
    diagnostics_path = summary_dir / f"{output_prefix}_gate_diagnostics.csv"
    ablation_path = summary_dir / f"{output_prefix}_ablation.csv"
    report_path = summary_dir / f"{output_prefix}_report.md"

    selected.to_csv(results_path, index=False)

    diag_cols = [
        "dataset",
        "model",
        "split",
        "scorer",
        "cost_lambda",
        "gate_cost_mode",
        "search_evidence_mode",
        "normalize_search_evidence",
        "mean_gate_all_candidates",
        "mean_gate_search_candidates",
        "mean_gate_non_search_candidates",
        "mean_gate_pos1_candidates",
        "mean_gate_recent5_rrf_candidates",
        "mean_gate_multi_source_candidates",
        "corr_search_evidence_gate",
        "corr_search_evidence_contribution",
        "mean_search_evidence",
        "mean_search_contribution",
    ]
    existing_diag_cols = [col for col in diag_cols if col in results.columns]
    results[existing_diag_cols].to_csv(diagnostics_path, index=False)

    ablation_cols = [
        "dataset",
        "model",
        "split",
        "scorer",
        "cost_lambda",
        f"recall@{k}",
        f"base_recall@{k}",
        f"delta_recall@{k}",
        f"ndcg@{k}",
        f"delta_ndcg@{k}",
        "candidate_oracle_recall",
        f"valid_ndcg@{k}",
        "valid_candidate_oracle_recall",
        "skip_rate",
    ]
    existing_ablation_cols = [col for col in ablation_cols if col in results.columns]
    results[existing_ablation_cols].to_csv(ablation_path, index=False)
    candidate_source_text = ", ".join(
        normalize_candidate_search_sources(candidate_search_sources)
    )

    lines = [
        "# Normalized Search Gate",
        "",
        "## Experimental Setting",
        "",
        "- Protocol: official validation targets are used for train/validation model selection; official test targets are evaluated once.",
        f"- Candidate set: ID-rec top candidates plus BM25 anchor-search candidates from `{candidate_source_text}`, with seen items removed.",
        "- Default scorer: `normalized_search_gate`.",
        "- Default gate cost: `effective_contribution`.",
        "- Default missing-target policy: `skip`.",
        "",
        "## Scoring Function",
        "",
        "```text",
        "s(u,i) = alpha * rho_base(u,i) + delta_base(u,i) + gate(u,i,H_u) * e_search(u,i,H_u)",
        "```",
        "",
        "`e_search` is fixed, nonnegative BM25/RRF evidence normalized within each user's candidate set. In this scorer, search evidence enters the final score only through `gate * e_search`.",
        "",
        "## Loss",
        "",
        "```text",
        "L(u) = -log softmax(s(u,y_u); C_u) + lambda * mean_{i:e_search>0} gate(u,i) * e_search(u,i)",
        "```",
        "",
        "Users whose target is absent from the candidate set are skipped by default for training loss; the skip rate is reported.",
        "",
        "## Validation-Selected Test Results",
        "",
    ]
    if selected.empty:
        lines.append("_No selected rows._")
    else:
        cols = [
            "dataset",
            "scorer",
            "cost_lambda",
            f"recall@{k}",
            f"base_recall@{k}",
            f"delta_recall@{k}",
            f"ndcg@{k}",
            f"delta_ndcg@{k}",
            "candidate_oracle_recall",
            "valid_candidate_oracle_recall",
            "skip_rate",
            f"valid_ndcg@{k}",
        ]
        lines.append(format_markdown_table(selected[[c for c in cols if c in selected.columns]]))

    lines.extend([
        "",
        "## Gate Diagnostics",
        "",
    ])
    if selected.empty:
        lines.append("_No diagnostics._")
    else:
        diag_report_cols = [
            "dataset",
            "mean_gate_search_candidates",
            "mean_gate_non_search_candidates",
            "mean_gate_pos1_candidates",
            "mean_gate_recent5_rrf_candidates",
            "corr_search_evidence_gate",
            "corr_search_evidence_contribution",
            "mean_search_contribution",
        ]
        lines.append(format_markdown_table(selected[[c for c in diag_report_cols if c in selected.columns]]))

    lines.extend([
        "",
        "## Candidate-Covered / Candidate-Miss Analysis",
        "",
    ])
    if selected.empty:
        lines.append("_No subset metrics._")
    else:
        subset_cols = [
            "dataset",
            "covered_n_users",
            f"covered_recall@{k}",
            f"covered_base_recall@{k}",
            "miss_n_users",
            f"miss_recall@{k}",
            f"miss_base_recall@{k}",
            f"miss_delta_recall@{k}",
        ]
        lines.append(format_markdown_table(selected[[c for c in subset_cols if c in selected.columns]]))

    lines.extend([
        "",
        "## Ablation Rows",
        "",
        f"See `{ablation_path.name}`. The scorer choices include `base_prior_only`, `base_plus_delta`, `fixed_search_no_gate`, `normalized_search_gate`, `normalized_search_gate_no_cost`, `random_search_evidence`, and `concat_mlp_baseline`.",
        "",
        "## Interpretation",
        "",
        "This variant removes the scale non-identifiability between a learned search tower and the gate by replacing the search tower with fixed normalized evidence. The search cost is tied to the effective contribution `gate * e_search`, so the reported gate usage is closer to actual search reliance.",
        "",
    ])
    report_path.write_text("\n".join(lines) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/search_explainability.yaml")
    parser.add_argument("--datasets", nargs="+", default=["beauty", "toys", "sports"])
    parser.add_argument("--models", nargs="+", default=["BSARec"])
    parser.add_argument(
        "--protocol",
        choices=["user_holdout", "official_validation"],
        default="user_holdout",
    )
    parser.add_argument("--validation_pred_path", default=None)
    parser.add_argument("--test_pred_path", default=None)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument(
        "--extra_ks",
        nargs="+",
        type=int,
        default=[],
        help="Additional K values to report metrics at (besides --k). Model selection still uses --k.",
    )
    parser.add_argument("--base_depth", type=int, default=20)
    parser.add_argument("--search_depth", type=int, default=50)
    parser.add_argument("--popular_depth", type=int, default=10)
    parser.add_argument("--max_candidates", type=int, default=120)
    parser.add_argument(
        "--candidate-search-sources",
        dest="candidate_search_sources",
        nargs="+",
        choices=list(ALL_SEARCH_RANKING_SOURCES),
        default=list(DEFAULT_CANDIDATE_SEARCH_SOURCES),
        help=(
            "Search rankings added to the reranking candidate set. "
            "Use recent5_reciprocal_recency or recent5_linear_recency for simple no-offset rec5 methods."
        ),
    )
    parser.add_argument(
        "--search_field_sets",
        nargs="+",
        default=["title", "title+brand"],
    )
    parser.add_argument("--policy", default="learned_full")
    parser.add_argument("--objective", choices=["listwise", "pairwise"], default="listwise")
    parser.add_argument(
        "--scorer",
        choices=SCORER_CHOICES,
        default="gated_linear",
        help="Candidate score variant. Existing gated_* scorers are preserved; normalized_search_gate uses fixed search evidence.",
    )
    parser.add_argument("--gate_scope", choices=["user", "candidate"], default="candidate")
    parser.add_argument("--use_other_features", action="store_true")
    parser.add_argument("--cost_lambdas", nargs="+", type=float, default=[0.0, 0.001])
    parser.add_argument(
        "--base_prior_col",
        default="base_rrf",
        choices=["base_rrf", "base_score_norm"],
        help="Column used as base prior signal. Use base_score_norm for two_scalar/scalar_w to fix scale mismatch.",
    )
    parser.add_argument(
        "--w_grid",
        nargs="+",
        type=float,
        default=[0.5, 1.0, 2.0, 3.0, 5.0],
        help="w values to sweep for rrf_w_grid scorer (no neural training).",
    )
    parser.add_argument("--rrf-k", dest="rrf_k", type=float, default=DEFAULT_RRF_K)
    parser.add_argument(
        "--search-evidence-mode",
        choices=[
            "rrf",
            "rrf_with_agreement",
            "full",
            "pos1_title",
            "pos1_field",
            "recent5_rrf_title",
            "recent5_rrf_field",
            "source_agreement_only",
        ],
        default="rrf_with_agreement",
    )
    parser.add_argument(
        "--normalize-search-evidence",
        choices=["none", "max", "minmax"],
        default="max",
    )
    parser.add_argument(
        "--gate-cost-mode",
        choices=["mean_gate", "effective_contribution", "search_candidates_mean_gate"],
        default="effective_contribution",
    )
    parser.add_argument(
        "--missing-target-policy",
        choices=["skip", "append_positive_for_training"],
        default="skip",
    )
    parser.add_argument("--output_prefix", default="search_gated_ranker")
    parser.add_argument("--train_frac", type=float, default=0.8)
    parser.add_argument("--valid_frac", type=float, default=0.1)
    parser.add_argument("--neg_per_pos", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--eval_every", type=int, default=2)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--score_batch_size", type=int, default=65536)
    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight_decay", type=float, default=0.001)
    parser.add_argument("--base_prior_weight", type=float, default=1.0)
    parser.add_argument("--freeze_base_prior_weight", action="store_true")
    parser.add_argument("--grad_clip", type=float, default=5.0)
    parser.add_argument("--gate_threshold", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--log_level", default="INFO")
    parser.add_argument("--candidate_cache_dir", default=None)
    parser.add_argument("--refresh_candidate_cache", action="store_true")
    parser.add_argument(
        "--save_user_diagnostics",
        action="store_true",
        help="Save selected test per-user hit/gain rows for paired tests and seed analysis.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.candidate_search_sources = normalize_candidate_search_sources(
        args.candidate_search_sources
    )
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper()),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    random.seed(args.seed)
    np.random.seed(args.seed)
    try:
        torch, _, _ = import_torch()
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
    except RuntimeError:
        pass
    cfg = SearchExplainabilityConfig(args.config)

    all_results = []
    all_selected = []
    all_bins = []
    all_user_hits = []
    for dataset in args.datasets:
        for model_name in args.models:
            result_df, selected_df, bin_df, user_hit_df = run_dataset_model(dataset, model_name, cfg, args)
            out_dir = cfg.output_dir(dataset)
            out_dir.mkdir(parents=True, exist_ok=True)
            result_path = out_dir / f"{args.output_prefix}_{model_name}.csv"
            selected_path = out_dir / f"{args.output_prefix}_{model_name}_selected.csv"
            bins_path = out_dir / f"{args.output_prefix}_{model_name}_searchability_bins.csv"
            user_hits_path = out_dir / f"{args.output_prefix}_{model_name}_user_hits.csv"
            result_df.to_csv(result_path, index=False)
            selected_df.to_csv(selected_path, index=False)
            if not bin_df.empty:
                bin_df.to_csv(bins_path, index=False)
            if not user_hit_df.empty:
                user_hit_df.to_csv(user_hits_path, index=False)
            logger.info("Wrote %s", result_path)
            logger.info("Wrote %s", selected_path)
            all_results.append(result_df)
            all_selected.append(selected_df)
            all_bins.append(bin_df)
            all_user_hits.append(user_hit_df)

    summary_dir = cfg.output_dir() / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    results_all = pd.concat(all_results, ignore_index=True) if all_results else pd.DataFrame()
    selected_all = pd.concat(all_selected, ignore_index=True) if all_selected else pd.DataFrame()
    bins_all = pd.concat(all_bins, ignore_index=True) if all_bins else pd.DataFrame()
    user_hits_all = pd.concat(all_user_hits, ignore_index=True) if all_user_hits else pd.DataFrame()
    results_all.to_csv(summary_dir / f"{args.output_prefix}_eval_all.csv", index=False)
    selected_all.to_csv(summary_dir / f"{args.output_prefix}_selected_all.csv", index=False)
    if not bins_all.empty:
        bins_all.to_csv(summary_dir / f"{args.output_prefix}_searchability_bins.csv", index=False)
    if not user_hits_all.empty:
        user_hits_all.to_csv(summary_dir / f"{args.output_prefix}_user_hits.csv", index=False)
    write_report(selected_all, summary_dir / f"{args.output_prefix}_report.md", args.k)
    if args.output_prefix == "normalized_search_gate" or args.scorer in FIXED_EVIDENCE_SCORERS:
        write_normalized_outputs(
            results_all,
            selected_all,
            summary_dir,
            args.k,
            args.output_prefix,
            args.candidate_search_sources,
        )
    logger.info("Wrote search-gated summaries to %s", summary_dir)


if __name__ == "__main__":
    main()
