"""Analysis metrics: SEHR, position curve, subset performance, hit decomposition, controls."""
from __future__ import annotations

import logging
import math
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _safe_div(num: float, denom: float) -> float:
    return float(num / denom) if denom > 0 else float("nan")


def _model_hit_series(model_hits: Dict[str, Dict], k: int) -> pd.Series:
    """Return Series(reviewer_id → bool) from model hits dict."""
    return pd.Series(
        {rid: bool(v.get("hit", False)) for rid, v in model_hits.items()},
        dtype=bool,
    )


def _hit_col(prefix: str, k: int) -> str:
    return f"{prefix}_hit@{k}"


# ---------------------------------------------------------------------------
# RQ1: SearchExplainableHitRate (SEHR)
# ---------------------------------------------------------------------------

def compute_sehr(
    model_hits: Dict[str, Dict],
    hit_matrix: pd.DataFrame,
    search_col: str,
    k: int,
) -> Dict:
    """Compute SEHR for a model against a specific search definition column.

    Parameters
    ----------
    model_hits  : {reviewer_id: {hit: bool, ...}}
    hit_matrix  : per-user hit DataFrame (index = reviewer_id)
    search_col  : column in hit_matrix, e.g. 'pos1_hit@5'
    k           : K value (for labelling only)

    Returns
    -------
    dict with SEHR and related counts
    """
    model_series = _model_hit_series(model_hits, k)
    common_ids = model_series.index.intersection(hit_matrix.index)
    if len(common_ids) == 0:
        logger.warning(f"No common users between model and hit_matrix for col={search_col}")
        return {"n_users": 0, "SEHR": float("nan")}

    m = model_series[common_ids].astype(bool)
    s_raw = hit_matrix.loc[common_ids, search_col] if search_col in hit_matrix.columns else pd.Series(False, index=common_ids)
    # Treat MISSING (None/NaN) as False for denominator purposes
    s = s_raw.fillna(False).astype(bool)

    n_model_hit  = int(m.sum())
    n_search_hit = int(s.sum())
    n_both       = int((m & s).sum())
    n_model_only = int((m & ~s).sum())
    n_search_only= int((~m & s).sum())
    n_neither    = int((~m & ~s).sum())

    return {
        "k": k,
        "search_col": search_col,
        "n_users": len(common_ids),
        "n_model_hit": n_model_hit,
        "n_search_hit": n_search_hit,
        "n_both": n_both,
        "n_model_only": n_model_only,
        "n_search_only": n_search_only,
        "n_neither": n_neither,
        "model_recall": _safe_div(n_model_hit, len(common_ids)),
        "search_recall": _safe_div(n_search_hit, len(common_ids)),
        "SEHR": _safe_div(n_both, n_model_hit),
        "model_only_rate": _safe_div(n_model_only, n_model_hit),
        "search_only_rate": _safe_div(n_search_only, n_search_hit),
    }


def run_sehr_analysis(
    models: Dict[str, Dict[str, Dict]],  # {model_name: {reviewer_id: {hit,...}}}
    hit_matrix: pd.DataFrame,
    search_cols: List[Tuple[str, str]],  # [(col_name, label)]
    ks: List[int],
    dataset: str,
    output_path: Path,
) -> pd.DataFrame:
    """Compute SEHR for all model × search_col × K combinations."""
    rows = []
    for model_name, model_hits in models.items():
        for k in ks:
            for col, search_label in search_cols:
                col_k = f"{col}@{k}" if not col.endswith(f"@{k}") else col
                if col_k not in hit_matrix.columns:
                    logger.debug(f"Column {col_k} not in hit_matrix, skipping")
                    continue
                r = compute_sehr(model_hits, hit_matrix, col_k, k)
                r.update({"dataset": dataset, "model": model_name, "search_definition": search_label})
                rows.append(r)
    df = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info(f"SEHR saved to {output_path}")
    return df


# ---------------------------------------------------------------------------
# RQ2: Position-wise anchor curve
# ---------------------------------------------------------------------------

def compute_position_curve(
    hit_matrix: pd.DataFrame,
    positions: List[int],
    ks: List[int],
    dataset: str,
    retriever: str,
) -> pd.DataFrame:
    """Compute Search@K for each position and oracle."""
    rows = []
    for k in ks:
        for pos in positions:
            col = f"pos{pos}_hit@{k}"
            valid_col = f"valid_pos{pos}"
            if col not in hit_matrix.columns:
                continue
            # valid denominator: rows where pos is reachable
            if valid_col in hit_matrix.columns:
                valid = hit_matrix[valid_col].fillna(False).astype(bool)
            else:
                valid = pd.Series(True, index=hit_matrix.index)
            series = hit_matrix.loc[valid, col].fillna(False).astype(bool)
            rows.append({
                "dataset": dataset, "retriever": retriever, "K": k,
                "anchor_position": f"pos{pos}",
                "valid_users": int(valid.sum()),
                "hits": int(series.sum()),
                "search_rate": _safe_div(series.sum(), valid.sum()),
            })
        # Oracle
        col = f"oracle_hit@{k}"
        if col in hit_matrix.columns:
            series = hit_matrix[col].fillna(False).astype(bool)
            rows.append({
                "dataset": dataset, "retriever": retriever, "K": k,
                "anchor_position": f"oracle_pos1_{max(positions)}",
                "valid_users": len(series),
                "hits": int(series.sum()),
                "search_rate": _safe_div(series.sum(), len(series)),
            })
        # Recent-m union curves
        for max_pos in positions:
            col_r = f"recent{max_pos}_hit@{k}"
            if col_r in hit_matrix.columns:
                series = hit_matrix[col_r].fillna(False).astype(bool)
                rows.append({
                    "dataset": dataset, "retriever": retriever, "K": k,
                    "anchor_position": f"recent_pos1_{max_pos}_union",
                    "valid_users": len(series),
                    "hits": int(series.sum()),
                    "search_rate": _safe_div(series.sum(), len(series)),
                })
        # Historical union over the full available history.
        col_h = f"historical_hit@{k}"
        if col_h in hit_matrix.columns:
            if "valid_historical" in hit_matrix.columns:
                valid = hit_matrix["valid_historical"].fillna(False).astype(bool)
            else:
                valid = pd.Series(True, index=hit_matrix.index)
            series = hit_matrix.loc[valid, col_h].fillna(False).astype(bool)
            rows.append({
                "dataset": dataset, "retriever": retriever, "K": k,
                "anchor_position": "historical_any",
                "valid_users": int(valid.sum()),
                "hits": int(series.sum()),
                "search_rate": _safe_div(series.sum(), valid.sum()),
            })
    return pd.DataFrame(rows)


def compute_anchor_searchability_summary(
    hit_matrix: pd.DataFrame,
    positions: List[int],
    ks: List[int],
    dataset: str,
    retriever: str,
) -> pd.DataFrame:
    """Summarize the anchor-searchability hierarchy.

    This table makes the terminology explicit:
      - Last-Item Searchability: pos1 only.
      - Position-wise Searchability: each specified position independently.
      - Recent-Anchor Searchability: union over pos1..m.
      - Historical Searchability: union over the full history.
      - Search-hard: complement of a specified anchor set.
    """
    rows = []

    def add_row(k: int, typ: str, scope: str, col: str, is_upper_bound: bool = False,
                complement: bool = False, valid_col: Optional[str] = None) -> None:
        if col not in hit_matrix.columns:
            return
        if valid_col and valid_col in hit_matrix.columns:
            valid = hit_matrix[valid_col].fillna(False).astype(bool)
        else:
            valid = pd.Series(True, index=hit_matrix.index)
        series = hit_matrix.loc[valid, col].fillna(False).astype(bool)
        if complement:
            series = ~series
        n_users = int(valid.sum())
        hits = int(series.sum())
        rows.append({
            "dataset": dataset,
            "retriever": retriever,
            "K": k,
            "searchability_type": typ,
            "anchor_scope": scope,
            "search_col": col,
            "is_upper_bound": bool(is_upper_bound),
            "n_users": n_users,
            "hits": hits,
            "rate": _safe_div(hits, n_users),
        })

    max_pos = max(positions) if positions else 0
    for k in ks:
        add_row(k, "Last-Item Searchability", "pos1", f"pos1_hit@{k}", valid_col="valid_pos1")
        for pos in positions:
            add_row(
                k,
                "Position-wise Searchability",
                f"pos{pos}",
                f"pos{pos}_hit@{k}",
                valid_col=f"valid_pos{pos}",
            )
        for max_recent in positions:
            add_row(
                k,
                "Recent-Anchor Searchability",
                f"pos1-{max_recent}",
                f"recent{max_recent}_hit@{k}",
                is_upper_bound=max_recent > 1,
            )
        if max_pos:
            add_row(
                k,
                "Search-hard",
                f"not_pos1-{max_pos}",
                f"recent{max_pos}_hit@{k}",
                is_upper_bound=False,
                complement=True,
            )
        add_row(
            k,
            "Historical Searchability",
            "all_history",
            f"historical_hit@{k}",
            is_upper_bound=True,
            valid_col="valid_historical",
        )
        add_row(
            k,
            "Search-hard",
            "not_all_history",
            f"historical_hit@{k}",
            complement=True,
            valid_col="valid_historical",
        )

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# RQ3: Search-easy / Search-hard subset performance
# ---------------------------------------------------------------------------

def compute_subset_performance(
    models: Dict[str, Dict[str, Dict]],
    hit_matrix: pd.DataFrame,
    subset_definitions: List[Tuple[str, str, str]],  # (col, subset_name, label)
    ks: List[int],
    dataset: str,
) -> pd.DataFrame:
    """Model performance on search-easy and search-hard subsets.

    Parameters
    ----------
    subset_definitions: list of (hit_col, "easy"/"hard", label_string)
    """
    rows = []
    for model_name, model_hits in models.items():
        model_series = _model_hit_series(model_hits, ks[0])

        for search_col, subset_kind, subset_label in subset_definitions:
            # Determine K from column name or use all ks
            if "@" in search_col:
                try:
                    search_k = int(search_col.split("@")[-1])
                except ValueError:
                    search_k = None
            else:
                search_k = None

            if search_col not in hit_matrix.columns:
                continue
            s = hit_matrix[search_col].fillna(False).astype(bool)

            if subset_kind == "easy":
                mask = s
            else:  # hard
                mask = ~s

            common = model_series.index.intersection(mask.index)
            subset_mask = mask[common]
            model_sub = model_series[common]

            n_subset = int(subset_mask.sum())
            k_values = [search_k] if search_k is not None else ks
            for k in k_values:
                # Rebuild model series for this k
                m_k = pd.Series(
                    {rid: bool(v.get("hit", False)) for rid, v in model_hits.items()},
                    dtype=bool,
                )
                m_k = m_k.reindex(common)
                sub_hits = m_k[subset_mask].sum()
                rows.append({
                    "dataset": dataset,
                    "model": model_name,
                    "subset_definition": f"{search_col}_{subset_kind}",
                    "subset_name": f"{subset_label}_{subset_kind}",
                    "subset_size": n_subset,
                    "subset_ratio": _safe_div(n_subset, len(common)),
                    "K": k,
                    "recall": _safe_div(sub_hits, n_subset),
                    "hits": int(sub_hits),
                })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Task 6: Hit decomposition
# ---------------------------------------------------------------------------

DECOMPOSITION_CATEGORIES = [
    "LIS-BM25-explainable",
    "Recent-BM25-explainable",
    "Historical-BM25-explainable",
    "Dense-LIS-explainable",
    "Recent-Dense-explainable",
    "Model-only",
    "Model-miss",
]


def compute_hit_decomposition(
    models: Dict[str, Dict[str, Dict]],
    hit_matrix: pd.DataFrame,
    ks: List[int],
    dataset: str,
    has_dense: bool = False,
) -> pd.DataFrame:
    """Categorize each user's outcome into mutually exclusive hit buckets.

    Category assignment (in priority order):
      1. LIS-BM25-explainable: model_hit AND pos1_bm25_hit
      2. Recent-BM25-explainable: model_hit AND NOT pos1 AND oracle_bm25_hit
      3. Historical-BM25-explainable: model_hit AND NOT oracle_bm25 AND historical_bm25_hit
      4. Dense-LIS-explainable: model_hit AND NOT historical_bm25 AND pos1_dense_hit
      5. Recent-Dense-explainable: model_hit AND NOT historical_bm25 AND NOT pos1_dense AND oracle_dense_hit
      6. Model-only: model_hit AND none of above
      7. Model-miss: NOT model_hit
    """
    rows = []
    for model_name, model_hits in models.items():
        model_series = pd.Series(
            {rid: bool(v.get("hit", False)) for rid, v in model_hits.items()},
            dtype=bool,
        )
        for k in ks:
            common = model_series.index.intersection(hit_matrix.index)
            m = model_series[common].astype(bool)
            hm = hit_matrix.loc[common]

            def _get(col: str) -> pd.Series:
                if col in hm.columns:
                    return hm[col].fillna(False).astype(bool)
                return pd.Series(False, index=common)

            pos1_bm25   = _get(f"pos1_hit@{k}")
            oracle_bm25 = _get(f"oracle_hit@{k}")
            historical_bm25 = _get(f"historical_hit@{k}") | oracle_bm25
            pos1_dense  = _get(f"pos1_dense_hit@{k}") if has_dense else pd.Series(False, index=common)
            oracle_dense= _get(f"oracle_dense_hit@{k}") if has_dense else pd.Series(False, index=common)

            cats = {
                "LIS-BM25-explainable":    m & pos1_bm25,
                "Recent-BM25-explainable": m & ~pos1_bm25 & oracle_bm25,
                "Historical-BM25-explainable": m & ~oracle_bm25 & historical_bm25,
                "Dense-LIS-explainable":   m & ~historical_bm25 & pos1_dense,
                "Recent-Dense-explainable":m & ~historical_bm25 & ~pos1_dense & oracle_dense,
                "Model-only":              m & ~historical_bm25 & ~oracle_dense,
                "Model-miss":              ~m,
            }
            n_total = len(common)
            n_model_hit = int(m.sum())
            for cat, mask in cats.items():
                count = int(mask.sum())
                rows.append({
                    "dataset": dataset, "model": model_name, "K": k,
                    "category": cat,
                    "count": count,
                    "fraction_among_model_hits": _safe_div(count, n_model_hit) if "miss" not in cat else float("nan"),
                    "fraction_among_all_users": _safe_div(count, n_total),
                })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Controls
# ---------------------------------------------------------------------------

def compute_popularity_by_subset(
    sequences: List[Dict],
    hit_matrix: pd.DataFrame,
    item_counts: Dict[str, int],
    subset_col: str,
    dataset: str,
) -> pd.DataFrame:
    """Compare target item popularity between search-easy and search-hard subsets."""
    records = []
    for seq in sequences:
        rid = seq["reviewer_id"]
        if rid not in hit_matrix.index:
            continue
        is_easy = bool(hit_matrix.loc[rid, subset_col]) if subset_col in hit_matrix.columns else False
        pop = item_counts.get(seq["target_asin"], 0)
        records.append({"reviewer_id": rid, "target_asin": seq["target_asin"],
                        "search_easy": is_easy, "target_popularity": pop})
    df = pd.DataFrame(records)
    if df.empty:
        return df
    grouped = df.groupby("search_easy")["target_popularity"].describe().reset_index()
    grouped["dataset"] = dataset
    grouped["subset_col"] = subset_col
    return grouped


def compute_category_overlap(
    sequences: List[Dict],
    hit_matrix: pd.DataFrame,
    item_metadata: pd.DataFrame,
    subset_col: str,
    dataset: str,
) -> pd.DataFrame:
    """Compute anchor→target category overlap for easy vs hard subsets."""
    if "category" not in item_metadata.columns:
        logger.warning("No 'category' column in metadata; skipping category overlap analysis.")
        return pd.DataFrame()

    cat_map = item_metadata["category"].to_dict()
    rows = []
    for seq in sequences:
        rid = seq["reviewer_id"]
        if rid not in hit_matrix.index or not seq["history_asins"]:
            continue
        is_easy = bool(hit_matrix.loc[rid, subset_col]) if subset_col in hit_matrix.columns else False
        anchor_cat = cat_map.get(seq["history_asins"][-1], "")
        target_cat = cat_map.get(seq["target_asin"], "")
        same_cat = (anchor_cat != "" and anchor_cat == target_cat)
        rows.append({"subset": "easy" if is_easy else "hard", "same_category": same_cat})

    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    summary = df.groupby("subset")["same_category"].agg(["mean", "sum", "count"]).reset_index()
    summary.columns = ["subset", "same_category_rate", "same_category_count", "total"]
    summary["dataset"] = dataset
    summary["subset_col"] = subset_col
    return summary


_TITLE_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in",
    "into", "is", "it", "of", "on", "or", "the", "to", "with", "without",
    "new", "pack", "set", "pcs", "piece", "pieces", "oz", "ml", "inch",
    "size", "black", "white",
}


def _title_tokens(text: object) -> set[str]:
    tokens = re.findall(r"[a-z0-9]+", str(text).lower())
    return {t for t in tokens if len(t) > 1 and t not in _TITLE_STOPWORDS}


def _metadata_value(item_metadata: pd.DataFrame, asin: str, field: str) -> str:
    if field not in item_metadata.columns or asin not in item_metadata.index:
        return ""
    val = item_metadata.at[asin, field]
    return "" if pd.isna(val) else str(val)


def _anchor_target_overlap_rows(
    sequences: List[Dict],
    hit_matrix: pd.DataFrame,
    item_metadata: pd.DataFrame,
    subset_col: str,
) -> List[Dict]:
    if "title" not in item_metadata.columns:
        logger.warning("No 'title' column in metadata; skipping title-overlap analysis.")
        return []

    rows = []
    for seq in sequences:
        rid = seq["reviewer_id"]
        history = seq.get("history_asins", [])
        if rid not in hit_matrix.index or not history:
            continue

        anchor_asin = history[-1]
        target_asin = seq["target_asin"]
        anchor_title = _metadata_value(item_metadata, anchor_asin, "title")
        target_title = _metadata_value(item_metadata, target_asin, "title")
        anchor_tokens = _title_tokens(anchor_title)
        target_tokens = _title_tokens(target_title)
        shared = sorted(anchor_tokens & target_tokens)
        union = anchor_tokens | target_tokens

        same_category = False
        if "category" in item_metadata.columns:
            anchor_cat = _metadata_value(item_metadata, anchor_asin, "category")
            target_cat = _metadata_value(item_metadata, target_asin, "category")
            same_category = bool(anchor_cat and anchor_cat == target_cat)

        search_easy = bool(hit_matrix.loc[rid, subset_col]) if subset_col in hit_matrix.columns else False
        rows.append({
            "reviewer_id": rid,
            "anchor_asin": anchor_asin,
            "target_asin": target_asin,
            "search_subset": "easy" if search_easy else "hard",
            "anchor_title": anchor_title,
            "target_title": target_title,
            "shared_terms": " ".join(shared),
            "shared_term_count": len(shared),
            "title_jaccard": _safe_div(len(shared), len(union)),
            "same_category": same_category,
        })
    return rows


def compute_title_overlap_by_search_subset(
    sequences: List[Dict],
    hit_matrix: pd.DataFrame,
    item_metadata: pd.DataFrame,
    subset_col: str,
    dataset: str,
) -> pd.DataFrame:
    """Compare anchor-target title term overlap in search-easy vs hard cases."""
    rows = _anchor_target_overlap_rows(sequences, hit_matrix, item_metadata, subset_col)
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    summary_rows = []
    for subset, group in df.groupby("search_subset"):
        shared = group["shared_term_count"]
        summary_rows.append({
            "search_subset": subset,
            "total": int(len(group)),
            "mean_shared_terms": float(shared.mean()),
            "median_shared_terms": float(shared.median()),
            "zero_shared_rate": float((shared == 0).mean()),
            "mean_title_jaccard": float(group["title_jaccard"].mean()),
            "same_category_rate": float(group["same_category"].mean()),
        })
    summary = pd.DataFrame(summary_rows)
    summary["dataset"] = dataset
    summary["subset_col"] = subset_col
    return summary


def sample_anchor_search_examples(
    sequences: List[Dict],
    hit_matrix: pd.DataFrame,
    item_metadata: pd.DataFrame,
    subset_col: str,
    dataset: str,
    samples_per_subset: int = 100,
) -> pd.DataFrame:
    """Return inspectable anchor-target title examples for BM25 title search."""
    rows = _anchor_target_overlap_rows(sequences, hit_matrix, item_metadata, subset_col)
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    parts = []
    for subset in ["easy", "hard"]:
        sub = df[df["search_subset"] == subset].sort_values(
            ["shared_term_count", "title_jaccard", "reviewer_id"],
            ascending=[False, False, True],
        )
        parts.append(sub.head(samples_per_subset))
    out = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    out.insert(0, "dataset", dataset)
    out["subset_col"] = subset_col
    return out


def compute_random_anchor_baseline(
    hit_matrix: pd.DataFrame,
    ks: List[int],
    seeds: List[int],
    dataset: str,
    retriever: str,
) -> pd.DataFrame:
    """Aggregate random anchor baseline metrics across seeds."""
    rows = []
    for k in ks:
        # pos1 reference
        col = f"pos1_hit@{k}"
        if col in hit_matrix.columns:
            pos1_rate = float(hit_matrix[col].fillna(False).mean())
        else:
            pos1_rate = float("nan")

        # oracle reference
        oracle_col = f"oracle_hit@{k}"
        oracle_rate = float(hit_matrix[oracle_col].fillna(False).mean()) if oracle_col in hit_matrix.columns else float("nan")

        # random per seed
        seed_rates = []
        for seed in seeds:
            rc = f"random_hit@{k}_seed{seed}"
            if rc in hit_matrix.columns:
                seed_rates.append(float(hit_matrix[rc].fillna(False).mean()))
        random_mean = float(np.mean(seed_rates)) if seed_rates else float("nan")
        random_std  = float(np.std(seed_rates))  if len(seed_rates) > 1 else float("nan")

        rows.append({
            "dataset": dataset, "retriever": retriever, "K": k,
            "pos1_rate": pos1_rate,
            "oracle_rate": oracle_rate,
            "random_mean": random_mean,
            "random_std": random_std,
        })
    return pd.DataFrame(rows)
