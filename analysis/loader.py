"""Data loading utilities for search-explainability analysis."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, Iterator, List, Optional

import pandas as pd

from analysis.config import SearchExplainabilityConfig

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------

# Per-user sequence record
# history_asins: ordered oldest → newest, NOT including target
# target_asin:   the held-out test item (last interaction)
UserSequence = Dict  # {reviewer_id, target_asin, history_asins: list[str], history_length: int}

# Per-user model result
ModelResult = Dict  # {reviewer_id, hit: bool, pred_asins: list[str] | None, ndcg_at_k: float}


# ---------------------------------------------------------------------------
# Item metadata
# ---------------------------------------------------------------------------

def load_item_metadata(dataset: str, cfg: SearchExplainabilityConfig) -> pd.DataFrame:
    """Return DataFrame indexed by asin with 'nlang' column for BM25."""
    path = cfg.meta_corpus_path(dataset)
    logger.info(f"Loading metadata from {path}")
    df = pd.read_json(path, orient="records", lines=True)
    df["nlang"] = df.apply(lambda row: cfg.build_nlang(row.to_dict()), axis=1)
    df = df.set_index("asin")
    logger.info(f"  {len(df)} items loaded")
    return df


# ---------------------------------------------------------------------------
# User sequences
# ---------------------------------------------------------------------------

def _iter_genqueries(genqueries_dir: Path) -> Iterator[dict]:
    """Yield records from any *_test_*.json or llama-*-test_*.json in subfolders."""
    candidates = sorted(genqueries_dir.rglob("*test*.json"))
    if not candidates:
        raise FileNotFoundError(f"No test genqueries JSON found under {genqueries_dir}")
    # Prefer llama-1b (smallest), first alphabetically otherwise
    path = candidates[0]
    for c in candidates:
        if "llama-1b" in c.name or "1b" in c.name.lower():
            path = c
            break
    logger.info(f"Loading HF sequences from {path}")
    with path.open() as f:
        data = json.load(f)
    for row in data:
        yield row


def load_user_sequences_hf(dataset: str, cfg: SearchExplainabilityConfig) -> List[UserSequence]:
    """Load user sequences from GLoSS genqueries JSON (HF protocol).

    history_asins = seen_asins (all items except target, oldest→newest)
    target_asin   = 'asin' field
    """
    records = list(_iter_genqueries(cfg.hf_genqueries_dir(dataset)))
    seqs = []
    for row in records:
        history = list(row["seen_asins"])
        seqs.append({
            "reviewer_id": row["reviewer_id"],
            "target_asin": row["asin"],
            "history_asins": history,
            "history_length": len(history),
        })
    logger.info(f"  {len(seqs)} users (HF protocol) for {dataset}")
    return seqs


def load_user_sequences_idrec(
    dataset: str,
    cfg: SearchExplainabilityConfig,
    split: str = "test",
) -> List[UserSequence]:
    """Load user sequences from BSARec .txt + id maps (idrec protocol).

    For split="test":
      history_asins = all items except last
      target_asin   = last item in sequence

    For split="validation":
      history_asins = all items except the last two interactions
      target_asin   = second-to-last item in sequence
    """
    if split not in {"test", "validation"}:
        raise ValueError(f"Unsupported idrec split: {split}")

    txt_path = cfg.bsarec_txt_path(dataset)
    maps_dir = cfg.bsarec_maps_dir(dataset)
    item_id_to_asin = json.loads((maps_dir / "item_id_to_asin.json").read_text())
    user_id_to_reviewer = json.loads((maps_dir / "user_id_to_reviewer.json").read_text())

    seqs = []
    with txt_path.open() as f:
        for row_idx, line in enumerate(f):
            parts = line.strip().split()
            item_ids = [int(x) for x in parts[1:]]
            if split == "validation" and len(item_ids) < 2:
                continue
            asins = [item_id_to_asin.get(str(iid), str(iid)) for iid in item_ids]
            if split == "validation":
                history = asins[:-2]
                target = asins[-2]
            else:
                history = asins[:-1]
                target = asins[-1]
            reviewer_id = user_id_to_reviewer.get(str(row_idx), str(row_idx))
            seqs.append({
                "reviewer_id": reviewer_id,
                "target_asin": target,
                "history_asins": history,
                "history_length": len(history),
            })
    logger.info(f"  {len(seqs)} users (idrec {split} protocol) for {dataset}")
    return seqs


# ---------------------------------------------------------------------------
# Model hits / predictions
# ---------------------------------------------------------------------------

def load_model_hits(model: str, dataset: str, cfg: SearchExplainabilityConfig,
                    k: int = 5) -> Dict[str, Dict]:
    """Return {reviewer_id: {hit_k: bool, ndcg_k: float}} from per-user metrics JSONL.

    Works for both HF-only metric files (recall@5 only) and idrec prediction files.
    """
    path = cfg.model_hit_path(model, dataset)
    if path is None or not path.exists():
        logger.warning(f"Hit file not found for {model}/{dataset}: {path}")
        return {}
    df = pd.read_json(path, lines=True)
    result = {}
    k_col = f"recall@{k}"
    ndcg_col = f"ndcg@{k}"
    for _, row in df.iterrows():
        rid = row["reviewer_id"]
        result[rid] = {
            "hit": bool(row[k_col] > 0) if k_col in df.columns else False,
            "ndcg": float(row[ndcg_col]) if ndcg_col in df.columns else 0.0,
        }
    return result


def load_model_predictions(model: str, dataset: str, cfg: SearchExplainabilityConfig,
                           k: int = 5) -> Dict[str, Dict]:
    """Return {reviewer_id: {hit_k: bool, ndcg_k: float, pred_asins: list}} from predictions JSONL.

    Falls back to hit-only file if pred_path is not configured or does not exist.
    """
    pred_path = cfg.model_pred_path(model, dataset)
    if pred_path is not None and pred_path.exists():
        df = pd.read_json(pred_path, lines=True)
        result = {}
        for row in df.itertuples(index=False):
            rid = row.reviewer_id
            pred_asins = list(getattr(row, "pred_asins", []) or [])
            target = getattr(row, "answer_asin", None)
            hit = target in pred_asins[:k] if target else False
            result[rid] = {
                "hit": hit,
                "pred_asins": pred_asins[:k],
                "target_asin": target,
            }
        return result
    return load_model_hits(model, dataset, cfg, k=k)


# ---------------------------------------------------------------------------
# Existing LIS-by-position hit files (for overlay / sanity check)
# ---------------------------------------------------------------------------

def load_lis_position_hits(dataset: str, root: Path,
                            positions: List[int] = None) -> Dict[int, Dict[str, float]]:
    """Load pre-computed LIS BM25 by-position recall@5.

    Returns {position: {reviewer_id: recall@5}}.
    Positions correspond to bm25_by_position/{dataset}_from_end_{pos}.jsonl.
    """
    positions = positions or [1, 2, 3, 4, 5]
    result = {}
    base = root / "artifacts" / "raw" / "peruser_metrics" / "lis" / "bm25_by_position"
    for pos in positions:
        path = base / f"{dataset}_from_end_{pos}.jsonl"
        if not path.exists():
            logger.warning(f"LIS-position file not found: {path}")
            continue
        df = pd.read_json(path, lines=True)
        result[pos] = dict(zip(df["reviewer_id"], df["recall@5"]))
    return result
