"""Per-user search hit computation from item-to-item cache + user sequences.

For each user, computes search hits at each anchor position and K value.
Output: DataFrame with one row per user, columns like pos1_hit@5,
pos2_hit@10, oracle_hit@5, historical_hit@5, etc.
"""
from __future__ import annotations

import logging
import random
from typing import Dict, List, Optional, Set

import pandas as pd

logger = logging.getLogger(__name__)

# Sentinel for "not enough history"
MISSING = None


# ---------------------------------------------------------------------------
# Core hit computation
# ---------------------------------------------------------------------------

def _get_anchor_neighbors(
    history: List[str],
    pos: int,
    cache: Dict[str, List[str]],
    top_m: int,
) -> Optional[List[str]]:
    """Return top-M neighbors for anchor at position pos (1=last, 2=second-last, ...).

    Returns None if history is too short for this position.
    """
    if len(history) < pos:
        return None
    anchor = history[-pos]
    return cache.get(anchor, [])[:top_m]


def _check_hit(
    target: str,
    neighbors: List[str],
    seen: Set[str],
    k: int,
    filter_seen: bool,
) -> bool:
    """Return True if target is in the top-K neighbors after optional seen filtering."""
    if filter_seen:
        filtered = [n for n in neighbors if n not in seen]
    else:
        filtered = list(neighbors)
    return target in filtered[:k]


def compute_user_hit_row(
    reviewer_id: str,
    target: str,
    history: List[str],
    cache: Dict[str, List[str]],
    ks: List[int],
    positions: List[int],
    filter_seen: bool,
    top_m: int,
    random_seeds: Optional[List[int]] = None,
) -> Dict:
    """Compute all search-hit indicators for one user.

    Returns a flat dict of {pos{d}_hit@{k}: bool, oracle_hit@{k}: bool, ...}
    """
    seen: Set[str] = set(history) if filter_seen else set()
    row: Dict = {"reviewer_id": reviewer_id, "target_asin": target, "history_length": len(history)}

    # Per-position hits
    pos_neighbors: Dict[int, Optional[List[str]]] = {}
    for pos in positions:
        neighbors = _get_anchor_neighbors(history, pos, cache, top_m)
        pos_neighbors[pos] = neighbors
        row[f"valid_pos{pos}"] = neighbors is not None
        for k in ks:
            if neighbors is None:
                row[f"pos{pos}_hit@{k}"] = MISSING
            else:
                row[f"pos{pos}_hit@{k}"] = _check_hit(target, neighbors, seen, k, filter_seen)

    # Oracle (any position) hits
    for k in ks:
        valid_pos = [p for p in positions if pos_neighbors[p] is not None]
        if not valid_pos:
            row[f"oracle_hit@{k}"] = MISSING
            row[f"oracle_rank@{k}"] = MISSING
            continue
        oracle_hit = any(
            _check_hit(target, pos_neighbors[p], seen, k, filter_seen)
            for p in valid_pos
        )
        row[f"oracle_hit@{k}"] = oracle_hit

        # Oracle rank: best rank of target across positions
        best_rank = None
        for p in valid_pos:
            nb = list(pos_neighbors[p])
            if filter_seen:
                nb = [n for n in nb if n not in seen]
            if target in nb:
                rank = nb.index(target) + 1
                if best_rank is None or rank < best_rank:
                    best_rank = rank
        row[f"oracle_rank@{k}"] = best_rank

    # Recent-m union hits (pos1 OR pos2 OR ... OR posm)
    for max_pos in positions:
        valid_pos = [p for p in positions if p <= max_pos and pos_neighbors[p] is not None]
        for k in ks:
            if not valid_pos:
                row[f"recent{max_pos}_hit@{k}"] = MISSING
            else:
                row[f"recent{max_pos}_hit@{k}"] = any(
                    _check_hit(target, pos_neighbors[p], seen, k, filter_seen)
                    for p in valid_pos
                )

    # Historical searchability: any item in the user's full history can act as
    # the anchor. This is an upper bound over all available history anchors,
    # distinct from the recent-window oracle over `positions`.
    historical_neighbors: Dict[int, List[str]] = {}
    for pos_from_end, anchor in enumerate(reversed(history), start=1):
        neighbors = cache.get(anchor)
        if neighbors is not None:
            historical_neighbors[pos_from_end] = neighbors[:top_m]

    row["valid_historical"] = bool(historical_neighbors)
    for k in ks:
        if not historical_neighbors:
            row[f"historical_hit@{k}"] = MISSING
            row[f"historical_best_position@{k}"] = MISSING
            row[f"historical_best_rank@{k}"] = MISSING
            continue

        best_position = None
        best_rank = None
        for pos_from_end, neighbors in historical_neighbors.items():
            nb = [n for n in neighbors if n not in seen] if filter_seen else list(neighbors)
            if target not in nb[:k]:
                continue
            rank = nb.index(target) + 1
            if best_rank is None or rank < best_rank:
                best_rank = rank
                best_position = pos_from_end

        row[f"historical_hit@{k}"] = best_rank is not None
        row[f"historical_best_position@{k}"] = best_position
        row[f"historical_best_rank@{k}"] = best_rank

    # Random anchor baseline (sample one item from history uniformly)
    if random_seeds is not None and history:
        for seed in random_seeds:
            rng = random.Random(seed)
            rand_anchor = rng.choice(history)
            rand_neighbors = cache.get(rand_anchor, [])[:top_m]
            for k in ks:
                row[f"random_hit@{k}_seed{seed}"] = _check_hit(
                    target, rand_neighbors, seen, k, filter_seen
                )

    return row


# ---------------------------------------------------------------------------
# Batch computation
# ---------------------------------------------------------------------------

def compute_hit_matrix(
    sequences: List[Dict],
    cache: Dict[str, List[str]],
    ks: List[int],
    positions: List[int],
    filter_seen: bool,
    top_m: int,
    random_seeds: Optional[List[int]] = None,
    log_interval: int = 5000,
) -> pd.DataFrame:
    """Compute per-user hit matrix for all positions, Ks, and oracle.

    Parameters
    ----------
    sequences : list of UserSequence dicts
    cache     : {anchor_asin: [neighbor_asins]} from cache module
    ks        : list of K values
    positions : list of anchor positions (1=last, 2=second-last, ...)
    filter_seen : whether to remove seen items before checking top-K
    top_m     : max neighbors to use from cache
    random_seeds : if set, compute random-anchor baseline with these seeds

    Returns
    -------
    DataFrame with one row per user; bool/None columns per pos/K combination.
    """
    logger.info(
        f"Computing hit matrix: {len(sequences)} users, "
        f"positions={positions}, ks={ks}, filter_seen={filter_seen}"
    )
    rows = []
    for i, seq in enumerate(sequences):
        row = compute_user_hit_row(
            reviewer_id=seq["reviewer_id"],
            target=seq["target_asin"],
            history=seq["history_asins"],
            cache=cache,
            ks=ks,
            positions=positions,
            filter_seen=filter_seen,
            top_m=top_m,
            random_seeds=random_seeds,
        )
        rows.append(row)
        if (i + 1) % log_interval == 0:
            logger.info(f"  {i + 1}/{len(sequences)} users processed")

    df = pd.DataFrame(rows)
    df = df.set_index("reviewer_id")
    logger.info(f"Hit matrix: {df.shape}")
    return df
