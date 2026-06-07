#!/usr/bin/env python3
"""BM25 text-field ablation: pos1_hit@K and oracle5_hit@K across field combinations.

Usage (from repo root):
    python analysis/field_ablation.py \
        --datasets beauty sports toys ml1m steam \
        --ks 10 \
        --output artifacts/raw/outputs/field_ablation.csv
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import bm25s
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.config import SearchExplainabilityConfig
from analysis.hits import compute_hit_matrix
from analysis.loader import load_item_metadata, load_user_sequences_idrec

logger = logging.getLogger(__name__)

FIELD_COMBOS: List[Tuple[str, List[Dict[str, str]]]] = [
    ("title",                       [{"field": "title",       "prefix": "Title: "}]),
    ("brand",                       [{"field": "brand",       "prefix": "Brand: "}]),
    ("category",                    [{"field": "category",    "prefix": "Category: "}]),
    ("description",                 [{"field": "description", "prefix": "Description: "}]),
    ("title+brand",                 [{"field": "title",       "prefix": "Title: "},
                                     {"field": "brand",       "prefix": "Brand: "}]),
    ("title+category",              [{"field": "title",       "prefix": "Title: "},
                                     {"field": "category",   "prefix": "Category: "}]),
    ("title+description",           [{"field": "title",       "prefix": "Title: "},
                                     {"field": "description", "prefix": "Description: "}]),
    ("title+category+description",  [{"field": "title",       "prefix": "Title: "},
                                     {"field": "category",   "prefix": "Category: "},
                                     {"field": "description", "prefix": "Description: "}]),
    ("title+category+description+brand", [
                                     {"field": "title",       "prefix": "Title: "},
                                     {"field": "category",   "prefix": "Category: "},
                                     {"field": "description", "prefix": "Description: "},
                                     {"field": "brand",       "prefix": "Brand: "}]),
]


def build_nlang(row: dict, field_specs: List[Dict[str, str]]) -> str:
    parts = []
    for spec in field_specs:
        val = str(row.get(spec["field"], "") or "").strip()
        if val:
            parts.append(spec["prefix"] + val)
    return ", ".join(parts)


def build_field_corpus(
    meta_path: Path,
    field_specs: List[Dict[str, str]],
) -> Tuple[List[str], List[str]]:
    rows = []
    with meta_path.open() as f:
        for line in f:
            rows.append(__import__("json").loads(line))
    df = pd.DataFrame(rows).fillna("").astype(str)
    texts = [build_nlang(r, field_specs) for r in df.to_dict("records")]
    asins = df["asin"].tolist()
    return texts, asins


def get_field_cache(
    cache_dir: Path,
    field_label: str,
    corpus_texts: List[str],
    corpus_asins: List[str],
    top_m: int = 500,
    batch_size: int = 512,
) -> Dict[str, List[str]]:
    cache_path = cache_dir / f"bm25_{field_label}" / f"item_top{top_m}.parquet"
    if cache_path.exists():
        logger.info(f"Field cache exists: {cache_path}")
        df = pd.read_parquet(cache_path)
        return dict(zip(df["anchor_asin"], df["neighbors"]))

    logger.info(f"Building BM25 cache [{field_label}] over {len(corpus_texts)} items …")
    corpus_tokens = bm25s.tokenize(corpus_texts, stopwords="en", show_progress=False)
    retriever = bm25s.BM25()
    retriever.index(corpus_tokens)

    asin_arr = np.array(corpus_asins)
    total = len(corpus_texts)
    rows = []
    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        q_tokens = bm25s.tokenize(
            corpus_texts[start:end], stopwords="en", show_progress=False
        )
        k = min(top_m + 1, total)
        res, _ = retriever.retrieve(q_tokens, k=k, show_progress=False)
        for i, anchor_asin in enumerate(corpus_asins[start:end]):
            neighbors = [
                asin_arr[idx]
                for idx in res[i].tolist()
                if asin_arr[idx] != anchor_asin
            ][:top_m]
            rows.append({"anchor_asin": anchor_asin, "neighbors": neighbors})
        if (start // batch_size) % 20 == 0:
            logger.info(f"  {end}/{total} items done")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(cache_path, index=False)
    logger.info(f"Saved: {cache_path}")
    return dict(zip([r["anchor_asin"] for r in rows], [r["neighbors"] for r in rows]))


def run_ablation(
    datasets: List[str],
    cfg: SearchExplainabilityConfig,
    ks: List[int],
    positions: List[int],
    output_path: Path,
) -> pd.DataFrame:
    results = []

    for dataset in datasets:
        logger.info(f"\n{'='*60}\nDataset: {dataset}\n{'='*60}")
        meta_path = cfg.meta_corpus_path(dataset)
        cache_dir = cfg.cache_dir(dataset)
        seqs = load_user_sequences_idrec(dataset, cfg)

        for field_label, field_specs in FIELD_COMBOS:
            logger.info(f"  Fields: {field_label}")
            corpus_texts, corpus_asins = build_field_corpus(meta_path, field_specs)

            # Skip combos where all texts are empty (shouldn't happen, but guard)
            nonempty = sum(1 for t in corpus_texts if t.strip())
            if nonempty == 0:
                logger.warning(f"  All corpus texts empty for {field_label}/{dataset}, skip")
                continue

            bm25_cache = get_field_cache(
                cache_dir, field_label, corpus_texts, corpus_asins,
                top_m=cfg.top_m,
            )

            hm = compute_hit_matrix(
                seqs, bm25_cache, ks=ks, positions=positions,
                filter_seen=cfg.filter_seen("idrec"), top_m=cfg.top_m,
                random_seeds=None,
            )

            row: Dict = {"dataset": dataset, "fields": field_label, "n_users": len(hm)}
            for k in ks:
                row[f"pos1_hit@{k}"]   = hm[f"pos1_hit@{k}"].mean()
                row[f"oracle_hit@{k}"] = hm[f"oracle_hit@{k}"].mean()
            results.append(row)
            logger.info(
                f"    pos1@{ks[0]}={row[f'pos1_hit@{ks[0]}']:.4f}  "
                f"oracle@{ks[0]}={row[f'oracle_hit@{ks[0]}']:.4f}"
            )

    df = pd.DataFrame(results)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info(f"\nResults saved to {output_path}")
    return df


def print_table(df: pd.DataFrame, k: int = 10) -> None:
    datasets = df["dataset"].unique().tolist()
    field_order = [label for label, _ in FIELD_COMBOS]

    pos1_col = f"pos1_hit@{k}"
    oracle_col = f"oracle_hit@{k}"

    # pos1 table
    print(f"\n=== Last-item BM25@{k} (pos1_hit) ===")
    header = f"{'fields':<40}" + "".join(f"{d:>10}" for d in datasets)
    print(header)
    print("-" * len(header))
    for fl in field_order:
        vals = []
        for d in datasets:
            row = df[(df["dataset"] == d) & (df["fields"] == fl)]
            vals.append(f"{row[pos1_col].values[0]*100:.1f}%" if len(row) else "   -  ")
        print(f"{fl:<40}" + "".join(f"{v:>10}" for v in vals))

    # oracle table
    print(f"\n=== Recent-5 Oracle@{k} (oracle_hit) ===")
    print(header)
    print("-" * len(header))
    for fl in field_order:
        vals = []
        for d in datasets:
            row = df[(df["dataset"] == d) & (df["fields"] == fl)]
            vals.append(f"{row[oracle_col].values[0]*100:.1f}%" if len(row) else "   -  ")
        print(f"{fl:<40}" + "".join(f"{v:>10}" for v in vals))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+",
                        default=["beauty", "sports", "toys", "ml1m", "steam"])
    parser.add_argument("--ks", nargs="+", type=int, default=[10])
    parser.add_argument("--positions", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    parser.add_argument("--config", default="configs/search_explainability.yaml")
    parser.add_argument("--output", default="artifacts/raw/outputs/field_ablation.csv")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    cfg = SearchExplainabilityConfig(args.config)
    df = run_ablation(
        datasets=args.datasets,
        cfg=cfg,
        ks=args.ks,
        positions=args.positions,
        output_path=Path(args.output),
    )
    print_table(df, k=args.ks[0])
