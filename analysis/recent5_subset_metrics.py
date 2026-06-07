#!/usr/bin/env python3
"""Compute Recall@10/NDCG@10 by BM25 recent-5 searchable subsets.

The subset split is based on the idrec BM25 hit matrix:
  - bm25_recent5_hit:  recent5_hit@10 is true
  - bm25_recent5_miss: recent5_hit@10 is false

DirectLinear rows are reconstructed from the existing candidate caches using
the validation-selected weights saved in rrf_ablation_rec5_direct_linear_sum.csv.
GLoSS@10 is recomputed from genqueries when a cached @10 per-user file is not
already present under artifacts/raw/outputs/recent5_subset_eval/gloss_k10/.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.rrf_ablation import (  # noqa: E402
    add_rank_features,
    cache_paths,
    normalize_candidate_search_sources,
    score_variant,
)

K = 10
DATASETS = ["beauty", "sports", "toys", "ml1m", "steam"]
SUBSET_COL = f"recent5_hit@{K}"
OUT_DIR = ROOT / "artifacts/raw/outputs/recent5_subset_eval"

GLOSS_LABELS = {
    "llama-1b": "GLoSS-1B",
    "llama-3b": "GLoSS-3B",
    "llama-8b": "GLoSS-8B",
}


def ndcg_at_k(answer: object, preds: list[object], k: int = K) -> float:
    topk = preds[:k]
    if answer not in topk:
        return 0.0
    rank = topk.index(answer) + 1
    return 1.0 / math.log2(rank + 1)


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def load_recent5_subset(dataset: str) -> pd.Series | None:
    path = ROOT / f"artifacts/raw/outputs/search_explainability/{dataset}/hit_matrix_bm25_idrec.parquet"
    if not path.exists():
        logging.warning("Missing hit matrix: %s", rel(path))
        return None
    df = pd.read_parquet(path, columns=[SUBSET_COL])
    return df[SUBSET_COL].fillna(False).astype(bool)


def load_prediction_metrics(path: Path, k: int = K) -> pd.DataFrame | None:
    if not path.exists():
        return None
    rows = []
    with path.open() as f:
        for line in f:
            rec = json.loads(line)
            reviewer_id = str(rec["reviewer_id"])
            if "pred_asins" in rec and "answer_asin" in rec:
                answer = rec["answer_asin"]
                preds = list(rec.get("pred_asins") or [])
            else:
                answer = rec.get("answer_item_id")
                preds = list(rec.get("pred_item_ids") or [])
            recall = 1.0 if answer in preds[:k] else 0.0
            rows.append(
                {
                    "reviewer_id": reviewer_id,
                    f"recall@{k}": recall,
                    f"ndcg@{k}": ndcg_at_k(answer, preds, k),
                }
            )
    return pd.DataFrame(rows).set_index("reviewer_id")


def load_metric_jsonl(path: Path, k: int = K) -> pd.DataFrame | None:
    if not path.exists():
        return None
    rows = []
    with path.open() as f:
        for line in f:
            rec = json.loads(line)
            if f"recall@{k}" not in rec or f"ndcg@{k}" not in rec:
                return None
            rows.append(
                {
                    "reviewer_id": str(rec["reviewer_id"]),
                    f"recall@{k}": float(rec.get(f"recall@{k}", 0.0) or 0.0),
                    f"ndcg@{k}": float(rec.get(f"ndcg@{k}", 0.0) or 0.0),
                }
            )
    return pd.DataFrame(rows).set_index("reviewer_id")


def per_user_metrics_from_candidate_scores(
    df: pd.DataFrame,
    scores: np.ndarray,
    k: int = K,
) -> pd.DataFrame:
    rank = pd.Series(scores, index=df.index).groupby(df["reviewer_id"]).rank(
        method="first",
        ascending=False,
    )
    label = df["label"].to_numpy(dtype="float32")
    rank_values = rank.to_numpy(dtype="float32")
    hit = (label > 0) & (rank_values <= k)
    gain = np.where(hit, 1.0 / np.log2(rank_values + 1.0), 0.0)

    tmp = pd.DataFrame(
        {
            "reviewer_id": df["reviewer_id"].astype(str).to_numpy(),
            f"recall@{k}": hit.astype("float32"),
            f"ndcg@{k}": gain.astype("float32"),
        }
    )
    return tmp.groupby("reviewer_id", sort=False)[[f"recall@{k}", f"ndcg@{k}"]].sum()


def load_direct_linear_metrics(dataset: str, model: str, k: int = K) -> tuple[pd.DataFrame | None, str | None]:
    weights_path = ROOT / "artifacts/raw/outputs/rrf_ablation_rec5_direct_linear_sum.csv"
    if not weights_path.exists():
        return None, None
    weights = pd.read_csv(weights_path)
    sub = weights[
        (weights["dataset"] == dataset)
        & (weights["model"] == model)
        & (weights["variant"] == "direct_rec5_sum")
    ]
    if sub.empty:
        return None, None
    best_w = float(sub.iloc[0]["best_w"])

    sources = normalize_candidate_search_sources(["recent5_linear_recency"])
    _, test_path = cache_paths(dataset, model, sources)
    if not test_path.exists():
        return None, None
    df = pd.read_pickle(test_path)
    if "base_rrf" in df.columns:
        df = df.drop(columns=["base_rrf"])
    df = add_rank_features(df, rank_score_mode="linear")
    scores = score_variant(df, "direct_rec5_sum", best_w)
    source = f"{rel(weights_path)} + {rel(test_path)}"
    return per_user_metrics_from_candidate_scores(df, scores, k), source


def tiger_result_dir(dataset: str) -> Path | None:
    rel_dir = {
        "beauty": "Amazon_Beauty/tiger_gloss_Beauty_seed_42",
        "sports": "Amazon_Sports_and_Outdoors/tiger_gloss_Sports_and_Outdoors_seed_42",
        "toys": "Amazon_Toys_and_Games/tiger_gloss_Toys_and_Games_seed_42",
        "ml1m": "Amazon_ml1m/tiger_gloss_ml1m_seed_42",
        "steam": "steam_steam/tiger_gloss_steam_full_seed_42",
    }.get(dataset)
    return ROOT / "third_party/liger/results/tiger" / rel_dir / "results" if rel_dir else None


def liger_result_dir(dataset: str) -> Path | None:
    rel_dir = {
        "beauty": "Amazon_Beauty/liger_Beauty_seed_42",
        "sports": "Amazon_Sports_and_Outdoors/liger_Sports_and_Outdoors_seed_42",
        "toys": "Amazon_Toys_and_Games/liger_Toys_and_Games_seed_42",
        "ml1m": "Amazon_ml1m/liger_ml1m_seed_42",
        "steam": "steam_steam/liger_steam_seed_42",
    }.get(dataset)
    return ROOT / "third_party/liger/results/liger" / rel_dir / "results" if rel_dir else None


def find_gloss_genqueries(dataset: str, model_size: str) -> Path | None:
    root = ROOT / "artifacts/raw/genqueries" / dataset
    if not root.exists():
        return None
    size_token = model_size.split("-")[-1].lower()
    candidates = sorted(root.rglob("*test*.json"))
    for path in candidates:
        if size_token in path.name.lower():
            return path
    return None


def ensure_gloss_k10_metrics(
    dataset: str,
    model_size: str,
    refresh: bool,
    retrieval_depth: int,
) -> tuple[pd.DataFrame | None, str | None]:
    genq_path = find_gloss_genqueries(dataset, model_size)
    if genq_path is None:
        return None, None

    out_path = OUT_DIR / "gloss_k10" / dataset / model_size / f"{dataset}_test_{model_size}.jsonl"
    metrics = None if refresh else load_metric_jsonl(out_path, K)
    if metrics is None:
        from src.gloss.idrec.evaluate_gloss_filtered import evaluate_gloss_bm25_filtered

        logging.info("Recomputing GLoSS@10: %s/%s", dataset, model_size)
        evaluate_gloss_bm25_filtered(
            dataset=dataset,
            model_size=model_size,
            k=K,
            filter_seen=True,
            retrieval_depth=retrieval_depth,
            output_path=out_path,
            genqueries_override=genq_path,
        )
        metrics = load_metric_jsonl(out_path, K)
    return metrics, rel(out_path)


def summarize_model(
    metrics: pd.DataFrame,
    subset: pd.Series,
    model: str,
    dataset: str,
    source_path: str,
    note: str = "",
) -> list[dict]:
    common = metrics.index.intersection(subset.index)
    if len(common) == 0:
        return []
    m = metrics.loc[common]
    s = subset.loc[common].astype(bool)
    rows = []
    for subset_name, mask in [
        ("bm25_recent5_hit", s),
        ("bm25_recent5_miss", ~s),
    ]:
        ids = common[mask.to_numpy()]
        part = m.loc[ids]
        n = len(part)
        rows.append(
            {
                "dataset": dataset,
                "model": model,
                "subset": subset_name,
                "K": K,
                "n_common": int(len(common)),
                "n_subset": int(n),
                "subset_rate": float(n / len(common)) if len(common) else float("nan"),
                "recall@10": float(part[f"recall@{K}"].mean()) if n else float("nan"),
                "ndcg@10": float(part[f"ndcg@{K}"].mean()) if n else float("nan"),
                "recall@10_pct": float(part[f"recall@{K}"].mean() * 100) if n else float("nan"),
                "ndcg@10_pct": float(part[f"ndcg@{K}"].mean() * 100) if n else float("nan"),
                "source_path": source_path,
                "note": note,
            }
        )
    return rows


def model_metric_sources(
    dataset: str,
    refresh_gloss: bool,
    retrieval_depth: int,
) -> Iterable[tuple[str, pd.DataFrame, str, str]]:
    for model in ["SASRec", "BSARec"]:
        path = ROOT / f"artifacts/raw/peruser_metrics/idrec/{model}/test_top100/{dataset}_predictions.jsonl"
        metrics = load_prediction_metrics(path, K)
        if metrics is not None:
            yield model, metrics, rel(path), "full-catalog, filter_seen=True"

    for model in ["SASRec", "BSARec"]:
        metrics, source = load_direct_linear_metrics(dataset, model, K)
        if metrics is not None and source is not None:
            yield f"{model}+DirectLinear", metrics, source, "candidate cache, validation-selected direct_rec5_sum"

    base = tiger_result_dir(dataset)
    if base is not None:
        path = base / "peruser_test_all_genret_5_10_20_filtered_seen.jsonl"
        metrics = load_metric_jsonl(path, K)
        if metrics is not None:
            yield "TIGER", metrics, rel(path), "genret, filter_seen=True"

    base = liger_result_dir(dataset)
    if base is not None:
        for label, method in [
            ("LIGER-genret", "genret"),
            ("LIGER-dense", "dense"),
            ("LIGER-uni", "uni_gen20"),
        ]:
            path = base / f"peruser_test_all_{method}_5_10_20_filtered_seen.jsonl"
            metrics = load_metric_jsonl(path, K)
            if metrics is not None:
                yield label, metrics, rel(path), "filter_seen=True"

    for model_size, label in GLOSS_LABELS.items():
        metrics, source = ensure_gloss_k10_metrics(dataset, model_size, refresh_gloss, retrieval_depth)
        if metrics is not None and source is not None:
            yield label, metrics, source, "BM25 title, filter_seen=True, recomputed at K=10"


def run(datasets: list[str], refresh_gloss: bool, retrieval_depth: int) -> pd.DataFrame:
    rows = []
    for dataset in datasets:
        subset = load_recent5_subset(dataset)
        if subset is None:
            continue
        logging.info(
            "%s recent5_hit@10: %d/%d",
            dataset,
            int(subset.sum()),
            len(subset),
        )
        for model, metrics, source, note in model_metric_sources(dataset, refresh_gloss, retrieval_depth):
            rows.extend(summarize_model(metrics, subset, model, dataset, source, note))

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    order = {ds: i for i, ds in enumerate(DATASETS)}
    model_order = {
        name: i
        for i, name in enumerate(
            [
                "SASRec",
                "BSARec",
                "SASRec+DirectLinear",
                "BSARec+DirectLinear",
                "TIGER",
                "LIGER-genret",
                "LIGER-dense",
                "LIGER-uni",
                "GLoSS-1B",
                "GLoSS-3B",
                "GLoSS-8B",
            ]
        )
    }
    subset_order = {"bm25_recent5_hit": 0, "bm25_recent5_miss": 1}
    df["_ds_order"] = df["dataset"].map(order).fillna(999)
    df["_model_order"] = df["model"].map(model_order).fillna(999)
    df["_subset_order"] = df["subset"].map(subset_order).fillna(999)
    df = df.sort_values(["_ds_order", "_model_order", "_subset_order", "model"]).drop(
        columns=["_ds_order", "_model_order", "_subset_order"]
    )
    return df.reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=DATASETS, choices=DATASETS)
    parser.add_argument("--refresh-gloss", action="store_true")
    parser.add_argument("--gloss-retrieval-depth", type=int, default=250)
    parser.add_argument(
        "--output",
        default=str(OUT_DIR / "recent5_subset_metrics_k10.csv"),
    )
    parser.add_argument("--markdown", action="store_true")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    df = run(args.datasets, args.refresh_gloss, args.gloss_retrieval_depth)
    if df.empty:
        raise SystemExit("No rows computed.")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Saved: {out_path}")

    table = df[
        [
            "dataset",
            "model",
            "subset",
            "n_subset",
            "recall@10_pct",
            "ndcg@10_pct",
        ]
    ].copy()
    table["recall@10_pct"] = table["recall@10_pct"].map(lambda x: f"{x:.2f}")
    table["ndcg@10_pct"] = table["ndcg@10_pct"].map(lambda x: f"{x:.2f}")
    if args.markdown:
        print(table.to_markdown(index=False))
    else:
        print(table.to_string(index=False))


if __name__ == "__main__":
    main()
