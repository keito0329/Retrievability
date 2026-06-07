"""
Hit overlap analysis across SASRec, BSARec, TIGER, LIS-BM25, and BM25 variants.

For each dataset (beauty, sports, toys):
  1. Pairwise overlap matrix (SEHR-style: |A∩B| / |A_hits|, Jaccard: |A∩B| / |A∪B|)
  2. TIGER → LIS-BM25 improvement analysis (can BM25 explain the new hits?)

Models loaded:
  - SASRec          : idrec/SASRec/test_top100/{ds}_test.jsonl             recall@5
  - BSARec          : idrec/BSARec/test_top100/{ds}_test.jsonl             recall@5
  - LIS-BM25        : idrec/LIS-bm25/filtered_seen/{ds}_test.jsonl  recall@5
  - TIGER           : liger/results/tiger/Amazon_.../peruser_test_inset.jsonl  recall@10
  - BM25-LIS        : LIS/bm25/{ds}.jsonl                           recall@5
  - BM25-1b (RRF)   : bm25s/{ds}/llama-1b/{ds}_test_llama-1b.jsonl recall@5
  - BM25-8b (RRF)   : bm25s/{ds}/llama-8b/{ds}_test_llama-8b.jsonl recall@5
  - BM25-1b-filt    : bm25s_filtered/{ds}/llama-1b/...              recall@5
  - BM25-8b-filt    : bm25s_filtered/{ds}/llama-8b/...              recall@5

Usage:
  python analysis/hit_overlap_all_models.py [--dataset beauty|sports|toys|all] [--k 5]
"""

import argparse
import json
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
PMETRICS = REPO_ROOT / "artifacts" / "raw" / "peruser_metrics"

TIGER_DS_MAP = {
    "beauty": "Amazon_Beauty/tiger_gloss_Beauty_seed_42",
    "sports": "Amazon_Sports_and_Outdoors/tiger_gloss_Sports_and_Outdoors_seed_42",
    "toys":   "Amazon_Toys_and_Games/tiger_gloss_Toys_and_Games_seed_42",
}

LIGER_DS_MAP = {
    "beauty": "Amazon_Beauty/liger_Beauty_seed_42",
    "sports": "Amazon_Sports_and_Outdoors/liger_Sports_and_Outdoors_seed_42",
    "toys":   "Amazon_Toys_and_Games/liger_Toys_and_Games_seed_42",
}


def load_jsonl(path: Path) -> list[dict]:
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def load_hits(path: Path, recall_col: str) -> pd.Series:
    """Load reviewer_id → hit (bool) from a jsonl file."""
    records = load_jsonl(path)
    df = pd.DataFrame(records)
    df["hit"] = df[recall_col] > 0
    return df.set_index("reviewer_id")["hit"]


def get_model_paths(ds: str) -> dict[str, tuple[Path, str]]:
    """Return {model_name: (path, recall_col)} for a dataset."""
    tiger_subdir = TIGER_DS_MAP.get(ds)
    tiger_path = (
        REPO_ROOT / "third_party" / "liger" / "results" / "tiger" / tiger_subdir / "results" / "peruser_test_inset.jsonl"
        if tiger_subdir else None
    )
    liger_subdir = LIGER_DS_MAP.get(ds)
    liger_path = (
        REPO_ROOT / "third_party" / "liger" / "results" / "liger" / liger_subdir / "results" / "peruser_test_inset.jsonl"
        if liger_subdir else None
    )

    paths = {
        "SASRec":       (PMETRICS / "idrec" / "SASRec" / "test_top100" / f"{ds}_test.jsonl",                    "recall@5"),
        "BSARec":       (PMETRICS / "idrec" / "BSARec" / "test_top100" / f"{ds}_test.jsonl",                    "recall@5"),
        "LIS-BM25":     (PMETRICS / "idrec" / "LIS-bm25" / "filtered_seen" / f"{ds}_test.jsonl",               "recall@5"),
        "BM25-LIS":     (PMETRICS / "lis" / "bm25" / f"{ds}.jsonl",                                            "recall@5"),
        "BM25-1b":      (PMETRICS / "gloss" / "bm25" / ds / "llama-1b" / f"{ds}_test_llama-1b.jsonl",          "recall@5"),
        "BM25-8b":      (PMETRICS / "gloss" / "bm25" / ds / "llama-8b" / f"{ds}_test_llama-8b.jsonl",          "recall@5"),
        "BM25-1b-filt": (PMETRICS / "gloss" / "bm25_filtered" / ds / "llama-1b" / f"{ds}_test_llama-1b.jsonl", "recall@5"),
        "BM25-8b-filt": (PMETRICS / "gloss" / "bm25_filtered" / ds / "llama-8b" / f"{ds}_test_llama-8b.jsonl", "recall@5"),
    }
    if tiger_path:
        paths["TIGER"] = (tiger_path, "recall@10")
    if liger_path:
        paths["LIGER"] = (liger_path, "recall@10")
    return paths


def load_all_models(ds: str) -> dict[str, pd.Series]:
    """Load hit Series for all available models for a dataset."""
    model_hits = {}
    for name, (path, col) in get_model_paths(ds).items():
        if path.exists():
            model_hits[name] = load_hits(path, col)
        else:
            print(f"  [SKIP] {name}: {path} not found")
    return model_hits


def pairwise_overlap(model_hits: dict[str, pd.Series]) -> pd.DataFrame:
    """
    Compute pairwise SEHR (A→B): |hits_A ∩ hits_B| / |hits_A|
    Returns DataFrame where row=A, col=B.
    """
    names = list(model_hits.keys())
    sehr_mat = pd.DataFrame(index=names, columns=names, dtype=float)
    jaccard_mat = pd.DataFrame(index=names, columns=names, dtype=float)

    for a in names:
        for b in names:
            sa = model_hits[a]
            sb = model_hits[b]
            common_idx = sa.index.intersection(sb.index)
            ha = sa.loc[common_idx]
            hb = sb.loc[common_idx]

            n_a = ha.sum()
            n_both = (ha & hb).sum()
            n_either = (ha | hb).sum()

            sehr_mat.loc[a, b] = n_both / n_a if n_a > 0 else float("nan")
            jaccard_mat.loc[a, b] = n_both / n_either if n_either > 0 else float("nan")

    return sehr_mat, jaccard_mat


def summary_stats(model_hits: dict[str, pd.Series], ds: str) -> pd.DataFrame:
    rows = []
    for name, hits in model_hits.items():
        n_users = len(hits)
        n_hits = int(hits.sum())
        rows.append({
            "model": name,
            "dataset": ds,
            "n_users": n_users,
            "n_hits": n_hits,
            "recall": round(n_hits / n_users, 4) if n_users > 0 else 0,
        })
    return pd.DataFrame(rows)


def tiger_to_lisbm25_analysis(model_hits: dict[str, pd.Series], ds: str) -> None:
    """
    Analyse TIGER → LIS-BM25 improvement:
      - new hits (LIS-BM25 hit, TIGER miss)
      - lost hits (TIGER hit, LIS-BM25 miss)
      - what fraction of new hits are covered by BM25 variants
    """
    if "TIGER" not in model_hits or "LIS-BM25" not in model_hits:
        print(f"  [SKIP] TIGER or LIS-BM25 not available for {ds}")
        return

    tiger = model_hits["TIGER"]
    lis = model_hits["LIS-BM25"]
    common = tiger.index.intersection(lis.index)
    tiger_c = tiger.loc[common]
    lis_c = lis.loc[common]

    new_hits_idx = common[~tiger_c & lis_c]   # LIS-BM25 hit, TIGER miss
    lost_hits_idx = common[tiger_c & ~lis_c]  # TIGER hit, LIS-BM25 miss
    both_idx = common[tiger_c & lis_c]

    print(f"\n--- TIGER → LIS-BM25 improvement ({ds}) ---")
    print(f"  Common users    : {len(common)}")
    print(f"  TIGER hits      : {int(tiger_c.sum())} ({tiger_c.mean():.2%})")
    print(f"  LIS-BM25 hits   : {int(lis_c.sum())} ({lis_c.mean():.2%})")
    print(f"  Both hit        : {len(both_idx)} ({len(both_idx)/len(common):.2%})")
    print(f"  New (LIS only)  : {len(new_hits_idx)} ({len(new_hits_idx)/len(common):.2%})")
    print(f"  Lost (TIGER only): {len(lost_hits_idx)} ({len(lost_hits_idx)/len(common):.2%})")

    # For each BM25 variant, check coverage of new hits
    bm25_models = [k for k in model_hits if k.startswith("BM25")]
    if not bm25_models:
        return

    print(f"\n  BM25 coverage of NEW hits (LIS-BM25 hit but TIGER miss):")
    for bm25_name in bm25_models:
        bm25 = model_hits[bm25_name]
        common2 = new_hits_idx.intersection(bm25.index)
        if len(common2) == 0:
            print(f"    {bm25_name}: no common users")
            continue
        bm25_on_new = bm25.loc[common2]
        n_explained = int(bm25_on_new.sum())
        pct = n_explained / len(common2)
        print(f"    {bm25_name}: {n_explained}/{len(common2)} = {pct:.2%} of new hits also hit by BM25")

    print(f"\n  BM25 coverage of LOST hits (TIGER hit but LIS-BM25 miss):")
    for bm25_name in bm25_models:
        bm25 = model_hits[bm25_name]
        common3 = lost_hits_idx.intersection(bm25.index)
        if len(common3) == 0:
            print(f"    {bm25_name}: no common users")
            continue
        bm25_on_lost = bm25.loc[common3]
        n_exp = int(bm25_on_lost.sum())
        pct = n_exp / len(common3)
        print(f"    {bm25_name}: {n_exp}/{len(common3)} = {pct:.2%} of TIGER-only hits also hit by BM25")


def tiger_to_lisbm25_analysis_pair(model_hits: dict[str, pd.Series], ds: str,
                                    model_a: str = "TIGER", model_b: str = "LIGER") -> None:
    """Generic A→B improvement analysis: what fraction of B's new hits are covered by BM25?"""
    if model_a not in model_hits or model_b not in model_hits:
        return

    sa = model_hits[model_a]
    sb = model_hits[model_b]
    common = sa.index.intersection(sb.index)
    sa_c = sa.loc[common]
    sb_c = sb.loc[common]

    new_hits_idx = common[~sa_c & sb_c]
    lost_hits_idx = common[sa_c & ~sb_c]
    both_idx = common[sa_c & sb_c]

    print(f"\n--- {model_a} → {model_b} improvement ({ds}) ---")
    print(f"  Common users      : {len(common)}")
    print(f"  {model_a} hits   : {int(sa_c.sum())} ({sa_c.mean():.2%})")
    print(f"  {model_b} hits   : {int(sb_c.sum())} ({sb_c.mean():.2%})")
    print(f"  Both hit          : {len(both_idx)} ({len(both_idx)/len(common):.2%})")
    print(f"  New ({model_b} only): {len(new_hits_idx)} ({len(new_hits_idx)/len(common):.2%})")
    print(f"  Lost ({model_a} only): {len(lost_hits_idx)} ({len(lost_hits_idx)/len(common):.2%})")

    bm25_models = [k for k in model_hits if k.startswith("BM25")]
    if not bm25_models or len(new_hits_idx) == 0:
        return

    print(f"\n  BM25 coverage of NEW hits ({model_b} hit, {model_a} miss):")
    for bm25_name in bm25_models:
        bm25 = model_hits[bm25_name]
        common2 = new_hits_idx.intersection(bm25.index)
        if len(common2) == 0:
            continue
        n_exp = int(bm25.loc[common2].sum())
        print(f"    {bm25_name}: {n_exp}/{len(common2)} = {n_exp/len(common2):.2%}")


def analyse_dataset(ds: str) -> None:
    print(f"\n{'='*60}")
    print(f"Dataset: {ds.upper()}")
    print(f"{'='*60}")

    model_hits = load_all_models(ds)
    if not model_hits:
        print("  No models found.")
        return

    # Summary stats
    stats = summary_stats(model_hits, ds)
    print("\n[Per-model Hit Stats]")
    print(stats.to_string(index=False))

    # Pairwise SEHR
    sehr_mat, jaccard_mat = pairwise_overlap(model_hits)

    print("\n[Pairwise SEHR: |A∩B| / |A_hits| (row=A, col=B)]")
    print((sehr_mat * 100).round(1).to_string())

    print("\n[Pairwise Jaccard: |A∩B| / |A∪B|]")
    print((jaccard_mat * 100).round(1).to_string())

    # TIGER → LIS-BM25 / LIGER improvement analysis
    tiger_to_lisbm25_analysis(model_hits, ds)

    # TIGER → LIGER improvement: how much is explained by BM25?
    if "TIGER" in model_hits and "LIGER" in model_hits:
        tiger_to_lisbm25_analysis_pair(model_hits, ds, model_a="TIGER", model_b="LIGER")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="all",
                        help="Dataset: beauty | sports | toys | all")
    args = parser.parse_args()

    datasets = ["beauty", "sports", "toys"] if args.dataset == "all" else [args.dataset]
    for ds in datasets:
        analyse_dataset(ds)


if __name__ == "__main__":
    main()
