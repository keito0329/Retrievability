#!/usr/bin/env python3
"""Compare target-item popularity between text-searchable and non-searchable subsets.

Loads hit_matrix_bm25_idrec.parquet for each dataset, computes item popularity
from full interaction sequences, then runs statistical tests and saves plots.

Usage:
    python -m analysis.popularity_by_subset \
        --datasets beauty sports toys ml1m steam \
        --k 10 \
        --output artifacts/raw/outputs/popularity_analysis
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.config import SearchExplainabilityConfig
from analysis.loader import load_user_sequences_idrec

logger = logging.getLogger(__name__)

DATASET_DISPLAY = {
    "beauty": "Beauty",
    "sports": "Sports",
    "toys": "Toys",
    "ml1m": "ML-1M",
    "steam": "Steam",
}


# ---------------------------------------------------------------------------
# Popularity computation
# ---------------------------------------------------------------------------

def compute_item_popularity(sequences: List[Dict]) -> Dict[str, int]:
    """Count every occurrence of each item across all sequences (history + target)."""
    counts: Dict[str, int] = {}
    for seq in sequences:
        for asin in seq["history_asins"]:
            counts[asin] = counts.get(asin, 0) + 1
        counts[seq["target_asin"]] = counts.get(seq["target_asin"], 0) + 1
    return counts


# ---------------------------------------------------------------------------
# Per-dataset analysis
# ---------------------------------------------------------------------------

def analyse_dataset(
    dataset: str,
    cfg: SearchExplainabilityConfig,
    k: int,
) -> pd.DataFrame:
    hm_path = cfg.output_dir(dataset) / "hit_matrix_bm25_idrec.parquet"
    if not hm_path.exists():
        logger.warning(f"[{dataset}] hit_matrix not found: {hm_path}")
        return pd.DataFrame()

    hm = pd.read_parquet(hm_path)
    seqs = load_user_sequences_idrec(dataset, cfg)
    item_pop = compute_item_popularity(seqs)

    subset_col = f"pos1_hit@{k}"
    oracle_col = f"oracle_hit@{k}"

    rows = []
    for seq in seqs:
        rid = seq["reviewer_id"]
        if rid not in hm.index:
            continue
        pop = item_pop.get(seq["target_asin"], 0)
        rows.append({
            "reviewer_id": rid,
            "target_asin": seq["target_asin"],
            "popularity": pop,
            "pos1_hit": bool(hm.loc[rid, subset_col]),
            "oracle_hit": bool(hm.loc[rid, oracle_col]),
        })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Statistical summary
# ---------------------------------------------------------------------------

def summary_stats(df: pd.DataFrame, col: str = "pos1_hit") -> pd.DataFrame:
    easy = df.loc[df[col], "popularity"]
    hard = df.loc[~df[col], "popularity"]

    u_stat, p_mw = stats.mannwhitneyu(easy, hard, alternative="two-sided")
    ks_stat, p_ks = stats.ks_2samp(easy, hard)

    rows = []
    for label, series in [("searchable", easy), ("non-searchable", hard)]:
        rows.append({
            "subset": label,
            "n": len(series),
            "mean": series.mean(),
            "median": series.median(),
            "p25": series.quantile(0.25),
            "p75": series.quantile(0.75),
            "p90": series.quantile(0.90),
        })
    summary = pd.DataFrame(rows)
    summary["mannwhitney_p"] = p_mw
    summary["ks_p"] = p_ks
    return summary


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_cdf(axes, pop_easy: pd.Series, pop_hard: pd.Series, title: str) -> None:
    for series, label, color in [
        (pop_easy, "Searchable",     "#e74c3c"),
        (pop_hard, "Non-searchable", "#3498db"),
    ]:
        sorted_vals = np.sort(series.values)
        cdf = np.arange(1, len(sorted_vals) + 1) / len(sorted_vals)
        axes.plot(sorted_vals, cdf, label=label, color=color, linewidth=1.5)

    axes.set_xscale("log")
    axes.set_xlabel("Item popularity (log scale)", fontsize=9)
    axes.set_ylabel("CDF", fontsize=9)
    axes.set_title(title, fontsize=10)
    axes.legend(fontsize=8)
    axes.grid(True, alpha=0.3)


def plot_boxplot(axes, pop_easy: pd.Series, pop_hard: pd.Series, title: str) -> None:
    data = [pop_easy.values, pop_hard.values]
    bp = axes.boxplot(data, labels=["Searchable", "Non-\nsearchable"],
                      patch_artist=True, showfliers=False,
                      medianprops={"color": "black", "linewidth": 2})
    bp["boxes"][0].set_facecolor("#e74c3c")
    bp["boxes"][1].set_facecolor("#3498db")
    for patch in bp["boxes"]:
        patch.set_alpha(0.6)
    axes.set_yscale("log")
    axes.set_ylabel("Item popularity (log scale)", fontsize=9)
    axes.set_title(title, fontsize=10)
    axes.yaxis.set_major_formatter(mticker.ScalarFormatter())
    axes.grid(True, alpha=0.3, axis="y")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run(
    datasets: List[str],
    cfg: SearchExplainabilityConfig,
    k: int,
    output_dir: Path,
) -> pd.DataFrame:
    output_dir.mkdir(parents=True, exist_ok=True)

    all_dfs = {}
    summary_rows = []

    for dataset in datasets:
        logger.info(f"Analysing {dataset} …")
        df = analyse_dataset(dataset, cfg, k)
        if df.empty:
            continue
        all_dfs[dataset] = df

        stats_df = summary_stats(df, col="pos1_hit")
        for _, row in stats_df.iterrows():
            summary_rows.append({
                "dataset": dataset, **row.to_dict()
            })

        easy = df.loc[df["pos1_hit"], "popularity"]
        hard = df.loc[~df["pos1_hit"], "popularity"]
        n_easy, n_hard = len(easy), len(hard)
        frac_easy = n_easy / len(df) * 100
        mw_p = stats_df["mannwhitney_p"].iloc[0]
        logger.info(
            f"  searchable={n_easy} ({frac_easy:.1f}%)  "
            f"median_easy={easy.median():.0f}  median_hard={hard.median():.0f}  "
            f"MW p={mw_p:.3g}"
        )

    if not all_dfs:
        logger.error("No data loaded.")
        return pd.DataFrame()

    # ---- Summary CSV ----
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(output_dir / f"popularity_summary_k{k}.csv", index=False)
    logger.info(f"Summary saved: {output_dir}/popularity_summary_k{k}.csv")

    # ---- CDF plot (all datasets, one row) ----
    n_ds = len(all_dfs)
    fig_cdf, axes_cdf = plt.subplots(1, n_ds, figsize=(4 * n_ds, 3.5), constrained_layout=True)
    if n_ds == 1:
        axes_cdf = [axes_cdf]

    fig_box, axes_box = plt.subplots(1, n_ds, figsize=(3 * n_ds, 3.5), constrained_layout=True)
    if n_ds == 1:
        axes_box = [axes_box]

    for ax_c, ax_b, (dataset, df) in zip(axes_cdf, axes_box, all_dfs.items()):
        easy = df.loc[df["pos1_hit"], "popularity"]
        hard = df.loc[~df["pos1_hit"], "popularity"]
        title = DATASET_DISPLAY.get(dataset, dataset)
        plot_cdf(ax_c, easy, hard, title)
        plot_boxplot(ax_b, easy, hard, title)

    fig_cdf.suptitle(
        f"Target-item popularity: searchable vs non-searchable (BM25@{k}, pos1)",
        fontsize=11,
    )
    fig_box.suptitle(
        f"Target-item popularity: searchable vs non-searchable (BM25@{k}, pos1)",
        fontsize=11,
    )

    cdf_path = output_dir / f"popularity_cdf_k{k}.pdf"
    box_path = output_dir / f"popularity_boxplot_k{k}.pdf"
    fig_cdf.savefig(cdf_path, bbox_inches="tight")
    fig_box.savefig(box_path, bbox_inches="tight")
    plt.close("all")
    logger.info(f"Plots saved: {cdf_path}, {box_path}")

    # ---- Print table ----
    print_summary(summary_df, k)

    return summary_df


def print_summary(summary_df: pd.DataFrame, k: int) -> None:
    print(f"\n{'='*70}")
    print(f" Popularity comparison: searchable vs non-searchable (pos1_hit@{k})")
    print(f"{'='*70}")
    for dataset, grp in summary_df.groupby("dataset"):
        easy_row = grp[grp["subset"] == "searchable"].iloc[0]
        hard_row = grp[grp["subset"] == "non-searchable"].iloc[0]
        mw_p = easy_row["mannwhitney_p"]
        ks_p = easy_row["ks_p"]
        sig = "***" if mw_p < 0.001 else ("**" if mw_p < 0.01 else ("*" if mw_p < 0.05 else "n.s."))
        print(f"\n  {DATASET_DISPLAY.get(dataset, dataset)}")
        print(f"    {'':18s}  {'n':>7}  {'mean':>8}  {'median':>8}  {'p25':>7}  {'p75':>7}  {'p90':>7}")
        print(f"    {'searchable':18s}  {easy_row['n']:>7.0f}  {easy_row['mean']:>8.1f}"
              f"  {easy_row['median']:>8.1f}  {easy_row['p25']:>7.1f}"
              f"  {easy_row['p75']:>7.1f}  {easy_row['p90']:>7.1f}")
        print(f"    {'non-searchable':18s}  {hard_row['n']:>7.0f}  {hard_row['mean']:>8.1f}"
              f"  {hard_row['median']:>8.1f}  {hard_row['p25']:>7.1f}"
              f"  {hard_row['p75']:>7.1f}  {hard_row['p90']:>7.1f}")
        print(f"    Mann-Whitney U p={mw_p:.3g}  KS p={ks_p:.3g}  {sig}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+",
                        default=["beauty", "sports", "toys", "ml1m", "steam"])
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--config", default="configs/search_explainability.yaml")
    parser.add_argument("--output", default="artifacts/raw/outputs/popularity_analysis")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = SearchExplainabilityConfig(args.config)
    run(
        datasets=args.datasets,
        cfg=cfg,
        k=args.k,
        output_dir=Path(args.output),
    )
