"""Visualization for search-explainability analysis."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

PALETTE = ["#2196F3", "#4CAF50", "#FF9800", "#E91E63", "#9C27B0", "#00BCD4", "#FF5722"]
HATCH_PATTERNS = ["", "//", "xx", "..", "++", "--", "\\\\"]


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    logger.info(f"Saved figure: {path}")


# ---------------------------------------------------------------------------
# Figure 1: Position curve
# ---------------------------------------------------------------------------

def plot_position_curve(
    curve_df: pd.DataFrame,
    dataset: str,
    retriever: str,
    k: int,
    output_dir: Path,
) -> None:
    """Searchability curve: pos1..posN + oracle vs Search@K."""
    sub = curve_df[
        (curve_df["dataset"] == dataset)
        & (curve_df["retriever"] == retriever)
        & (curve_df["K"] == k)
        & (curve_df["anchor_position"].str.startswith("pos"))
    ].copy()
    oracle = curve_df[
        (curve_df["dataset"] == dataset)
        & (curve_df["retriever"] == retriever)
        & (curve_df["K"] == k)
        & (curve_df["anchor_position"].str.startswith("oracle"))
    ]

    if sub.empty:
        logger.warning(f"No position data for {dataset}/{retriever}/K={k}")
        return

    sub = sub.sort_values("anchor_position")
    positions = [p.replace("pos", "") for p in sub["anchor_position"]]
    rates = sub["search_rate"].values * 100

    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.bar(positions, rates, color=PALETTE[0], width=0.6, alpha=0.85, label="pos-d anchor")

    if not oracle.empty:
        oracle_rate = float(oracle.iloc[0]["search_rate"]) * 100
        ax.axhline(oracle_rate, color=PALETTE[1], linestyle="--", lw=1.8,
                   label=f"oracle pos1-{len(positions)} ({oracle_rate:.1f}%)")

    ax.set_xlabel("Anchor distance from end (d)", fontsize=11)
    ax.set_ylabel(f"Search Recall@{k} (%)", fontsize=11)
    ax.set_title(f"{dataset.capitalize()} – {retriever} anchor curve", fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.35)
    ax.set_ylim(bottom=0)

    _save(fig, output_dir / f"position_curve_{dataset}_{retriever}_K{k}.pdf")


def plot_position_curve_all_datasets(
    curve_df: pd.DataFrame,
    datasets: List[str],
    retriever: str,
    k: int,
    output_dir: Path,
) -> None:
    """Multi-panel position curve across all datasets."""
    n = len(datasets)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 3.5), sharey=False)
    if n == 1:
        axes = [axes]

    for ax, dataset in zip(axes, datasets):
        sub = curve_df[
            (curve_df["dataset"] == dataset)
            & (curve_df["retriever"] == retriever)
            & (curve_df["K"] == k)
            & (curve_df["anchor_position"].str.startswith("pos"))
        ].sort_values("anchor_position")
        oracle = curve_df[
            (curve_df["dataset"] == dataset)
            & (curve_df["retriever"] == retriever)
            & (curve_df["K"] == k)
            & (curve_df["anchor_position"].str.startswith("oracle"))
        ]
        if sub.empty:
            ax.set_visible(False)
            continue

        positions = [p.replace("pos", "") for p in sub["anchor_position"]]
        rates = sub["search_rate"].values * 100
        ax.bar(positions, rates, color=PALETTE[0], width=0.6, alpha=0.85)
        if not oracle.empty:
            oracle_rate = float(oracle.iloc[0]["search_rate"]) * 100
            ax.axhline(oracle_rate, color=PALETTE[1], linestyle="--", lw=1.5)
        ax.set_title(dataset.capitalize(), fontsize=11)
        ax.set_xlabel("Anchor pos (d)")
        ax.set_ylabel(f"Recall@{k} (%)" if dataset == datasets[0] else "")
        ax.grid(axis="y", alpha=0.35)

    fig.suptitle(f"{retriever} – anchor position curve", fontsize=12)
    fig.tight_layout()
    _save(fig, output_dir / f"position_curve_all_{retriever}_K{k}.pdf")


# ---------------------------------------------------------------------------
# Figure 2: Hit decomposition stacked bar
# ---------------------------------------------------------------------------

DECOMP_COLORS = {
    "LIS-BM25-explainable":     "#2196F3",
    "Recent-BM25-explainable":  "#64B5F6",
    "Historical-BM25-explainable": "#BBDEFB",
    "Dense-LIS-explainable":    "#4CAF50",
    "Recent-Dense-explainable": "#81C784",
    "Model-only":               "#FF9800",
    "Model-miss":               "#EEEEEE",
}


def plot_hit_decomposition(
    decomp_df: pd.DataFrame,
    dataset: str,
    k: int,
    output_dir: Path,
    models: Optional[List[str]] = None,
) -> None:
    """Stacked bar chart of hit categories per model."""
    sub = decomp_df[(decomp_df["dataset"] == dataset) & (decomp_df["K"] == k)].copy()
    if models:
        sub = sub[sub["model"].isin(models)]
    if sub.empty:
        return

    model_list = sub["model"].unique().tolist()
    cats = [c for c in DECOMP_COLORS if c in sub["category"].values]

    pivot = sub.pivot_table(
        index="model", columns="category", values="fraction_among_all_users", aggfunc="first"
    ).fillna(0)
    pivot = pivot.reindex(index=model_list, columns=cats, fill_value=0)

    fig, ax = plt.subplots(figsize=(max(5, len(model_list) * 1.5), 4))
    bottoms = np.zeros(len(model_list))
    for cat in cats:
        vals = pivot[cat].values if cat in pivot.columns else np.zeros(len(model_list))
        ax.bar(model_list, vals * 100, bottom=bottoms * 100,
               label=cat, color=DECOMP_COLORS.get(cat, "#999"),
               width=0.65, edgecolor="white", linewidth=0.5)
        bottoms += vals

    ax.set_ylabel(f"Fraction of users (%)", fontsize=11)
    ax.set_title(f"{dataset.capitalize()} – hit decomposition (K={k})", fontsize=11)
    ax.legend(loc="upper right", fontsize=7, framealpha=0.9)
    ax.set_ylim(0, 100)
    ax.grid(axis="y", alpha=0.3)
    plt.xticks(rotation=25, ha="right", fontsize=9)
    fig.tight_layout()
    _save(fig, output_dir / f"hit_decomposition_stacked_{dataset}_K{k}.pdf")


# ---------------------------------------------------------------------------
# Figure 3: Search-easy vs hard performance
# ---------------------------------------------------------------------------

def plot_subset_performance(
    subset_df: pd.DataFrame,
    dataset: str,
    k: int,
    subset_name_filter: str,
    output_dir: Path,
    models: Optional[List[str]] = None,
) -> None:
    """Grouped bar: overall / easy / hard recall per model."""
    sub = subset_df[
        (subset_df["dataset"] == dataset)
        & (subset_df["K"] == k)
        & (subset_df["subset_definition"].str.contains(subset_name_filter, regex=False))
    ].copy()
    if models:
        sub = sub[sub["model"].isin(models)]
    if sub.empty:
        return

    model_list = sub["model"].unique().tolist()
    kinds = ["easy", "hard"]
    n_models = len(model_list)
    x = np.arange(n_models)
    width = 0.28

    fig, ax = plt.subplots(figsize=(max(5, n_models * 1.8), 4))
    for j, kind in enumerate(kinds):
        kind_sub = sub[sub["subset_name"].str.endswith(kind)]
        rates = []
        for m in model_list:
            row = kind_sub[kind_sub["model"] == m]
            rates.append(float(row["recall"].values[0]) * 100 if not row.empty else 0.0)
        bars = ax.bar(x + (j - 0.5) * width, rates, width, label=f"Search-{kind}",
                      color=PALETTE[j], alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(model_list, rotation=25, ha="right", fontsize=9)
    ax.set_ylabel(f"Recall@{k} (%)", fontsize=11)
    ax.set_title(f"{dataset.capitalize()} – search-easy vs hard (K={k})", fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    _save(fig, output_dir / f"subset_performance_{dataset}_K{k}.pdf")


def plot_easy_hard_gap(
    subset_df: pd.DataFrame,
    dataset: str,
    k: int,
    subset_name_filter: str,
    output_dir: Path,
    models: Optional[List[str]] = None,
) -> None:
    """Bar chart of (easy_recall - hard_recall) gap per model."""
    sub = subset_df[
        (subset_df["dataset"] == dataset)
        & (subset_df["K"] == k)
        & (subset_df["subset_definition"].str.contains(subset_name_filter, regex=False))
    ].copy()
    if models:
        sub = sub[sub["model"].isin(models)]
    if sub.empty:
        return

    model_list = sub["model"].unique().tolist()
    gaps = []
    for m in model_list:
        easy = sub[(sub["model"] == m) & (sub["subset_name"].str.endswith("easy"))]["recall"]
        hard = sub[(sub["model"] == m) & (sub["subset_name"].str.endswith("hard"))]["recall"]
        gap = (float(easy.values[0]) - float(hard.values[0])) * 100 if len(easy) and len(hard) else 0.0
        gaps.append(gap)

    fig, ax = plt.subplots(figsize=(max(5, len(model_list) * 1.5), 3.5))
    colors = [PALETTE[2] if g > 0 else PALETTE[3] for g in gaps]
    ax.bar(model_list, gaps, color=colors, width=0.65, alpha=0.85)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylabel("Easy − Hard Recall@{k} gap (pp)", fontsize=11)
    ax.set_title(f"{dataset.capitalize()} – Search-easy vs hard gap (K={k})", fontsize=11)
    ax.grid(axis="y", alpha=0.3)
    plt.xticks(rotation=25, ha="right", fontsize=9)
    fig.tight_layout()
    _save(fig, output_dir / f"search_easy_hard_gap_{dataset}_K{k}.pdf")


# ---------------------------------------------------------------------------
# Figure 4: SEHR comparison across models
# ---------------------------------------------------------------------------

def plot_sehr(
    sehr_df: pd.DataFrame,
    dataset: str,
    k: int,
    search_definition: str,
    output_dir: Path,
) -> None:
    """Bar chart of SEHR per model."""
    sub = sehr_df[
        (sehr_df["dataset"] == dataset)
        & (sehr_df["k"] == k)
        & (sehr_df["search_definition"] == search_definition)
    ].copy()
    if sub.empty:
        return

    sub = sub.sort_values("SEHR", ascending=False)
    fig, ax = plt.subplots(figsize=(max(5, len(sub) * 1.5), 3.5))
    ax.bar(sub["model"], sub["SEHR"] * 100, color=PALETTE[0], width=0.65, alpha=0.85)
    ax.set_ylabel(f"SEHR@{k} (%)", fontsize=11)
    ax.set_title(f"{dataset.capitalize()} – SEHR ({search_definition}, K={k})", fontsize=11)
    ax.set_ylim(0, 100)
    ax.grid(axis="y", alpha=0.3)
    plt.xticks(rotation=25, ha="right", fontsize=9)
    fig.tight_layout()
    _save(fig, output_dir / f"sehr_{dataset}_{search_definition.replace(' ', '_')}_K{k}.pdf")
