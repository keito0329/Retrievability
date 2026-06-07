"""Auto-generate analysis_report.md from result DataFrames."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd


def _fmt(v, pct=False, dp=2) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "N/A"
    if pct:
        return f"{v * 100:.{dp}f}%"
    return f"{v:.{dp}f}"


def generate_report(
    datasets: List[str],
    curve_df: pd.DataFrame,
    anchor_df: Optional[pd.DataFrame],
    sehr_df: pd.DataFrame,
    subset_df: pd.DataFrame,
    decomp_df: pd.DataFrame,
    output_path: Path,
    k: int = 5,
    retriever: str = "BM25",
    has_dense: bool = False,
) -> str:
    lines = [
        "# Search-Explainability Analysis Report",
        "",
        f"> Generated automatically. Primary K={k}, retriever={retriever}.",
        "",
    ]

    # ------------------------------------------------------------------
    # Section 1: Anchor searchability hierarchy
    # ------------------------------------------------------------------
    lines += ["## 1. Anchor Searchability Hierarchy", ""]
    pos1_rows = curve_df[
        (curve_df["K"] == k)
        & (curve_df["anchor_position"] == "pos1")
        & (curve_df["retriever"] == retriever)
    ]
    oracle_rows = curve_df[
        (curve_df["K"] == k)
        & (curve_df["anchor_position"].str.startswith("oracle"))
        & (curve_df["retriever"] == retriever)
    ]

    lines.append(f"| Dataset | Last-item {retriever}@{k} | oracle-pos1-5@{k} | oracle/pos1 ratio |")
    lines.append("|---------|---------|---------|---------|")
    for ds in datasets:
        p1 = pos1_rows[pos1_rows["dataset"] == ds]
        or_ = oracle_rows[oracle_rows["dataset"] == ds]
        p1_rate = float(p1["search_rate"].values[0]) if not p1.empty else float("nan")
        or_rate = float(or_["search_rate"].values[0]) if not or_.empty else float("nan")
        ratio = or_rate / p1_rate if p1_rate > 0 else float("nan")
        lines.append(f"| {ds} | {_fmt(p1_rate, pct=True)} | {_fmt(or_rate, pct=True)} | {_fmt(ratio)} |")
    lines.append("")

    if anchor_df is not None and not anchor_df.empty:
        anchor_sub = anchor_df[
            (anchor_df["K"] == k)
            & (anchor_df["retriever"] == retriever)
        ]
        lines.append(f"| Dataset | Last-item | Recent pos1-5 | Historical | Search-hard (historical) |")
        lines.append("|---------|---------:|--------------:|-----------:|--------------------------:|")
        for ds in datasets:
            ds_sub = anchor_sub[anchor_sub["dataset"] == ds]
            def rate(typ: str, scope: str) -> float:
                row = ds_sub[
                    (ds_sub["searchability_type"] == typ)
                    & (ds_sub["anchor_scope"] == scope)
                ]
                return float(row.iloc[0]["rate"]) if not row.empty else float("nan")
            lines.append(
                f"| {ds} | {_fmt(rate('Last-Item Searchability', 'pos1'), pct=True)} "
                f"| {_fmt(rate('Recent-Anchor Searchability', 'pos1-5'), pct=True)} "
                f"| {_fmt(rate('Historical Searchability', 'all_history'), pct=True)} "
                f"| {_fmt(rate('Search-hard', 'not_all_history'), pct=True)} |"
            )
        lines.append("")

    # ------------------------------------------------------------------
    # Section 2: SEHR per model
    # ------------------------------------------------------------------
    lines += ["## 2. SearchExplainableHitRate (SEHR)", ""]
    sub_sehr = sehr_df[sehr_df["k"] == k].copy() if not sehr_df.empty else pd.DataFrame()
    if not sub_sehr.empty:
        selected_defs = [
            "BM25-pos1",
            "BM25-oracle-pos1-5",
            "BM25-historical",
            "BM25∪Dense-pos1",
            "BM25∪Dense-oracle-pos1-5",
        ]
        available_defs = [d for d in selected_defs if d in set(sub_sehr["search_definition"])]
        if not available_defs:
            available_defs = ["BM25-pos1"]

        lines.append(f"| Dataset | Model | " + " | ".join(available_defs) + " |")
        lines.append("|---------|-------|" + "|".join(["---------:"] * len(available_defs)) + "|")
        for ds in datasets:
            for m in sub_sehr[sub_sehr["dataset"] == ds]["model"].drop_duplicates():
                vals = []
                for d in available_defs:
                    row = sub_sehr[
                        (sub_sehr["dataset"] == ds)
                        & (sub_sehr["model"] == m)
                        & (sub_sehr["search_definition"] == d)
                    ]
                    vals.append(_fmt(float(row.iloc[0]["SEHR"]), pct=True) if not row.empty else "N/A")
                lines.append(f"| {ds} | {m} | " + " | ".join(vals) + " |")
        lines.append("")

    # ------------------------------------------------------------------
    # Section 3: Search-easy / Search-hard subset ratio
    # ------------------------------------------------------------------
    lines += ["## 3. Search-easy / Search-hard Subset Analysis", ""]
    if not subset_df.empty:
        for ds in datasets:
            ratio = float("nan")
            if anchor_df is not None and not anchor_df.empty:
                ds_anchor = anchor_df[
                    (anchor_df["dataset"] == ds)
                    & (anchor_df["retriever"] == retriever)
                    & (anchor_df["K"] == k)
                    & (anchor_df["searchability_type"] == "Last-Item Searchability")
                    & (anchor_df["anchor_scope"] == "pos1")
                ]
                if not ds_anchor.empty:
                    ratio = float(ds_anchor.iloc[0]["rate"])
            if math.isnan(ratio):
                continue
            lines.append(f"**{ds.capitalize()}**: search-easy fraction = {_fmt(ratio, pct=True)}")
        lines.append("")

        lines.append(f"| Dataset | Model | Overall@{k} | Easy@{k} | Hard@{k} | Easy/Hard ratio |")
        lines.append("|---------|-------|---------|---------|---------|---------|")
        for ds in datasets:
            for m in subset_df["model"].unique():
                easy_row = subset_df[
                    (subset_df["dataset"] == ds) & (subset_df["model"] == m)
                    & (subset_df["K"] == k) & (subset_df["subset_name"] == f"BM25-pos1@{k}_easy")
                ]
                hard_row = subset_df[
                    (subset_df["dataset"] == ds) & (subset_df["model"] == m)
                    & (subset_df["K"] == k) & (subset_df["subset_name"] == f"BM25-pos1@{k}_hard")
                ]
                if easy_row.empty or hard_row.empty:
                    continue
                e = float(easy_row.iloc[0]["recall"])
                h = float(hard_row.iloc[0]["recall"])
                ratio = e / h if h > 0 else float("nan")
                lines.append(f"| {ds} | {m} | — | {_fmt(e, pct=True)} | {_fmt(h, pct=True)} | {_fmt(ratio)} |")
        lines.append("")

    # ------------------------------------------------------------------
    # Section 4: Hit decomposition
    # ------------------------------------------------------------------
    lines += ["## 4. Hit Decomposition", ""]
    if not decomp_df.empty:
        sub_decomp = decomp_df[decomp_df["K"] == k]
        for ds in datasets:
            lines.append(f"### {ds.capitalize()}")
            pivot = sub_decomp[sub_decomp["dataset"] == ds].pivot_table(
                index="category", columns="model",
                values="fraction_among_all_users", aggfunc="first"
            )
            if not pivot.empty:
                fmt = lambda v: f"{v*100:.1f}%"
                formatted = pivot.map(fmt) if hasattr(pivot, "map") else pivot.applymap(fmt)
                lines.append(formatted.to_markdown())
            lines.append("")

    # ------------------------------------------------------------------
    # Section 5: Caveats
    # ------------------------------------------------------------------
    lines += [
        "## 5. Caveats",
        "",
        "- **Protocol mismatch**: GLoSS metrics use HF protocol (no filter_seen). "
        "BSARec/SASRec use idrec protocol (filter_seen=True). "
        "Direct numerical comparison across protocols requires caution.",
        "- **SEHR denominator**: SEHR is undefined (NaN) when a model has zero hits.",
        "- **Oracle is an upper bound**: oracle_pos1-5 is not a practical recommendation method.",
        "- **Historical searchability is also an upper bound**: it chooses from the full user history after seeing the target.",
        "- **LIS-BM25 explainable ≠ pure LIS success**: Overlap in hits does not imply "
        "that the model relies on the same retrieval mechanism as LIS.",
        "- **Search-hard residual performance**: Models still achieve non-zero recall on "
        "search-hard cases, suggesting sequential signals beyond last-item retrieval.",
        "",
    ]

    report = "\n".join(lines)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report)
    return report
