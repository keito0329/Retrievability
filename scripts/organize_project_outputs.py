#!/usr/bin/env python3
"""Create a non-destructive organized view of model outputs.

The project historically writes outputs to several directories:
artifacts/raw/peruser_metrics/, artifacts/raw/outputs/, artifacts/raw/eval_results/,
third_party/liger/results/, third_party/BSARec/src/output/,
and llama_modelsave/.  This script does not move those files.  It creates
relative symlinks under results/ and models/ so the important artifacts can be
found by model and analysis type.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("beauty", "sports", "toys", "ml1m", "steam")
IDREC_MODELS = ("SASRec", "BSARec")
GLOSS_LLMS = ("llama-1b", "llama-3b", "llama-8b")

TIGER_RUNS = {
    "beauty": "Amazon_Beauty/tiger_gloss_Beauty_seed_42",
    "sports": "Amazon_Sports_and_Outdoors/tiger_gloss_Sports_and_Outdoors_seed_42",
    "toys": "Amazon_Toys_and_Games/tiger_gloss_Toys_and_Games_seed_42",
    "ml1m": "Amazon_ml1m/tiger_gloss_ml1m_seed_42",
    "steam": "steam_steam/tiger_gloss_steam_seed_42",
}

LIGER_RUNS = {
    "beauty": "Amazon_Beauty/liger_Beauty_seed_42",
    "sports": "Amazon_Sports_and_Outdoors/liger_Sports_and_Outdoors_seed_42",
    "toys": "Amazon_Toys_and_Games/liger_Toys_and_Games_seed_42",
    "ml1m": "Amazon_ml1m/liger_ml1m_seed_42",
    "steam": "steam_steam/liger_steam_seed_42",
}


class Organizer:
    def __init__(self, dry_run: bool = False) -> None:
        self.dry_run = dry_run
        self.links: list[tuple[Path, Path]] = []
        self.created: list[tuple[Path, Path]] = []
        self.skipped_missing: list[Path] = []
        self.skipped_conflicts: list[Path] = []

    def _rooted(self, path: Path | str) -> Path:
        path = Path(path)
        return path if path.is_absolute() else ROOT / path

    def _relative_target(self, src: Path, dest: Path) -> str:
        return os.path.relpath(src, start=dest.parent)

    def link(self, src: Path | str, dest: Path | str) -> None:
        src = self._rooted(src)
        dest = self._rooted(dest)
        src = src.resolve()

        if not src.exists():
            self.skipped_missing.append(src)
            return

        if dest.is_symlink():
            current = (dest.parent / os.readlink(dest)).resolve()
            if current == src:
                self.links.append((dest, src))
                return
            self.skipped_conflicts.append(dest)
            return

        if dest.exists():
            self.skipped_conflicts.append(dest)
            return

        self.links.append((dest, src))
        self.created.append((dest, src))
        if self.dry_run:
            return

        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.symlink_to(self._relative_target(src, dest), target_is_directory=src.is_dir())

    def link_files(self, files: Iterable[Path], dest_dir: Path | str) -> None:
        dest_dir = ROOT / dest_dir if not isinstance(dest_dir, Path) else dest_dir
        for src in files:
            self.link(src, dest_dir / src.name)

    def write_manifest(self) -> None:
        if self.dry_run:
            return
        manifest = ROOT / "results" / "manifest.tsv"
        manifest.parent.mkdir(parents=True, exist_ok=True)
        with manifest.open("w") as f:
            f.write("dest\tsource\n")
            for dest, src in sorted(self.links, key=lambda pair: str(pair[0])):
                f.write(f"{dest.relative_to(ROOT)}\t{src.relative_to(ROOT)}\n")

    def report(self) -> None:
        print(f"created_links={len(self.created)}")
        print(f"missing_sources={len(self.skipped_missing)}")
        print(f"conflicts_skipped={len(self.skipped_conflicts)}")
        if self.skipped_conflicts:
            print("conflicts:")
            for path in self.skipped_conflicts[:20]:
                print(f"  {path.relative_to(ROOT)}")
            if len(self.skipped_conflicts) > 20:
                print(f"  ... {len(self.skipped_conflicts) - 20} more")


def organize_models(org: Organizer) -> None:
    org.link("llama_modelsave", "models/gloss/checkpoints")
    org.link("artifacts/raw/genqueries", "models/gloss/generated_queries")
    org.link("third_party/BSARec/src/output", "models/sasrec/bsarec_output")
    org.link("third_party/BSARec/src/output", "models/bsarec/bsarec_output")
    org.link("third_party/liger/results/tiger", "models/tiger/runs")
    org.link("third_party/liger/results/liger", "models/liger/runs")


def organize_idrec_results(org: Organizer) -> None:
    for model in IDREC_MODELS:
        src_base = ROOT / "artifacts" / "raw" / "peruser_metrics" / "idrec" / model
        org.link(src_base, Path("results") / model / "peruser_metrics")

        for dataset in DATASETS:
            for split_dir in ("validation_top100", "test_top100"):
                split_path = src_base / split_dir
                if not split_path.exists():
                    continue
                files = sorted(split_path.glob(f"{dataset}_*"))
                org.link_files(files, Path("results") / model / dataset / split_dir)

        for output_dir in sorted((ROOT / "third_party" / "BSARec" / "src" / "output").glob(f"{model}_gloss_*")):
            org.link(output_dir, Path("results") / model / "training_runs" / output_dir.name)


def organize_direct_linear_results(org: Organizer) -> None:
    files = sorted((ROOT / "artifacts" / "raw" / "outputs").glob("rrf_ablation*direct*.csv"))
    for model in ("SASRec_DirectLinear", "BSARec_DirectLinear"):
        org.link_files(files, Path("results") / model / "source")


def organize_tiger_liger_results(org: Organizer) -> None:
    org.link("third_party/liger/results/tiger", "results/TIGER/source_liger_results")
    org.link("results/tiger", "results/TIGER/legacy_results_dir")
    for dataset, rel in TIGER_RUNS.items():
        base = ROOT / "third_party" / "liger" / "results" / "tiger" / rel / "results"
        org.link_files(
            sorted(base.glob("peruser_test_all*filtered_seen.jsonl")),
            Path("results") / "TIGER" / dataset / "official_filtered",
        )
        org.link_files(
            sorted(base.glob("peruser_test_inset*.jsonl")),
            Path("results") / "TIGER" / dataset / "inset",
        )
        org.link_files(
            sorted(base.glob("peruser_test_cold*.jsonl")),
            Path("results") / "TIGER" / dataset / "cold",
        )

    org.link("third_party/liger/results/liger", "results/LIGER/source_liger_results")
    org.link("results/liger", "results/LIGER/legacy_results_dir")
    for dataset, rel in LIGER_RUNS.items():
        base = ROOT / "third_party" / "liger" / "results" / "liger" / rel / "results"
        org.link_files(
            sorted(base.glob("peruser_test_all*filtered_seen.jsonl")),
            Path("results") / "LIGER" / dataset / "official_filtered",
        )
        org.link_files(
            sorted(base.glob("peruser_test_inset*.jsonl")),
            Path("results") / "LIGER" / dataset / "inset",
        )
        org.link_files(
            sorted(base.glob("peruser_test_cold*.jsonl")),
            Path("results") / "LIGER" / dataset / "cold",
        )


def organize_gloss_results(org: Organizer) -> None:
    org.link("artifacts/raw/peruser_metrics/gloss", "results/GLoSS/peruser_metrics")
    org.link("artifacts/raw/genqueries", "results/GLoSS/generated_queries")

    for retriever in ("bm25", "bm25_filtered"):
        base = ROOT / "artifacts" / "raw" / "peruser_metrics" / "gloss" / retriever
        for dataset in DATASETS:
            for llm in GLOSS_LLMS:
                src_dir = base / dataset / llm
                if src_dir.exists():
                    org.link_files(
                        sorted(src_dir.glob("*")),
                        Path("results") / "GLoSS" / dataset / llm / retriever,
                    )

    for retriever in ("dense", "dense_filtered"):
        base = ROOT / "artifacts" / "raw" / "peruser_metrics" / "gloss" / retriever
        if not base.exists():
            continue
        for encoder_dir in sorted(p for p in base.iterdir() if p.is_dir()):
            encoder = encoder_dir.name
            for dataset in DATASETS:
                for llm in GLOSS_LLMS:
                    src_dir = encoder_dir / dataset / llm
                    if src_dir.exists():
                        org.link_files(
                            sorted(src_dir.glob("*")),
                            Path("results") / "GLoSS" / dataset / llm / retriever / encoder,
                        )


def organize_analysis_results(org: Organizer) -> None:
    org.link("artifacts/raw/outputs/search_explainability/summary", "results/summary/search_explainability")
    org.link("all_metrics_logged", "results/summary/all_metrics_logged")
    org.link("artifacts/raw/outputs/eval_table.csv", "results/summary/eval_table.csv")

    org.link("artifacts/raw/peruser_metrics/lis/bm25_by_position", "results/analyses/position/lis_bm25_by_position")
    org.link("artifacts/raw/eval_results/tiger_bm25_sehr_byposition.csv", "results/analyses/position/tiger_bm25_sehr_byposition.csv")

    for dataset in DATASETS:
        ds_dir = ROOT / "artifacts" / "raw" / "outputs" / "search_explainability" / dataset
        org.link_files(
            sorted(ds_dir.glob("position_curve*.csv")),
            Path("results") / "analyses" / "position" / dataset,
        )
        org.link_files(
            sorted(ds_dir.glob("figures/position_curve*")),
            Path("results") / "analyses" / "position" / dataset / "figures",
        )
        org.link_files(
            sorted(ds_dir.glob("sehr*.csv"))
            + sorted(ds_dir.glob("anchor_searchability.csv"))
            + sorted(ds_dir.glob("hit_decomposition.csv"))
            + sorted(ds_dir.glob("subset_performance.csv")),
            Path("results") / "analyses" / "search_explainability" / dataset,
        )

    org.link("artifacts/raw/eval_results/lis_field_comparison", "results/analyses/field_ablation/lis_field_comparison")
    org.link_files(
        sorted((ROOT / "artifacts" / "raw" / "outputs").glob("rrf_ablation*.csv")),
        Path("results") / "analyses" / "field_ablation" / "rrf_ablation",
    )
    org.link_files(
        sorted((ROOT / "artifacts" / "raw" / "eval_results").glob("tiger_bm25_sehr*.csv")),
        Path("results") / "analyses" / "overlap",
    )
    org.link_files(
        sorted((ROOT / "figures").glob("timing_beauty*")),
        Path("results") / "analyses" / "timing",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Print counts without creating symlinks.")
    args = parser.parse_args()

    org = Organizer(dry_run=args.dry_run)
    organize_models(org)
    organize_idrec_results(org)
    organize_direct_linear_results(org)
    organize_tiger_liger_results(org)
    organize_gloss_results(org)
    organize_analysis_results(org)
    org.write_manifest()
    org.report()


if __name__ == "__main__":
    main()
