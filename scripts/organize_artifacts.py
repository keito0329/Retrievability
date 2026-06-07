"""Create an organized artifacts view.

Canonical artifact directories live under artifacts/raw/. The repository may
also keep root-level compatibility symlinks such as outputs/ and
peruser_metrics/ while older scripts are being migrated. This script accepts
either layout and creates browsing views by model, dataset, and artifact type.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
RAW = ARTIFACTS / "raw"
DATASETS = ("beauty", "toys", "sports", "ml1m", "steam")


@dataclass(frozen=True)
class ArtifactLink:
    dest: Path
    source: Path
    model: str
    dataset: str
    artifact_type: str
    description: str


class ArtifactOrganizer:
    def __init__(self) -> None:
        self.links: list[ArtifactLink] = []

    def add(
        self,
        source: str | Path,
        dest: str | Path,
        *,
        model: str = "-",
        dataset: str = "-",
        artifact_type: str,
        description: str,
    ) -> None:
        src = self._source_path(source)
        dst = ARTIFACTS / dest
        if not src.exists():
            return
        self.links.append(
            ArtifactLink(
                dest=dst,
                source=src,
                model=model,
                dataset=dataset,
                artifact_type=artifact_type,
                description=description,
            )
        )

    def add_glob(
        self,
        source_glob: str,
        dest_dir: str | Path,
        *,
        model: str = "-",
        dataset: str = "-",
        artifact_type: str,
        description: str,
    ) -> None:
        for src in self.glob_sources(source_glob):
            self.add(
                src,
                Path(dest_dir) / src.name,
                model=model,
                dataset=dataset,
                artifact_type=artifact_type,
                description=description,
            )

    def glob_sources(self, source_glob: str | Path) -> list[Path]:
        pattern = str(source_glob)
        candidates = [ROOT.glob(pattern), RAW.glob(pattern)]
        seen: set[Path] = set()
        matches: list[Path] = []
        for candidate_iter in candidates:
            for src in sorted(candidate_iter):
                resolved = src.resolve()
                if resolved in seen:
                    continue
                seen.add(resolved)
                matches.append(src)
        return matches

    def _source_path(self, source: str | Path) -> Path:
        path = Path(source)
        if path.is_absolute():
            return path.resolve()

        root_candidate = ROOT / path
        if root_candidate.exists():
            return root_candidate.resolve()

        raw_candidate = RAW / path
        if raw_candidate.exists():
            return raw_candidate.resolve()

        return root_candidate

    def materialize(self) -> None:
        ARTIFACTS.mkdir(exist_ok=True)
        self._clean_previous_links()
        for link in self.links:
            self._symlink(link.source, link.dest)
        self._write_manifest()

    def _clean_previous_links(self) -> None:
        manifest = ARTIFACTS / "manifest.tsv"
        if not manifest.exists():
            return
        for line in manifest.read_text(encoding="utf-8").splitlines()[1:]:
            fields = line.split("\t")
            if not fields:
                continue
            dest = ROOT / fields[0]
            if os.path.lexists(dest) and dest.is_symlink():
                dest.unlink()
        for directory in sorted(ARTIFACTS.rglob("*"), key=lambda p: len(p.parts), reverse=True):
            if directory.is_dir():
                try:
                    directory.rmdir()
                except OSError:
                    pass

    def _symlink(self, source: Path, dest: Path) -> None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        if os.path.lexists(dest):
            if dest.is_symlink() or dest.is_file():
                dest.unlink()
            elif dest.is_dir():
                # Avoid deleting real directories that may contain user output.
                return
        rel_source = os.path.relpath(source, start=dest.parent)
        dest.symlink_to(rel_source, target_is_directory=source.is_dir())

    def _write_manifest(self) -> None:
        manifest = ARTIFACTS / "manifest.tsv"
        with manifest.open("w", encoding="utf-8") as f:
            f.write("view_path\tsource_path\tmodel\tdataset\tartifact_type\tdescription\n")
            for link in sorted(self.links, key=lambda x: str(x.dest)):
                f.write(
                    "\t".join(
                        [
                            str(link.dest.relative_to(ROOT)),
                            self._display_path(link.source),
                            link.model,
                            link.dataset,
                            link.artifact_type,
                            link.description,
                        ]
                    )
                    + "\n"
                )

    def _display_path(self, path: Path) -> str:
        try:
            return str(path.relative_to(ROOT))
        except ValueError:
            return str(path)


def add_raw_views(org: ArtifactOrganizer) -> None:
    raw_sources = {
        "outputs": "analysis outputs, raw experiment outputs, caches",
        "peruser_metrics": "per-user metrics and predictions grouped by protocol/model",
        "eval_results": "evaluation logs and comparison tables",
        "genqueries": "GLoSS generated query JSON files",
        "bm25_indexes": "BM25 retrieval indexes",
    }
    for name, desc in raw_sources.items():
        org.add(name, Path("raw") / name, artifact_type="raw_source", description=desc)


def add_model_views(org: ArtifactOrganizer) -> None:
    for model in ("SASRec", "BSARec"):
        org.add(
            Path("peruser_metrics/idrec") / model,
            Path("by_model") / model / "idrec_protocol",
            model=model,
            artifact_type="per_user_metrics",
            description=f"{model} IDRec protocol per-user metrics and predictions",
        )

    org.add(
        "peruser_metrics/gloss",
        "by_model/GLoSS/per_user_metrics",
        model="GLoSS",
        artifact_type="per_user_metrics",
        description="GLoSS BM25/dense/filter_seen per-user metrics",
    )
    org.add(
        "genqueries",
        "by_model/GLoSS/generated_queries",
        model="GLoSS",
        artifact_type="generated_queries",
        description="GLoSS generated query JSON files by dataset/model size",
    )

    org.add(
        "peruser_metrics/lis",
        "by_model/LIS/per_user_metrics_hf_protocol",
        model="LIS",
        artifact_type="per_user_metrics",
        description="LIS BM25/dense Hugging Face protocol metrics",
    )
    org.add(
        "peruser_metrics/idrec/LIS-bm25",
        "by_model/LIS/idrec_protocol_bm25",
        model="LIS",
        artifact_type="per_user_metrics",
        description="LIS-BM25 IDRec protocol metrics",
    )
    org.add(
        "peruser_metrics/idrec/LIS-dense",
        "by_model/LIS/idrec_protocol_dense",
        model="LIS",
        artifact_type="per_user_metrics",
        description="LIS-Dense IDRec protocol metrics",
    )

    org.add(
        "outputs/search_explainability/summary",
        "by_model/SearchGate/summary",
        model="SearchGate",
        artifact_type="analysis_summary",
        description="Normalized/search-gated ranker summary tables and reports",
    )


def add_dataset_views(org: ArtifactOrganizer) -> None:
    for dataset in DATASETS:
        org.add(
            Path("genqueries") / dataset,
            Path("by_dataset") / dataset / "GLoSS" / "generated_queries",
            model="GLoSS",
            dataset=dataset,
            artifact_type="generated_queries",
            description=f"GLoSS generated queries for {dataset}",
        )
        org.add(
            Path("peruser_metrics/gloss/bm25") / dataset,
            Path("by_dataset") / dataset / "GLoSS" / "bm25_hf_protocol",
            model="GLoSS",
            dataset=dataset,
            artifact_type="per_user_metrics",
            description=f"GLoSS BM25 HF protocol metrics for {dataset}",
        )
        org.add(
            Path("peruser_metrics/gloss/bm25_filtered") / dataset,
            Path("by_dataset") / dataset / "GLoSS" / "bm25_idrec_filter_seen",
            model="GLoSS",
            dataset=dataset,
            artifact_type="per_user_metrics",
            description=f"GLoSS BM25 filter_seen IDRec-compatible metrics for {dataset}",
        )
        add_idrec_dataset_files(org, dataset, "SASRec")
        add_idrec_dataset_files(org, dataset, "BSARec")
        add_gloss_dataset_files(org, dataset)
        add_lis_dataset_files(org, dataset)
        org.add(
            Path("outputs/search_explainability") / dataset,
            Path("by_dataset") / dataset / "analyses" / "search_explainability",
            dataset=dataset,
            artifact_type="analysis_output",
            description=f"Search explainability outputs for {dataset}",
        )
        org.add_glob(
            f"bm25_indexes/{dataset}*",
            Path("by_dataset") / dataset / "indexes" / "bm25",
            dataset=dataset,
            artifact_type="retrieval_index",
            description=f"BM25 indexes for {dataset}",
        )


def add_idrec_dataset_files(org: ArtifactOrganizer, dataset: str, model: str) -> None:
    for split_dir, split in (("validation_top100", "validation"), ("test_top100", "test")):
        base = Path("peruser_metrics/idrec") / model / split_dir
        dest = Path("by_dataset") / dataset / model / "idrec" / split
        org.add(
            base / f"{dataset}_{split}.jsonl",
            dest / "metrics.jsonl",
            model=model,
            dataset=dataset,
            artifact_type="per_user_metrics",
            description=f"{model} {split} per-user metrics under IDRec protocol",
        )
        org.add(
            base / f"{dataset}_predictions.jsonl",
            dest / "predictions.jsonl",
            model=model,
            dataset=dataset,
            artifact_type="predictions",
            description=f"{model} {split} top-100 predictions under IDRec protocol",
        )
        org.add(
            base / f"{dataset}_{split}.jsonl.summary.json",
            dest / "summary.json",
            model=model,
            dataset=dataset,
            artifact_type="summary_metrics",
            description=f"{model} {split} aggregate summary under IDRec protocol",
        )

    for seed_dir in org.glob_sources(Path("peruser_metrics/idrec") / model / "test_seed*"):
        seed = seed_dir.name.removeprefix("test_seed")
        dest = Path("by_dataset") / dataset / model / "idrec" / "seed_runs" / f"seed{seed}"
        org.add(
            seed_dir / f"{dataset}_test.jsonl",
            dest / "metrics.jsonl",
            model=model,
            dataset=dataset,
            artifact_type="per_user_metrics",
            description=f"{model} seed {seed} test metrics under IDRec protocol",
        )
        org.add(
            seed_dir / f"{dataset}_predictions.jsonl",
            dest / "predictions.jsonl",
            model=model,
            dataset=dataset,
            artifact_type="predictions",
            description=f"{model} seed {seed} test predictions under IDRec protocol",
        )
        org.add(
            seed_dir / f"{dataset}_test.jsonl.summary.json",
            dest / "summary.json",
            model=model,
            dataset=dataset,
            artifact_type="summary_metrics",
            description=f"{model} seed {seed} aggregate summary under IDRec protocol",
        )


def add_gloss_dataset_files(org: ArtifactOrganizer, dataset: str) -> None:
    for llm in ("llama-1b", "llama-3b", "llama-8b"):
        org.add(
            Path("genqueries") / dataset / llm,
            Path("by_dataset") / dataset / "GLoSS" / llm / "generated_queries",
            model=f"GLoSS-{llm}",
            dataset=dataset,
            artifact_type="generated_queries",
            description=f"GLoSS {llm} generated queries for {dataset}",
        )
        for suffix, dest_name in ((".jsonl", "metrics.jsonl"), (".csv", "aggregate.csv")):
            org.add(
                Path("peruser_metrics/gloss/bm25") / dataset / llm / f"{dataset}_test_{llm}{suffix}",
                Path("by_dataset") / dataset / "GLoSS" / llm / "bm25_hf_protocol" / dest_name,
                model=f"GLoSS-{llm}",
                dataset=dataset,
                artifact_type="per_user_metrics",
                description=f"GLoSS {llm} BM25 HF protocol result for {dataset}",
            )
        org.add(
            Path("peruser_metrics/gloss/bm25_filtered") / dataset / llm / f"{dataset}_test_{llm}.jsonl",
            Path("by_dataset") / dataset / "GLoSS" / llm / "bm25_idrec_filter_seen" / "metrics.jsonl",
            model=f"GLoSS-{llm}",
            dataset=dataset,
            artifact_type="per_user_metrics",
            description=f"GLoSS {llm} BM25 filter_seen IDRec-compatible metrics for {dataset}",
        )
        org.add(
            Path("peruser_metrics/gloss/bm25_filtered") / dataset / llm / f"{dataset}_test_{llm}.jsonl.summary.json",
            Path("by_dataset") / dataset / "GLoSS" / llm / "bm25_idrec_filter_seen" / "summary.json",
            model=f"GLoSS-{llm}",
            dataset=dataset,
            artifact_type="summary_metrics",
            description=f"GLoSS {llm} BM25 filter_seen summary for {dataset}",
        )

        for encoder in ("e5-base-v2", "e5-small-v2"):
            for suffix, dest_name in ((".jsonl", "metrics.jsonl"), ((".csv", "aggregate.csv"))):
                org.add(
                    Path("peruser_metrics/gloss/dense") / encoder / dataset / llm / f"{dataset}_test_{llm}{suffix}",
                    Path("by_dataset") / dataset / "GLoSS" / llm / "dense_hf_protocol" / encoder / dest_name,
                    model=f"GLoSS-{llm}",
                    dataset=dataset,
                    artifact_type="per_user_metrics",
                    description=f"GLoSS {llm} dense {encoder} HF protocol result for {dataset}",
                )

        encoder = "intfloat_e5-small-v2"
        org.add(
            Path("peruser_metrics/gloss/dense_filtered") / encoder / dataset / llm / f"{dataset}_test_{llm}.jsonl",
            Path("by_dataset") / dataset / "GLoSS" / llm / "dense_idrec_filter_seen" / encoder / "metrics.jsonl",
            model=f"GLoSS-{llm}",
            dataset=dataset,
            artifact_type="per_user_metrics",
            description=f"GLoSS {llm} dense {encoder} filter_seen metrics for {dataset}",
        )
        org.add(
            Path("peruser_metrics/gloss/dense_filtered") / encoder / dataset / llm / f"{dataset}_test_{llm}.jsonl.summary.json",
            Path("by_dataset") / dataset / "GLoSS" / llm / "dense_idrec_filter_seen" / encoder / "summary.json",
            model=f"GLoSS-{llm}",
            dataset=dataset,
            artifact_type="summary_metrics",
            description=f"GLoSS {llm} dense {encoder} filter_seen summary for {dataset}",
        )


def add_lis_dataset_files(org: ArtifactOrganizer, dataset: str) -> None:
    org.add(
        Path("peruser_metrics/lis/bm25") / f"{dataset}.jsonl",
        Path("by_dataset") / dataset / "LIS" / "bm25_hf_protocol" / "metrics.jsonl",
        model="LIS-BM25",
        dataset=dataset,
        artifact_type="per_user_metrics",
        description=f"LIS-BM25 HF protocol metrics for {dataset}",
    )
    org.add_glob(
        f"peruser_metrics/lis/bm25/{dataset}_*.jsonl",
        Path("by_dataset") / dataset / "LIS" / "bm25_field_ablation",
        model="LIS-BM25",
        dataset=dataset,
        artifact_type="field_ablation",
        description=f"LIS-BM25 field ablation metrics for {dataset}",
    )
    for encoder in ("e5-base-v2", "e5-small-v2"):
        org.add(
            Path("peruser_metrics/lis/intfloat") / encoder / f"{dataset}.jsonl",
            Path("by_dataset") / dataset / "LIS" / "dense_hf_protocol" / encoder / "metrics.jsonl",
            model="LIS-Dense",
            dataset=dataset,
            artifact_type="per_user_metrics",
            description=f"LIS dense {encoder} HF protocol metrics for {dataset}",
        )

    org.add(
        Path("peruser_metrics/idrec/LIS-bm25/filtered_seen") / f"{dataset}_test.jsonl",
        Path("by_dataset") / dataset / "LIS" / "bm25_idrec_filter_seen" / "metrics.jsonl",
        model="LIS-BM25",
        dataset=dataset,
        artifact_type="per_user_metrics",
        description=f"LIS-BM25 filter_seen IDRec protocol metrics for {dataset}",
    )
    org.add(
        Path("peruser_metrics/idrec/LIS-bm25/filtered_seen") / f"{dataset}_test.predictions.jsonl",
        Path("by_dataset") / dataset / "LIS" / "bm25_idrec_filter_seen" / "predictions.jsonl",
        model="LIS-BM25",
        dataset=dataset,
        artifact_type="predictions",
        description=f"LIS-BM25 filter_seen IDRec protocol predictions for {dataset}",
    )
    org.add(
        Path("peruser_metrics/idrec/LIS-bm25/filtered_seen") / f"{dataset}_test.jsonl.summary.json",
        Path("by_dataset") / dataset / "LIS" / "bm25_idrec_filter_seen" / "summary.json",
        model="LIS-BM25",
        dataset=dataset,
        artifact_type="summary_metrics",
        description=f"LIS-BM25 filter_seen IDRec protocol summary for {dataset}",
    )
    encoder = "intfloat_e5-small-v2"
    org.add(
        Path("peruser_metrics/idrec/LIS-dense") / encoder / "filtered_seen" / f"{dataset}_test.jsonl",
        Path("by_dataset") / dataset / "LIS" / "dense_idrec_filter_seen" / encoder / "metrics.jsonl",
        model="LIS-Dense",
        dataset=dataset,
        artifact_type="per_user_metrics",
        description=f"LIS dense {encoder} filter_seen IDRec protocol metrics for {dataset}",
    )
    org.add(
        Path("peruser_metrics/idrec/LIS-dense") / encoder / "filtered_seen" / f"{dataset}_test.jsonl.summary.json",
        Path("by_dataset") / dataset / "LIS" / "dense_idrec_filter_seen" / encoder / "summary.json",
        model="LIS-Dense",
        dataset=dataset,
        artifact_type="summary_metrics",
        description=f"LIS dense {encoder} filter_seen IDRec protocol summary for {dataset}",
    )


def add_type_views(org: ArtifactOrganizer) -> None:
    org.add("genqueries", "by_type/generated_queries/GLoSS", model="GLoSS", artifact_type="generated_queries", description="GLoSS generated queries")
    org.add("bm25_indexes", "by_type/retrieval_indexes/bm25", artifact_type="retrieval_index", description="BM25 indexes")
    org.add("outputs/dense_embeddings", "by_type/retrieval_indexes/dense_embedding_cache", artifact_type="retrieval_index", description="Dense embedding cache")
    org.add("peruser_metrics", "by_type/per_user_metrics/all", artifact_type="per_user_metrics", description="All per-user metrics")
    org.add("eval_results", "by_type/evaluation_logs", artifact_type="evaluation_log", description="Evaluation logs and comparison tables")
    org.add("outputs/search_explainability", "by_type/analysis_outputs/search_explainability", artifact_type="analysis_output", description="Search explainability outputs")
    org.add("outputs/eval_table.csv", "by_type/summary_tables/eval_table.csv", artifact_type="summary_table", description="Compiled model comparison table")
    org.add("eval_results/lis_field_comparison", "by_type/field_ablation/lis_field_comparison", artifact_type="field_ablation", description="LIS field ablation logs and table")
    org.add_glob("outputs/rrf_ablation*.csv", "by_type/field_ablation/rrf_ablation", artifact_type="field_ablation", description="RRF/direct linear ablation CSVs")


def main() -> None:
    org = ArtifactOrganizer()
    add_raw_views(org)
    add_model_views(org)
    add_dataset_views(org)
    add_type_views(org)
    org.materialize()
    print(f"Wrote {len(org.links)} artifact links")
    print(f"Manifest: {ARTIFACTS / 'manifest.tsv'}")


if __name__ == "__main__":
    main()
