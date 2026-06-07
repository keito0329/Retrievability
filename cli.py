#!/usr/bin/env python3
"""GLoSS unified experiment CLI.

Runs data setup, model training, evaluation, and result comparison with a
consistent protocol across all models.

Usage:
  # One-time setup (download data + prepare format)
  python cli.py setup
  python cli.py setup --datasets beauty toys sports

  # Full pipeline (prepare → train → generate → eval)
  python cli.py --model sasrec   --dataset beauty
  python cli.py --model bsarec   --dataset sports
  python cli.py --model tiger    --dataset toys
  python cli.py --model gloss    --dataset beauty --llm 1b
  python cli.py --model lis-bm25 --dataset beauty

  # Run a specific phase only
  python cli.py --model sasrec --dataset beauty --phase train
  python cli.py --model gloss  --dataset beauty --llm 8b --phase eval

  # Compare all available results
  python cli.py compare
  python cli.py compare --dataset beauty
  python cli.py compare --markdown

Models:
  sasrec    SASRec  (third_party/BSARec/src/main.py)
  bsarec    BSARec  (third_party/BSARec/src/main.py)
  tiger     TIGER   (third_party/liger/, hydra)
  liger     LIGER   (third_party/liger/, hydra)
  gloss     GLoSS   (src/gloss/; requires --llm 1b|3b|8b)
  lis-bm25  Last-item BM25 baseline (no training)

Phases:
  prepare   Prepare data for the model (shared splits)
  train     Train the model
  generate  GLoSS only: run beam-search query generation
  eval      Evaluate and write per-user metrics to canonical path
  all       Run all applicable phases in order (default)
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# Model configuration
# ---------------------------------------------------------------------------

MODEL_CFG: dict[str, dict] = {
    "sasrec":   {"backend": "bsarec",  "model_name": "SASRec"},
    "bsarec":   {"backend": "bsarec",  "model_name": "BSARec"},
    "tiger":    {"backend": "liger",   "method": "tiger"},
    "liger":    {"backend": "liger",   "method": "liger"},
    "gloss":    {"backend": "gloss"},
    "lis-bm25": {"backend": "lis"},
}

DATASETS = ["beauty", "toys", "sports", "ml1m", "steam"]
DEFAULT_DATASETS = ["beauty", "toys", "sports"]
LLM_SIZES = ["1b", "3b", "8b"]

# Amazon 2014 download URLs
_AMAZON_URLS: dict[str, tuple[str, str]] = {
    "beauty": (
        "https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/meta_Beauty.json.gz",
        "https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/reviews_Beauty_5.json.gz",
    ),
    "toys": (
        "https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/meta_Toys_and_Games.json.gz",
        "https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/reviews_Toys_and_Games_5.json.gz",
    ),
    "sports": (
        "https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/meta_Sports_and_Outdoors.json.gz",
        "https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/reviews_Sports_and_Outdoors_5.json.gz",
    ),
}

# Canonical liger result sub-paths
TIGER_RUNS = {
    "beauty": "Amazon_Beauty/tiger_gloss_Beauty_seed_42",
    "sports": "Amazon_Sports_and_Outdoors/tiger_gloss_Sports_and_Outdoors_seed_42",
    "toys":   "Amazon_Toys_and_Games/tiger_gloss_Toys_and_Games_seed_42",
    "ml1m":   "Amazon_ml1m/tiger_gloss_ml1m_seed_42",
    "steam":  "steam_steam/tiger_gloss_steam_seed_42",
}

LIGER_RUNS = {
    "beauty": "Amazon_Beauty/liger_Beauty_seed_42",
    "sports": "Amazon_Sports_and_Outdoors/liger_Sports_and_Outdoors_seed_42",
    "toys":   "Amazon_Toys_and_Games/liger_Toys_and_Games_seed_42",
    "ml1m":   "Amazon_ml1m/liger_ml1m_seed_42",
    "steam":  "steam_steam/liger_steam_seed_42",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _run(cmd: list[str], **kwargs) -> None:
    print(f"\n==> {' '.join(str(c) for c in cmd)}")
    subprocess.run([str(c) for c in cmd], cwd=ROOT, check=True, **kwargs)


def _python() -> str:
    venv = ROOT / ".venv" / "bin" / "python"
    return str(venv) if venv.exists() else sys.executable


def _bsarec_python() -> str:
    venv = ROOT / "third_party" / "BSARec" / ".venv" / "bin" / "python"
    return str(venv) if venv.exists() else _python()


# ---------------------------------------------------------------------------
# Setup subcommand
# ---------------------------------------------------------------------------

def run_setup(datasets: list[str]) -> None:
    """Download raw data, process it, and prepare BSARec sequence files."""
    print(f"\n=== GLoSS Setup: {', '.join(datasets)} ===\n")

    for i, dataset in enumerate(datasets, 1):
        print(f"[{i}/{len(datasets)}] Setting up dataset: {dataset}")

        if dataset in _AMAZON_URLS:
            meta_url, reviews_url = _AMAZON_URLS[dataset]
            _run([
                _python(), "-m", "src.gloss.data.process_metadata",
                "--url", meta_url, "--category", dataset,
            ])
            _run([
                _python(), "-m", "src.gloss.data.process_interactions",
                "--reviews_url", reviews_url, "--category", dataset,
            ])
            _run([
                _python(), "-m", "src.gloss.data.make_hfdataset",
                "--category", dataset,
            ])
            _run([
                _python(), "-m", "src.gloss.idrec.prepare_bsarec_data",
                "--dataset", dataset,
            ])
        else:
            print(f"  [SKIP] No automated download configured for {dataset}.")
            print(f"         See src/gloss/data/process_{dataset}.py for manual setup.")

    print("\n=== Setup complete ===")
    print("Next: train a model with  python cli.py --model <model> --dataset <dataset>")
    print("      or see all options with  python cli.py --help")


# ---------------------------------------------------------------------------
# Phase: prepare
# ---------------------------------------------------------------------------

def run_prepare(model: str, dataset: str) -> None:
    cfg = MODEL_CFG[model]
    backend = cfg["backend"]

    if backend in ("bsarec", "lis"):
        _run([_python(), "-m", "src.gloss.idrec.prepare_bsarec_data", "--dataset", dataset])

    if backend == "gloss":
        _run([_python(), "-m", "src.gloss.data.make_hfdataset", "--category", dataset])

    if backend == "liger":
        method = cfg["method"]
        print(
            f"\n[INFO] {method.upper()} uses its own data pipeline inside third_party/liger/.\n"
            f"       See third_party/liger/README.md for setup instructions."
        )


# ---------------------------------------------------------------------------
# Phase: train
# ---------------------------------------------------------------------------

def run_train(model: str, dataset: str, *, epochs: int = 200) -> None:
    cfg = MODEL_CFG[model]
    backend = cfg["backend"]

    if backend == "bsarec":
        model_name = cfg["model_name"]
        _run([
            "bash", "scripts/run_bsarec.sh",
            "--model_type", model_name,
            "--data_name", f"gloss_{dataset}",
            "--data_dir", "data/gloss/",
            "--train_name", f"{model_name}_gloss_{dataset}",
            "--epochs", str(epochs),
            "--filter_seen", "true",
        ], env={**__import__("os").environ, "USE_DOCKER": "0"})

    elif backend == "gloss":
        print("[ERROR] GLoSS training requires --llm. Use: python cli.py --model gloss --dataset <ds> --llm 1b --phase train")
        sys.exit(1)

    elif backend == "liger":
        method = cfg["method"]
        print(
            f"\n[INFO] {method.upper()} training uses Hydra inside third_party/liger/.\n"
            f"         cd third_party/liger\n"
            f"         python run.py dataset={dataset} method=setting test_method={method}\n"
            f"       See third_party/liger/README.md for full options."
        )

    elif backend == "lis":
        print("[INFO] LIS-BM25 requires no training — run eval directly.")


def run_train_gloss(dataset: str, llm: str) -> None:
    dataset_key = dataset + "2014" if dataset in ("beauty", "toys", "sports") else dataset
    config = ROOT / "configs" / "finetune" / dataset_key / f"llama{llm}_1024_{dataset}.yml"
    if not config.exists():
        config = ROOT / "configs" / "finetune" / dataset / f"llama{llm}_1024_{dataset}.yml"
    if not config.exists():
        print(f"[ERROR] Config not found: configs/finetune/{dataset_key}/llama{llm}b_1024_{dataset}.yml")
        sys.exit(1)
    _run([_python(), "-m", "src.gloss.training.finetune_with_config",
          "--config", str(config), "--dataset", dataset])


# ---------------------------------------------------------------------------
# Phase: generate (GLoSS only)
# ---------------------------------------------------------------------------

def run_generate(dataset: str, llm: str, model_name: str | None = None) -> None:
    if model_name is None:
        size = {"1b": "1B", "3b": "3B", "8b": "8B"}.get(llm, llm.upper())
        base = ROOT / "llama_modelsave"
        # Try multiple naming conventions:
        #   "Llama-3.2-1B-ftbeauty_..."  →  *{size}*ft{dataset}*
        #   "beauty-bestmodels/llama3-1b-..."
        candidates = sorted(base.glob(f"*{size}*ft{dataset}*"))
        if not candidates:
            candidates = sorted(base.glob(f"*{dataset}*{size}*"))
        if not candidates:
            best_dir = base / f"{dataset}-bestmodels"
            if best_dir.exists():
                candidates = sorted(best_dir.glob(f"llama3-{llm}-*"))
        if not candidates:
            print(f"[ERROR] No checkpoint found for dataset={dataset}, llm={llm}. Run train first.")
            print(f"        Searched in: {base}")
            print(f"        Available:   {[p.name for p in base.iterdir() if p.is_dir()]}")
            sys.exit(1)
        model_name = candidates[-1].name
        print(f"[INFO] Using checkpoint: {model_name}")

    _run([
        _python(), "-m", "src.gloss.generation.generate_withbeams",
        "--model_name", model_name,
        "--dataset_name", dataset,
        "--dataset_split", "test",
        "--num_beams", "5",
        "--num_return_sequences", "5",
        "--max_new_tokens", "30",
        "--batch_size", "8",
    ])


# ---------------------------------------------------------------------------
# Phase: eval
# ---------------------------------------------------------------------------

def run_eval(model: str, dataset: str, llm: str | None = None, topk: int = 10) -> None:
    cfg = MODEL_CFG[model]
    backend = cfg["backend"]

    if backend == "bsarec":
        model_name = cfg["model_name"]
        peruser_path = (
            ROOT / "artifacts" / "raw" / "peruser_metrics" / "idrec"
            / model_name / "test" / f"{dataset}_test.jsonl"
        )
        peruser_path.parent.mkdir(parents=True, exist_ok=True)
        pred_path = peruser_path.parent / f"{dataset}_predictions.jsonl"
        _run([
            "bash", "scripts/run_bsarec.sh",
            "--model_type", model_name,
            "--data_name", f"gloss_{dataset}",
            "--data_dir", "data/gloss/",
            "--train_name", f"{model_name}_gloss_{dataset}",
            "--load_model", f"{model_name}_gloss_{dataset}",
            "--do_eval",
            "--filter_seen", "true",
            "--metrics_k", str(topk),
            "--id_map_dir", str(ROOT / "third_party/BSARec/src/data/gloss" / f"gloss_{dataset}_maps"),
            "--peruser_output_path", str(peruser_path),
            "--predictions_output_path", str(pred_path),
        ])

    elif backend == "lis":
        _run([
            _bsarec_python(), "-m", "src.gloss.idrec.evaluate_lis_idrec_protocol",
            "--dataset", dataset,
            "--data_name", f"gloss_{dataset}",
            "--k", str(topk),
            "--filter_seen", "true",
        ])

    elif backend == "gloss":
        if llm is None:
            print("[ERROR] --llm required for GLoSS eval.")
            sys.exit(1)
        gen_dir = ROOT / "artifacts" / "raw" / "genqueries" / dataset / f"llama-{llm}"
        if not gen_dir.exists():
            gen_dir = ROOT / "artifacts" / "raw" / "genqueries" / dataset
        candidates = sorted(gen_dir.glob("*.json")) if gen_dir.exists() else []
        if not candidates:
            print(f"[ERROR] No generated queries for dataset={dataset}, llm={llm}. Run generate first.")
            sys.exit(1)
        gen_file = candidates[-1].name
        print(f"[INFO] Using generated queries: {gen_file}")
        # data_family: amazon datasets use "amazon", others use their own name
        data_family = "amazon" if dataset in ("beauty", "toys", "sports") else dataset
        # retriever_index: {dataset}_title_bm25 (built by bm25_generated on first run)
        retriever_index = f"{dataset}_title_bm25"
        _run([
            _python(), "-m", "src.gloss.retrieval.bm25_generated",
            "--dataset_name", dataset,
            "--data_family", data_family,
            "--generated_file", gen_file,
            "--retriever_index", retriever_index,
            "--split", "test",
            "--short_model_name", f"llama-{llm}",
            "--fields", "title",
        ])

    elif backend == "liger":
        method = cfg["method"]
        runs = TIGER_RUNS if method == "tiger" else LIGER_RUNS
        rel = runs.get(dataset)
        if rel is None:
            print(f"[ERROR] No {method.upper()} run configured for dataset={dataset}")
            sys.exit(1)
        src = ROOT / "third_party/liger/results" / method / rel / "results"
        dest_dir = ROOT / "artifacts/raw/peruser_metrics/idrec" / method.upper()
        dest_dir.mkdir(parents=True, exist_ok=True)
        inset = src / "peruser_test_inset.jsonl"
        if inset.exists():
            import os
            dest = dest_dir / f"{dataset}_test.jsonl"
            if not dest.exists():
                dest.symlink_to(os.path.relpath(inset, dest_dir))
            print(f"[INFO] {method.upper()} results linked: {dest}")
        else:
            print(f"[WARN] {method.upper()} results not found at {src}")
            print(f"       Run training inside third_party/liger/ first.")


# ---------------------------------------------------------------------------
# Compare subcommand
# ---------------------------------------------------------------------------

def run_compare(datasets: list[str] | None = None, markdown: bool = False) -> None:
    cmd = [_python(), "-m", "analysis.compile_eval_table"]
    if datasets:
        cmd += ["--dataset"] + datasets
    if markdown:
        cmd += ["--markdown"]
    _run(cmd)


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="subcommand")

    # setup subcommand
    setup_p = subparsers.add_parser("setup", help="Download data and prepare all formats.")
    setup_p.add_argument(
        "--datasets", nargs="+", choices=DATASETS, default=DEFAULT_DATASETS,
        help=f"Datasets to set up (default: {' '.join(DEFAULT_DATASETS)}).",
    )

    # compare subcommand
    cmp_p = subparsers.add_parser("compare", help="Show comparison table for all available results.")
    cmp_p.add_argument("--dataset", nargs="+", choices=DATASETS, default=None,
                       help="Filter to specific dataset(s). Default: all.")
    cmp_p.add_argument("--markdown", action="store_true", help="Output as Markdown table.")

    # main model runner arguments
    parser.add_argument("--model", choices=list(MODEL_CFG), metavar="MODEL",
                        help=f"Model. Choices: {', '.join(MODEL_CFG)}")
    parser.add_argument("--dataset", choices=DATASETS, metavar="DATASET",
                        help=f"Dataset. Choices: {', '.join(DATASETS)}")
    parser.add_argument("--phase", choices=["prepare", "train", "generate", "eval", "all"],
                        default="all", help="Pipeline phase (default: all).")
    parser.add_argument("--llm", choices=LLM_SIZES, default=None,
                        help="LLM size for GLoSS (required for gloss): 1b, 3b, 8b.")
    parser.add_argument("--epochs", type=int, default=200,
                        help="Training epochs for SASRec/BSARec (default: 200).")
    parser.add_argument("--topk", type=int, default=10,
                        help="Top-K for evaluation (default: 10).")
    parser.add_argument("--model_name", default=None,
                        help="GLoSS: explicit checkpoint name in llama_modelsave/ (optional).")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.subcommand == "setup":
        run_setup(args.datasets)
        return

    if args.subcommand == "compare":
        run_compare(datasets=args.dataset, markdown=args.markdown)
        return

    if args.model is None or args.dataset is None:
        parser.print_help()
        sys.exit(0)

    model = args.model
    dataset = args.dataset
    phase = args.phase
    llm = args.llm

    if model == "gloss" and llm is None and phase in ("train", "generate", "eval", "all"):
        parser.error("--llm is required for model=gloss (choices: 1b, 3b, 8b)")

    phases = ["prepare", "train", "generate", "eval"] if phase == "all" else [phase]

    for p in phases:
        if p == "prepare":
            run_prepare(model, dataset)
        elif p == "train":
            run_train_gloss(dataset, llm) if model == "gloss" else run_train(model, dataset, epochs=args.epochs)
        elif p == "generate":
            if model == "gloss":
                run_generate(dataset, llm, model_name=args.model_name)
            else:
                print(f"[INFO] No generate phase for model={model}, skipping.")
        elif p == "eval":
            run_eval(model, dataset, llm=llm, topk=args.topk)


if __name__ == "__main__":
    main()
