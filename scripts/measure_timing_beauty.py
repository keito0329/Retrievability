#!/usr/bin/env python3
"""Measure Beauty wall-clock timings for timing-figure inputs.

The script intentionally measures from outside each experiment command.  This
keeps the timing protocol consistent across GLoSS, DirectLinear, TIGER, and
LIGER, and preserves stdout/stderr logs for audit.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shlex
import socket
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parents[1]

TASK_GROUPS = {
    "estimated": [
        "sasrec_directlinear",
        "bsarec_directlinear",
        "gloss_train_8b",
        "gloss_generate_8b",
        "gloss_bm25_eval_8b",
        "liger_eval_only",
    ],
    "estimated1b": [
        "sasrec_directlinear",
        "bsarec_directlinear",
        "gloss_train_1b",
        "gloss_generate_1b",
        "gloss_bm25_eval_1b",
        "liger_eval_only",
    ],
    "estimated8b": [
        "sasrec_directlinear",
        "bsarec_directlinear",
        "gloss_train_8b",
        "gloss_generate_8b",
        "gloss_bm25_eval_8b",
        "liger_eval_only",
    ],
    "directlinear": ["sasrec_directlinear", "bsarec_directlinear"],
    "gloss": ["gloss_train_8b", "gloss_generate_8b", "gloss_bm25_eval_8b"],
    "gloss1b": ["gloss_train_1b", "gloss_generate_1b", "gloss_bm25_eval_1b"],
    "gloss8b": ["gloss_train_8b", "gloss_generate_8b", "gloss_bm25_eval_8b"],
    "liger": ["liger_full", "liger_eval_only"],
    "tiger": ["tiger_full", "tiger_eval_only"],
    "all": [
        "sasrec_directlinear",
        "bsarec_directlinear",
        "gloss_train_1b",
        "gloss_generate_1b",
        "gloss_bm25_eval_1b",
        "gloss_train_8b",
        "gloss_generate_8b",
        "gloss_bm25_eval_8b",
        "tiger_full",
        "tiger_eval_only",
        "liger_full",
        "liger_eval_only",
    ],
}


@dataclass(frozen=True)
class Task:
    name: str
    cmd: list[str]
    cwd: Path
    env: dict[str, str]
    note: str = ""


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def default_gloss_python() -> str:
    candidate = ROOT / ".venv" / "bin" / "python"
    return str(candidate if candidate.exists() else Path(sys.executable))


def default_gloss_model_name(size: str) -> str:
    if size == "1b":
        preferred_name = "Llama-3.2-1B-ftbeauty_ep10_maxseq1024_bs4_acc4"
        fallback_name = "beauty-bestmodels/llama3-1b-9.7kcpt"
    elif size == "8b":
        preferred_name = "Llama-3.1-8B-ftbeauty_ep10_maxseq1024_bs4_acc4"
        fallback_name = "beauty-bestmodels/llama3-8b-8.3kcpt"
    else:
        raise ValueError(f"Unsupported GLoSS size: {size}")

    preferred = ROOT / "llama_modelsave" / preferred_name
    if preferred.exists():
        return preferred.name
    fallback = ROOT / "llama_modelsave" / fallback_name
    if fallback.exists():
        return fallback_name
    return preferred.name


def expected_generated_file(model_name: str, batch_size: int) -> str:
    short = model_name.rstrip("/").split("/")[-1]
    return f"{short}_test_beam5_max_seq1024_bs{batch_size}_numret5.json"


def resolve_generated_file(model_name: str, explicit: str | None, batch_size: int) -> str:
    if explicit:
        return explicit
    return expected_generated_file(model_name, batch_size)


def base_env(args: argparse.Namespace) -> dict[str, str]:
    env = os.environ.copy()
    env.setdefault("PYTHONPATH", str(ROOT))
    env.setdefault("MPLBACKEND", "Agg")
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    if args.wandb_mode:
        env["WANDB_MODE"] = args.wandb_mode
    return env


def directlinear_cmd(model: str, gloss_python: str) -> list[str]:
    code = (
        "import logging; "
        "logging.basicConfig(level=logging.INFO, format='%(levelname)s %(message)s'); "
        "import analysis.rrf_ablation as r; "
        "r.VARIANTS=['direct_rec5_sum']; "
        f"print(r.run_dataset_model('beauty','{model}',['recent5_linear_recency'],'linear',10))"
    )
    return [gloss_python, "-c", code]


def gloss_train_task(gloss_python: str, size: str, env: dict[str, str]) -> Task:
    label = size.upper()
    return Task(
        name=f"gloss_train_{size}",
        cmd=[
            gloss_python,
            "-m",
            "src.gloss.training.finetune_with_config",
            "--config",
            f"configs/finetune/beauty2014/llama{size}_1024_beauty.yml",
            "--dataset",
            "beauty",
        ],
        cwd=ROOT,
        env=env,
        note=f"GLoSS-{label} QLoRA fine-tuning on Beauty.",
    )


def gloss_generate_task(
    gloss_python: str,
    size: str,
    model_name: str,
    batch_size: int,
    env: dict[str, str],
) -> Task:
    label = size.upper()
    return Task(
        name=f"gloss_generate_{size}",
        cmd=[
            gloss_python,
            "-m",
            "src.gloss.generation.generate_withbeams",
            "--model_name",
            model_name,
            "--dataset_name",
            "beauty",
            "--dataset_split",
            "test",
            "--num_beams",
            "5",
            "--num_return_sequences",
            "5",
            "--max_new_tokens",
            "30",
            "--batch_size",
            str(batch_size),
        ],
        cwd=ROOT,
        env=env,
        note=f"GLoSS-{label} test query generation; this is the dominant inference phase.",
    )


def gloss_bm25_task(
    gloss_python: str,
    size: str,
    generated_file: str,
    bm25_index: str,
    env: dict[str, str],
) -> Task:
    label = size.upper()
    return Task(
        name=f"gloss_bm25_eval_{size}",
        cmd=[
            gloss_python,
            "-m",
            "src.gloss.retrieval.bm25_generated",
            "--dataset_name",
            "beauty",
            "--data_family",
            "amazon",
            "--generated_file",
            generated_file,
            "--retriever_index",
            bm25_index,
            "--split",
            "test",
            "--short_model_name",
            f"llama-{size}",
            "--fields",
            "title",
        ],
        cwd=ROOT,
        env=env,
        note=f"BM25 retrieval/evaluation from generated GLoSS-{label} queries.",
    )


def liger_prefix(args: argparse.Namespace) -> list[str]:
    return shlex.split(args.liger_command_prefix)


def liger_env(args: argparse.Namespace, *, eval_only: bool) -> dict[str, str]:
    env = base_env(args)
    env["PYTHONPATH"] = str(ROOT / "third_party" / "liger")
    if eval_only:
        env["LIGER_EVAL_ONLY"] = "1"
        env["LIGER_EVAL_KEYS"] = args.liger_eval_keys
        env["LIGER_EVAL_RETRIEVE_KEY"] = args.liger_eval_retrieve_key
        env["LIGER_FILTER_SEEN"] = "true" if args.liger_filter_seen else "false"
    return env


def liger_cmd(args: argparse.Namespace, *, method: str, test_method: str, experiment_id: str) -> list[str]:
    return [
        *liger_prefix(args),
        "run.py",
        "dataset=amazon",
        "dataset.name=Beauty",
        "dataset.content_model=sentence-t5-base",
        f"dataset.gloss_data_dir={ROOT / 'data' / 'processed'}",
        "seed=42",
        f"device_id={args.device_id}",
        f"method={method}",
        f"test_method={test_method}",
        f"experiment_id={experiment_id}",
        "logging.mode=offline",
    ]


def build_tasks(args: argparse.Namespace) -> dict[str, Task]:
    gloss_python = args.gloss_python
    gloss_model_1b = args.gloss_1b_model_name or args.gloss_model_name or default_gloss_model_name("1b")
    gloss_model_8b = args.gloss_8b_model_name or args.gloss_model_name or default_gloss_model_name("8b")
    generated_file_1b = resolve_generated_file(
        gloss_model_1b,
        args.generated_file_1b or args.generated_file,
        args.gloss_1b_generate_batch_size,
    )
    generated_file_8b = resolve_generated_file(
        gloss_model_8b,
        args.generated_file_8b or args.generated_file,
        args.gloss_8b_generate_batch_size,
    )
    env = base_env(args)

    tasks: dict[str, Task] = {
        "sasrec_directlinear": Task(
            name="sasrec_directlinear",
            cmd=directlinear_cmd("SASRec", gloss_python),
            cwd=ROOT,
            env=env,
            note="DirectLinear variant only: direct_rec5_sum; includes cache load, validation weight selection, and test eval.",
        ),
        "bsarec_directlinear": Task(
            name="bsarec_directlinear",
            cmd=directlinear_cmd("BSARec", gloss_python),
            cwd=ROOT,
            env=env,
            note="DirectLinear variant only: direct_rec5_sum; includes cache load, validation weight selection, and test eval.",
        ),
        "gloss_train_1b": gloss_train_task(gloss_python, "1b", env),
        "gloss_generate_1b": gloss_generate_task(
            gloss_python,
            "1b",
            gloss_model_1b,
            args.gloss_1b_generate_batch_size,
            env,
        ),
        "gloss_bm25_eval_1b": gloss_bm25_task(
            gloss_python,
            "1b",
            generated_file_1b,
            args.bm25_index,
            env,
        ),
        "gloss_train_8b": gloss_train_task(gloss_python, "8b", env),
        "gloss_generate_8b": gloss_generate_task(
            gloss_python,
            "8b",
            gloss_model_8b,
            args.gloss_8b_generate_batch_size,
            env,
        ),
        "gloss_bm25_eval_8b": gloss_bm25_task(
            gloss_python,
            "8b",
            generated_file_8b,
            args.bm25_index,
            env,
        ),
        "tiger_full": Task(
            name="tiger_full",
            cmd=liger_cmd(
                args,
                method="base",
                test_method="tiger",
                experiment_id=args.tiger_full_experiment_id,
            ),
            cwd=ROOT / "third_party" / "liger",
            env=liger_env(args, eval_only=False),
            note="TIGER full run. Uses cached semantic IDs if the seed-42 ID file already exists.",
        ),
        "tiger_eval_only": Task(
            name="tiger_eval_only",
            cmd=liger_cmd(
                args,
                method="base",
                test_method="tiger",
                experiment_id=args.tiger_eval_experiment_id,
            ),
            cwd=ROOT / "third_party" / "liger",
            env=liger_env(args, eval_only=True),
            note="TIGER eval-only via LIGER_EVAL_ONLY=1; requires an existing results/ckpt_best.pt.",
        ),
        "liger_full": Task(
            name="liger_full",
            cmd=liger_cmd(
                args,
                method="setting",
                test_method="liger",
                experiment_id=args.liger_full_experiment_id,
            ),
            cwd=ROOT / "third_party" / "liger",
            env=liger_env(args, eval_only=False),
            note="LIGER full run. Uses cached semantic IDs if the seed-42 ID file already exists.",
        ),
        "liger_eval_only": Task(
            name="liger_eval_only",
            cmd=liger_cmd(
                args,
                method="setting",
                test_method="liger",
                experiment_id=args.liger_eval_experiment_id,
            ),
            cwd=ROOT / "third_party" / "liger",
            env=liger_env(args, eval_only=True),
            note="LIGER eval-only via LIGER_EVAL_ONLY=1; requires an existing results/ckpt_best.pt.",
        ),
    }
    return tasks


def expand_tasks(items: Iterable[str]) -> list[str]:
    expanded: list[str] = []
    for item in items:
        expanded.extend(TASK_GROUPS.get(item, [item]))
    seen = set()
    ordered = []
    for item in expanded:
        if item not in seen:
            ordered.append(item)
            seen.add(item)
    return ordered


def append_csv(path: Path, row: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def append_jsonl(path: Path, row: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def run_task(task: Task, run_dir: Path, csv_path: Path, jsonl_path: Path) -> int:
    log_path = run_dir / f"{task.name}.log"
    print(f"\n==> {task.name}")
    if task.note:
        print(f"    {task.note}")
    print(f"    cwd: {task.cwd}")
    print(f"    log: {log_path}")
    print(f"    cmd: {shlex.join(task.cmd)}")

    start_wall = now_iso()
    start_perf = time.perf_counter()
    returncode = 1
    with log_path.open("w") as log:
        log.write(f"# task: {task.name}\n")
        log.write(f"# start: {start_wall}\n")
        log.write(f"# cwd: {task.cwd}\n")
        log.write(f"# cmd: {shlex.join(task.cmd)}\n")
        log.flush()
        proc = subprocess.Popen(
            task.cmd,
            cwd=task.cwd,
            env=task.env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="")
            log.write(line)
        returncode = proc.wait()

    elapsed = time.perf_counter() - start_perf
    end_wall = now_iso()
    row = {
        "task": task.name,
        "status": "ok" if returncode == 0 else "failed",
        "returncode": returncode,
        "elapsed_seconds": f"{elapsed:.3f}",
        "elapsed_minutes": f"{elapsed / 60.0:.6f}",
        "start": start_wall,
        "end": end_wall,
        "cwd": str(task.cwd),
        "command": shlex.join(task.cmd),
        "log_file": str(log_path),
        "hostname": socket.gethostname(),
        "note": task.note,
    }
    append_csv(csv_path, row)
    append_jsonl(jsonl_path, row)
    print(f"    elapsed: {elapsed:.3f}s ({elapsed / 60.0:.3f} min), rc={returncode}")
    return returncode


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=["estimated"],
        help=(
            "Tasks or groups to run. Groups: "
            + ", ".join(sorted(TASK_GROUPS))
            + ". Individual tasks: sasrec_directlinear, bsarec_directlinear, "
            "gloss_train_1b, gloss_generate_1b, gloss_bm25_eval_1b, "
            "gloss_train_8b, gloss_generate_8b, gloss_bm25_eval_8b, "
            "tiger_full, tiger_eval_only, liger_full, liger_eval_only."
        ),
    )
    parser.add_argument("--dry-run", action="store_true", help="Print commands without running them.")
    parser.add_argument("--log-dir", default=None, help="Run log directory. Default: logs/timing_beauty/<timestamp>.")
    parser.add_argument("--gloss-python", default=default_gloss_python(), help="Python executable for GLoSS tasks.")
    parser.add_argument("--gloss-model-name", default=None, help="Checkpoint name/path under llama_modelsave for generation; applies to all GLoSS sizes unless size-specific values are set.")
    parser.add_argument("--gloss-1b-model-name", default=None, help="1B checkpoint name/path under llama_modelsave for generation.")
    parser.add_argument("--gloss-8b-model-name", default=None, help="8B checkpoint name/path under llama_modelsave for generation.")
    parser.add_argument("--generated-file", default=None, help="Generated JSON path relative to artifacts/raw/genqueries/beauty; applies to all GLoSS sizes unless size-specific values are set.")
    parser.add_argument("--generated-file-1b", default=None, help="1B generated JSON path relative to artifacts/raw/genqueries/beauty.")
    parser.add_argument("--generated-file-8b", default=None, help="8B generated JSON path relative to artifacts/raw/genqueries/beauty.")
    parser.add_argument("--gloss-1b-generate-batch-size", type=int, default=8, help="Batch size for GLoSS-1B generation timing.")
    parser.add_argument("--gloss-8b-generate-batch-size", type=int, default=8, help="Batch size for GLoSS-8B generation timing. Lower to 4 or 2 if 8B OOMs.")
    parser.add_argument("--bm25-index", default="beauty_title_bm25", help="BM25 index name under artifacts/raw/bm25_indexes.")
    parser.add_argument(
        "--liger-command-prefix",
        default="python",
        help="Command prefix for TIGER/LIGER, e.g. 'conda run -n liger python'.",
    )
    parser.add_argument("--device-id", default="0", help="CUDA device id passed to TIGER/LIGER.")
    parser.add_argument("--wandb-mode", default="offline", help="WANDB_MODE for measured tasks. Use disabled/offline as needed.")
    parser.add_argument("--liger-eval-keys", default="5,10", help="LIGER_EVAL_KEYS for eval-only tasks.")
    parser.add_argument("--liger-eval-retrieve-key", default="20", help="LIGER_EVAL_RETRIEVE_KEY for eval-only tasks.")
    parser.add_argument("--liger-filter-seen", action="store_true", help="Set LIGER_FILTER_SEEN=true for eval-only tasks.")
    parser.add_argument("--tiger-full-experiment-id", default="tiger_timing_Beauty")
    parser.add_argument("--liger-full-experiment-id", default="liger_timing_Beauty")
    parser.add_argument("--tiger-eval-experiment-id", default="tiger_gloss_Beauty")
    parser.add_argument("--liger-eval-experiment-id", default="liger_Beauty")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    tasks = build_tasks(args)
    selected_names = expand_tasks(args.tasks)
    missing = [name for name in selected_names if name not in tasks]
    if missing:
        print(f"Unknown task(s): {', '.join(missing)}", file=sys.stderr)
        return 2

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(args.log_dir) if args.log_dir else ROOT / "logs" / "timing_beauty" / stamp
    csv_path = run_dir / "summary.csv"
    jsonl_path = run_dir / "summary.jsonl"

    run_dir.mkdir(parents=True, exist_ok=True)
    selected = [tasks[name] for name in selected_names]
    if args.dry_run:
        print(f"Run directory: {run_dir}")
        for task in selected:
            env_bits = []
            for key in ("WANDB_MODE", "LIGER_EVAL_ONLY", "LIGER_EVAL_KEYS", "LIGER_EVAL_RETRIEVE_KEY", "LIGER_FILTER_SEEN"):
                if key in task.env:
                    env_bits.append(f"{key}={task.env[key]}")
            prefix = " ".join(env_bits)
            print(f"\n[{task.name}]")
            print(f"cd {shlex.quote(str(task.cwd))}")
            print(f"{prefix} {shlex.join(task.cmd)}".strip())
            if task.note:
                print(f"# {task.note}")
        return 0

    rc = 0
    print(f"Run directory: {run_dir}")
    for task in selected:
        task_rc = run_task(task, run_dir, csv_path, jsonl_path)
        if task_rc != 0:
            rc = task_rc
            print(f"Stopping after failed task: {task.name}", file=sys.stderr)
            break
    print(f"\nSummary CSV : {csv_path}")
    print(f"Summary JSONL: {jsonl_path}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
