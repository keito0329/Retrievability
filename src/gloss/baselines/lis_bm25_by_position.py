import argparse
from typing import Dict, List

import bm25s
import numpy as np
import pandas as pd
from datasets import Dataset, load_from_disk
from ranx import Qrels, Run, evaluate

from src.gloss.baselines.lis_bm25 import (
    build_bm25_retriever,
    dataset_configs,
    get_qrels,
    prepare_metadata_for_retrieval,
)
from src.gloss.utils.project_dirs import (
    get_bm25_indexes_dir,
    get_hfdata_dir,
    get_peruser_metric_encoder_LIS,
    processed_data_dir,
)


def textbased_position_similar(
    dataset: Dataset,
    retriever: bm25s.BM25,
    item_id_to_nlang: Dict[str, str],
    items_compact: pd.DataFrame,
    config: Dict,
    position_from_end: int,
    k: int = 5,
) -> Dict[str, Dict[str, float]]:
    user_id_key = config["user_id_key"]
    item_id_key = config["item_id_key"]
    seen_key = "seen_" + item_id_key + "s"

    rows = []
    queries = []
    for i, seen_items in enumerate(dataset[seen_key]):
        if len(seen_items) < position_from_end:
            continue
        query_item = seen_items[-position_from_end]
        query_text = item_id_to_nlang.get(query_item)
        if query_text is None:
            continue
        rows.append(i)
        queries.append(query_text)

    if not queries:
        return {}

    query_tokens = bm25s.tokenize(queries, stopwords="en", show_progress=False)
    res, scores = retriever.retrieve(query_tokens, k=k, show_progress=False)

    run_dict = {}
    for result_i, dataset_i in enumerate(rows):
        user_id = dataset[user_id_key][dataset_i]
        item_indices = res[result_i]
        item_scores = scores[result_i]
        items = items_compact.iloc[item_indices][item_id_key].tolist()
        run_dict[user_id] = {
            item: float(score) for item, score in zip(items, item_scores)
        }
    return run_dict


def save_peruser_metrics(
    run: Run,
    config: Dict,
    dataset_name: str,
    position_from_end: int,
) -> str:
    df_metrics_list = []
    for metric_name, scores_dict in run.scores.items():
        df_metric = pd.DataFrame.from_dict(
            scores_dict, orient="index", columns=[metric_name]
        )
        df_metrics_list.append(df_metric)

    user_id_column_name = config.get("user_id_key", "user_id")
    if df_metrics_list:
        df_metrics = pd.concat(df_metrics_list, axis=1, join="outer")
        df_metrics.index.name = user_id_column_name
        df_metrics = df_metrics.reset_index()
    else:
        df_metrics = pd.DataFrame(columns=[user_id_column_name])

    save_dir = get_peruser_metric_encoder_LIS("bm25_by_position")
    save_path = save_dir / f"{dataset_name}_from_end_{position_from_end}.jsonl"
    df_metrics.to_json(save_path, orient="records", lines=True)
    return str(save_path)


def main(
    dataset_name: str,
    bm25_index_name: str,
    positions_from_end: List[int],
    k: int,
    metrics: List[str],
    dataset_split: str,
    data_family: str,
) -> None:
    if data_family not in dataset_configs:
        raise ValueError(
            f"Unsupported data_family: {data_family}. "
            f"Must be one of {list(dataset_configs.keys())}"
        )
    config = dataset_configs[data_family]

    dataset_path = str(get_hfdata_dir() / dataset_name)
    meta_corpus_path = str(processed_data_dir(dataset_name) / "meta_corpus.json")
    dataset = load_from_disk(dataset_path)
    split_dataset = dataset[dataset_split]

    items_compact, item_id_to_nlang = prepare_metadata_for_retrieval(
        meta_corpus_path, config
    )
    bm25_index_path = str(get_bm25_indexes_dir() / bm25_index_name)
    retriever = build_bm25_retriever(items_compact["nlang"].tolist(), bm25_index_path)

    qrels_dict = get_qrels(split_dataset, config)
    summary_rows = []

    for position_from_end in positions_from_end:
        print(f"\nEvaluating position_from_end={position_from_end}")
        run_dict = textbased_position_similar(
            split_dataset,
            retriever,
            item_id_to_nlang,
            items_compact,
            config,
            position_from_end=position_from_end,
            k=k,
        )
        run = Run(run_dict)
        position_qrels = Qrels(
            {user_id: qrels_dict[user_id] for user_id in run_dict}
        )
        ans = evaluate(position_qrels, run, metrics)
        save_path = save_peruser_metrics(run, config, dataset_name, position_from_end)

        row = {
            "dataset": dataset_name,
            "split": dataset_split,
            "position_from_end": position_from_end,
            "evaluated_users": len(run_dict),
            **ans,
        }
        summary_rows.append(row)
        print(row)
        print(f"Per-user metrics saved to {save_path}")

    summary_path = (
        get_peruser_metric_encoder_LIS("bm25_by_position")
        / f"{dataset_name}_{dataset_split}_summary.csv"
    )
    new_summary = pd.DataFrame(summary_rows)
    if summary_path.exists():
        old_summary = pd.read_csv(summary_path)
        new_summary = pd.concat([old_summary, new_summary], ignore_index=True)
        new_summary = new_summary.drop_duplicates(
            subset=["dataset", "split", "position_from_end"],
            keep="last",
        )
        new_summary = new_summary.sort_values("position_from_end")

    new_summary.to_csv(summary_path, index=False)
    print(f"\nSummary saved to {summary_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate BM25 last-item-search variants by history position."
    )
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--bm25_index_name", type=str, required=True)
    parser.add_argument(
        "--positions_from_end",
        nargs="+",
        type=int,
        default=[1, 2, 3, 4, 5],
        help="1 means the last seen item, 2 means the second-to-last item, etc.",
    )
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument(
        "--metrics", nargs="+", default=["recall@5", "ndcg@5", "mrr"]
    )
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--data_family", type=str, required=True, choices=["amazon"])
    args = parser.parse_args()

    main(
        dataset_name=args.dataset,
        bm25_index_name=args.bm25_index_name,
        positions_from_end=args.positions_from_end,
        k=args.k,
        metrics=args.metrics,
        dataset_split=args.split,
        data_family=args.data_family,
    )
