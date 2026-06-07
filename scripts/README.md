# Scripts Layout

`scripts/` は実験を組み合わせて実行するための shell / utility スクリプト置き場です。
GLoSS 側の Python 実装を呼ぶ場合は、旧 `src/*.py` 直接実行ではなく
`python -m src.gloss...` の役割別入口を使います。

## Main Pipelines

- `pulldata_process.sh`
  - Amazon Beauty / Toys / Sports の metadata, interactions, Hugging Face dataset を作成します。
  - 呼び出し先: `src.gloss.data.*`
- `run_steam_pipeline.sh`
  - Steam 用の LIGER 学習、GLoSS fine-tuning、beam search 生成、BM25 評価をまとめて実行します。
  - 呼び出し先: `src.gloss.training.*`, `src.gloss.generation.*`, `src.gloss.retrieval.*`
- `run_evaluation.sh`
  - SASRec / BSARec などの ID ベースモデルと LIS-BM25 を同じ protocol で評価し、summary CSV/JSON を作ります。
  - 呼び出し先: `src.gloss.idrec.*`

## Comparison And Analysis

- `compare_gloss_fields.sh`
  - GLoSS の BM25 評価で、title/category/description/brand の field 組み合わせを比較します。
  - 呼び出し先: `src.gloss.retrieval.bm25_generated*`
- `compare_lis_fields.sh`
  - LIS-BM25 baseline で同じ field 組み合わせを比較します。
  - 呼び出し先: `src.gloss.baselines.lis_bm25`
- `run_*search_gate*.sh`, `run_*gate_extra_analyses.sh`
  - SASRec などの推薦結果と検索系スコアを組み合わせる gate / utility ranker 系の実験を実行します。

## Baseline Helpers

- `run_bsarec.sh`
  - BSARec リポジトリ側の学習・評価を呼び出す helper です。
- `run_sasrec_multiseed.sh`
  - SASRec の seed 違い実験をまとめて実行します。
- `run_simple_methods.sh`
  - simple baseline 系の実験をまとめて実行します。

## Output Organization

- `organize_project_outputs.py`
  - `outputs/`, `eval_results/`, `peruser_metrics/`, `BSARec/src/output/` などに散らばった成果物を
    `results/` と `models/` 配下に symlink で整理します。
  - 元ファイルは移動・削除しません。

## Path Convention

GLoSS 本体の Python 実装:

```bash
python -m src.gloss.data.make_hfdataset --category toys
python -m src.gloss.retrieval.bm25_generated --help
```

BSARec / SASRec 比較モデルの内部パス:

```text
BSARec/src/...
```

これは外部比較モデル側の実体パスなので、`src.gloss...` には置き換えません。
