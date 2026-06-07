# Project Layout

このリポジトリは GLoSS 本体、比較モデル、データ、実験成果物が同居しています。
root 直下を読むときは、まず以下の分類で見ると把握しやすいです。

## 実験の実行 (cli.py)

全モデルの実行は `cli.py` 一つで統一しています。
同じ `--dataset` を指定することで、全モデルが同じ train/val/test split を使うことを保証します。

```bash
# フルパイプライン (prepare → train → generate → eval)
uv run python cli.py --model sasrec   --dataset beauty
uv run python cli.py --model bsarec   --dataset sports
uv run python cli.py --model tiger    --dataset toys
uv run python cli.py --model gloss    --dataset beauty --llm 1b
uv run python cli.py --model lis-bm25 --dataset beauty

# フェーズ指定
uv run python cli.py --model gloss  --dataset beauty --llm 8b --phase eval
uv run python cli.py --model sasrec --dataset beauty --phase train

# 結果の比較表
uv run python cli.py compare --dataset beauty
uv run python cli.py compare  # 全データセット
```

サポートモデル: `sasrec`, `bsarec`, `tiger`, `liger`, `gloss` (+ `--llm 1b|3b|8b`), `lis-bm25`

## Core Code

- `src/gloss/`
  - GLoSS 本体の実装です。
  - data processing, fine-tuning, generation, retrieval, evaluation, baseline, IDRec 比較, utility を役割別に配置しています。
- `analysis/`
  - search explainability, position analysis, hybrid/gated reranking などの分析コードです。
- `scripts/`
  - 実験をまとめて実行する shell script と、成果物整理 utility です。
- `tests/`
  - 軽量なテストコードです。

## Configuration

- `configs/`
  - 分析や実験の共通設定です。
- `configs/finetune/`
  - LLaMA fine-tuning 用の dataset/model 別設定です。
- `envs/`
  - Conda 環境定義です。
- `pyproject.toml`, `uv.lock`
  - Python/uv の依存関係定義です。

## Data And Indexes

全てのデータは `data/` 配下に集約しています。実験成果物・index は `artifacts/raw/` に寄せています。

- `data/raw/amazon/`
  - Amazon 2014 review metadata/review の raw cache（.gz）です。
- `data/raw/ml-1m/`
  - MovieLens-1M の raw データです。
- `data/raw/steam/`
  - Steam の raw データです。
- `data/processed/`
  - 前処理済み interaction/meta corpus です（beauty, sports, toys, ml1m, steam）。
- `data/hf/`
  - Hugging Face datasets 形式に変換した dataset です（LLM fine-tuning 用）。
- `artifacts/raw/bm25_indexes/`
  - BM25 retrieval index です。
- `artifacts/raw/genqueries/`
  - GLoSS generation の出力 query JSON です。

## Outputs And Results

- `results/`
  - 比較モデル別・分析別に整理した結果ビューです。
  - 多くは既存成果物への symlink です。
- `artifacts/`
  - `outputs/`, `peruser_metrics/`, `eval_results/`, `genqueries/`, `bm25_indexes/` をモデル別・データセット別・成果物種別に見るための整理ビューです。
  - 実体は `artifacts/raw/` にあり、`by_model/`, `by_dataset/`, `by_type/` は symlink と `manifest.tsv` で整理します。
- `models/`
  - checkpoint や外部モデル成果物への整理ビューです。
- `artifacts/raw/outputs/`
  - 分析 script や reranking 実験の raw output/cache です。
- `artifacts/raw/peruser_metrics/`
  - model/dataset/user 単位の評価 JSONL/CSV です。
- `artifacts/raw/eval_results/`
  - field comparison や追加評価 script の出力です。
- `all_metrics_logged/`
  - 過去の summary metrics です。
- `figures/`
  - paper/report 用の図です。
- `logs/`
  - 実行ログです。

## External / Baseline Repositories

これらは比較モデルの実装です。全て `third_party/` 配下にまとめています。
多くの script から `third_party/BSARec/` 等として参照されます。

- `third_party/BSARec/`
  - SASRec/BSARec など ID-based baseline 実装です。
- `third_party/liger/`
  - TIGER/LIGER 系の外部実験コードと結果です。
- `third_party/ID_generation/`
  - ID generation 系の補助コード/データです。

## Archives And Caches

- `models/gloss/archives/trained_models.zip`
  - 旧 root 直下の checkpoint archive です。
- `wheels/`
  - local wheel cache です。
- `unsloth_compiled_cache/`
  - Unsloth の自動生成 cache です。
- `.venv/`
  - local Python virtualenv です。

## Current Convention

GLoSS 本体の command は旧 `src/*.py` ではなく、必ず module path で実行します。

```bash
python -m src.gloss.data.make_hfdataset --category toys
python -m src.gloss.training.finetune_with_config --help
python -m src.gloss.generation.generate_withbeams --help
python -m src.gloss.retrieval.bm25_generated --help
python -m src.gloss.idrec.prepare_bsarec_data --help
```

ただし通常は `cli.py` 経由で実行することを推奨します。

## Protocol 一致の保証

全モデルの評価が同一プロトコルで行われていることを確認するポイント:

1. **同一 split**: `prepare` フェーズが `data/processed/{dataset}/df_withdup.json` から生成した split を全モデルが使用します。
2. **filter_seen=True**: 学習済みアイテムを候補から除外します (全モデル共通)。
3. **評価出力先**: `artifacts/raw/peruser_metrics/{idrec,gloss,lis}/{model}/{dataset}/` に統一。
4. **比較表**: `python cli.py compare` or `python -m analysis.compile_eval_table` で全モデルを横断比較。
