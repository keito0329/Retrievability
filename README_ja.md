# GLoSS: 逐次推薦のための生成言語モデルとセマンティック検索

[![arXiv](https://img.shields.io/badge/arXiv-2506.01910-b31b1b.svg)](https://arxiv.org/abs/2506.01910)

GLoSS は、LLaMA-3 によるクエリ生成と BM25 検索を組み合わせた逐次推薦フレームワークです。
4-bit QLoRA で RTX A5000 (24 GB VRAM) 1 枚から fine-tuning でき、Amazon Beauty/Toys/Sports データセットで SASRec・BSARec や P5・GPT4Rec などの LLM ベース手法を上回る性能を達成しています。

---

## 目次

1. [前提条件](#1-前提条件)
2. [環境構築](#2-環境構築)
   - [GLoSS 本体（uv）](#21-gloss-本体uv)
   - [SASRec / BSARec（自動）](#22-sasrec--bsarecサードパーティ--自動)
   - [TIGER / LIGER（Conda）](#23-tiger--ligerconda)
   - [Docker を使う場合](#24-docker-を使う場合)
3. [データ準備](#3-データ準備)
4. [各モデルの実行](#4-各モデルの実行)
5. [結果の確認](#5-結果の確認)
6. [論文結果の再現](#6-論文結果の再現)
7. [評価プロトコル](#7-評価プロトコル)
8. [プロジェクト構成](#8-プロジェクト構成)

---

## 1. 前提条件

| 要件 | 詳細 |
| :--- | :--- |
| OS | Linux（Ubuntu 20.04 以降推奨） |
| Python | 3.10（3.11 以降は非対応） |
| GPU | CUDA 対応 GPU（VRAM ≥ 24 GB を fine-tuning に推奨） |
| ツール | `uv`（パッケージ管理）、`conda`（TIGER/LIGER のみ） |
| ストレージ | データ + 成果物合計で約 20 GB 以上 |

**`uv` のインストール（未導入の場合）:**

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.bashrc   # または source ~/.zshrc
```

---

## 2. 環境構築

### 2.1 GLoSS 本体（uv）

リポジトリをクローンして依存パッケージをインストールします。

```bash
git clone https://github.com/keito0329/GLoSS.git
cd GLoSS

# 検索・評価用（GPU 不要）
uv sync

# fine-tuning・生成も行う場合（Unsloth が追加される）
uv sync --extra tune
```

> **ポイント:** `uv sync` だけで `.venv/` が自動作成されます。
> `--extra tune` は Linux 限定です（Unsloth が Windows 非対応）。

インストール確認：

```bash
.venv/bin/python -c "from src.gloss.utils.project_dirs import project_root; print(project_root())"
```

---

### 2.2 SASRec / BSARec（サードパーティ・自動）

`make train MODEL=sasrec ...` や `scripts/run_bsarec.sh` を実行すると、
`third_party/BSARec/` 内の uv プロジェクトが **自動的に** セットアップされます。
手動でセットアップしたい場合:

```bash
cd third_party/BSARec
uv sync
cd ../..
```

---

### 2.3 TIGER / LIGER（Conda）

TIGER/LIGER は独自の Conda 環境を使います。

**Conda のインストール（未導入の場合）:**

```bash
# Miniforge（推奨）
curl -L -O https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
bash Miniforge3-Linux-x86_64.sh
source ~/.bashrc
```

**liger 環境のセットアップ:**

```bash
conda env create -f third_party/liger/env.yml
conda activate liger
```

> この環境は TIGER/LIGER の学習・推論専用です。
> 結果の収集とメトリクス計算は GLoSS 本体の `.venv` で行います。

---

### 2.4 Docker を使う場合

ローカルへの Python 環境構築を省略したい場合は Docker が使えます。
リポジトリをコンテナに `/app` としてマウントするので、ホスト側でファイルを編集しても即座に反映されます。

#### 前提条件

- [Docker Engine](https://docs.docker.com/engine/install/) がインストール済みであること
- GPU を使う場合は [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html) が必要

```bash
# Docker のインストール確認
docker --version          # Docker 24.x 以降推奨
docker compose version    # Compose v2 以降推奨

# NVIDIA Container Toolkit の確認（GPU 使用時）
nvidia-smi
docker run --rm --gpus all nvidia/cuda:12.1.0-base-ubuntu22.04 nvidia-smi
```

---

#### イメージの構成

| サービス名 | Dockerfileターゲット | 用途 |
| :--- | :--- | :--- |
| `gloss` | `app` | データ準備・検索・評価（`gloss:uv` イメージ） |
| `gloss-tune` | `tune` | GLoSS fine-tuning（Unsloth 含む `gloss:tune` イメージ） |
| `bsarec` | `app` と同じ | SASRec/BSARec を直接実行する作業コンテナ |

---

#### イメージのビルド

```bash
# 検索・評価・データ処理用（gloss:uv）
docker compose build gloss

# fine-tuning 用（gloss:tune）— Unsloth・xformers を含む、ビルドに数分かかる
docker compose --profile tune build gloss-tune
```

> 初回ビルドは依存パッケージのダウンロードで 10〜20 分かかります。
> 2 回目以降はキャッシュが効くため数十秒で完了します。

---

#### コンテナの起動と入室

**長時間使う場合（バックグラウンド起動）:**

```bash
# コンテナを起動（ホストの UID/GID を渡してファイル権限を一致させる）
HOST_UID="$(id -u)" HOST_GID="$(id -g)" docker compose up -d gloss

# コンテナ内に入る
docker compose exec gloss bash

# 退出（コンテナは動き続ける）
exit

# コンテナを停止・削除
docker compose down
```

**fine-tuning 用コンテナ:**

```bash
HOST_UID="$(id -u)" HOST_GID="$(id -g)" docker compose --profile tune up -d gloss-tune
docker compose --profile tune exec gloss-tune bash
```

**一度だけ実行する場合（`--rm` で自動削除）:**

```bash
docker compose run --rm gloss python cli.py compare
docker compose run --rm gloss make results DATASET=beauty
```

---

#### コンテナ内での操作

コンテナ内では `make` コマンドがそのままホストと同じように使えます。

```bash
# コンテナに入った後
make setup                                # データのダウンロードと準備
make train MODEL=sasrec DATASET=beauty    # SASRec 学習
make eval  MODEL=gloss  DATASET=beauty LLM=1b   # GLoSS 評価
make results                              # 比較表の表示
```

Python スクリプトを直接呼ぶ場合（コンテナ内の Python は `/opt/venv/bin/python`）：

```bash
# コンテナ内では PATH に /opt/venv/bin が入っているため python で直接実行可能
python cli.py --help
python -m src.gloss.idrec.prepare_bsarec_data --dataset beauty
```

---

#### ボリュームについて

`docker-compose.yml` で 2 つの名前付きボリュームを使っています。

| ボリューム名 | マウント先 | 役割 |
| :--- | :--- | :--- |
| `uv-cache` | `/cache/uv` | uv のパッケージキャッシュ（再ビルド時に再利用） |
| `hf-cache` | `/cache/huggingface` | HuggingFace モデルキャッシュ（LLaMA などの重みを保持） |

プロジェクト自体（`data/`, `artifacts/` など）はホスト側 `.:/app` のマウントで共有されるので、コンテナ内で生成した結果はホストからも直接参照できます。

---

#### TIGER / LIGER の Docker 実行

TIGER/LIGER は独自の Conda 環境（`third_party/liger/env.yml`）を使うため、上記の GLoSS コンテナでは動きません。`third_party/liger/Dockerfile` が用意されているので、そちらを使います。

```bash
cd third_party/liger

# liger 用イメージのビルド
docker build -t liger:latest .

# LIGER Steam の学習（ホストの data/ をマウント）
docker run --rm --gpus all \
  -v "$(pwd)/../../data:/workspace/data" \
  -v "$(pwd)/results:/workspace/results" \
  -w /workspace \
  liger:latest \
  python run.py \
    dataset=steam \
    dataset.name=steam \
    dataset.content_model=sentence-t5-base \
    dataset.gloss_data_dir=/workspace/data/processed \
    seed=42 device_id=0 \
    method=setting test_method=liger \
    experiment_id=liger_steam \
    logging.mode=disabled

cd ../..
```

学習後、ホスト側で結果を取り込みます：

```bash
make eval MODEL=liger DATASET=steam
make results
```

---

## 3. データ準備

Amazon 2014 データのダウンロード・前処理・HuggingFace 形式への変換・BSARec 形式の作成を一括で行います。

```bash
make setup                                   # beauty + toys + sports（デフォルト）
make setup DATASETS='beauty toys sports'     # データセットを明示指定
```

処理の流れ:
1. Amazon 2014 review データを `data/raw/amazon/` にダウンロード
2. インタラクション・メタデータを `data/processed/` に前処理
3. HuggingFace Dataset 形式を `data/hf/` に作成（GLoSS fine-tuning 用）
4. BSARec 形式を `third_party/BSARec/src/data/gloss/` に作成（SASRec/BSARec 用）

> **時間の目安:** 1 データセットあたり 10〜30 分（回線速度による）
>
> 処理済みデータが必要な場合は [Google Drive](https://drive.google.com/file/d/1nYleGIZA2gBp9VfFLS6PiFc0myaKldlK/view?usp=drive_link) からダウンロードして `data/` に展開してください。

**Steam・ML-1M のデータ準備:**

```bash
# Steam（ダウンロードは process_steam.py が自動実行）
.venv/bin/python -m src.gloss.data.process_steam
.venv/bin/python -m src.gloss.data.make_hfdataset --category steam
.venv/bin/python -m src.gloss.idrec.prepare_bsarec_data --dataset steam  # ← 存在しないためスキップ

# ML-1M（事前に data/raw/ml-1m/ に ml-1m.zip を置く）
.venv/bin/python -m src.gloss.data.process_ml1m
.venv/bin/python -m src.gloss.data.make_hfdataset --category ml1m
```

---

## 4. 各モデルの実行

`make` コマンドで全モデルを統一的に実行できます。

### GLoSS（LLaMA fine-tuning + BM25 検索）

```bash
# フルパイプライン（prepare → train → generate → eval）
make all MODEL=gloss DATASET=beauty LLM=1b   # LLaMA-3.2-1B
make all MODEL=gloss DATASET=beauty LLM=3b   # LLaMA-3.2-3B
make all MODEL=gloss DATASET=beauty LLM=8b   # LLaMA-3.1-8B

# フェーズ個別実行
make train    MODEL=gloss DATASET=beauty LLM=1b   # QLoRA fine-tuning
make generate MODEL=gloss DATASET=beauty LLM=1b   # ビームサーチでクエリ生成
make eval     MODEL=gloss DATASET=beauty LLM=1b   # BM25 検索 + 評価指標計算
```

> fine-tuning に使用する設定ファイル: `configs/finetune/beauty2014/llama1b_1024_beauty.yml`
>
> 学習済みチェックポイントを使う場合は [Google Drive](https://drive.google.com/file/d/101olRNCsDW1rkOpUJVy5cHah9N29ZIIt/view?usp=drive_link) からダウンロードして `llama_modelsave/` に展開してください。

---

### SASRec / BSARec（ID ベースベースライン）

```bash
make all MODEL=sasrec DATASET=beauty
make all MODEL=bsarec DATASET=beauty

# 学習のみ・評価のみ
make train MODEL=sasrec DATASET=beauty
make eval  MODEL=sasrec DATASET=beauty
```

---

### LIS-BM25（最終アイテム検索ベースライン、学習不要）

```bash
make eval MODEL=lis-bm25 DATASET=beauty
make eval MODEL=lis-bm25 DATASET=toys
make eval MODEL=lis-bm25 DATASET=sports
```

---

### TIGER / LIGER

学習は `third_party/liger/` 内で Hydra を使って実行します。

**TIGER（Beauty の例）:**

```bash
conda activate liger
cd third_party/liger

python run.py \
  dataset=amazon_beauty \
  dataset.gloss_data_dir=../../data/processed \
  seed=42 device_id=0 \
  method=setting test_method=tiger \
  experiment_id=tiger_beauty \
  logging.mode=disabled

cd ../..
conda deactivate
```

**LIGER（Steam の例）:**

```bash
conda activate liger
cd third_party/liger

python run.py \
  dataset=steam \
  dataset.name=steam \
  dataset.content_model=sentence-t5-base \
  dataset.gloss_data_dir=../../data/processed \
  seed=42 device_id=0 \
  method=setting test_method=liger \
  experiment_id=liger_steam \
  logging.mode=disabled

cd ../..
conda deactivate
```

**学習後、結果を比較表に取り込む:**

```bash
make eval MODEL=tiger DATASET=beauty   # 結果ファイルを canonical パスにリンク
make eval MODEL=liger DATASET=steam
```

---

## 5. 結果の確認

```bash
make results                    # 全データセットの比較表
make results DATASET=beauty     # 1 データセットに絞る
make results MARKDOWN=1         # Markdown テーブル（論文・スライド用）
```

出力例:

```
Model                    Dataset       N    R@5    N@5   R@10   N@10
------------------------------------------------------------------------
SASRec                   beauty    3082   4.51   2.83   7.34   3.86
BSARec                   beauty    3082   4.89   3.08   7.82   4.19

GLoSS-1B                 beauty    3082   6.01   3.68    N/A    N/A
GLoSS-3B                 beauty    3082   6.43   3.97    N/A    N/A
GLoSS-8B                 beauty    3082   6.78   4.21    N/A    N/A
```

結果は `artifacts/raw/outputs/eval_table.csv` にも保存されます。

---

## 6. 論文結果の再現

```bash
# 1. データ準備
make setup

# 2. 全モデル・全データセットの実行
for DATASET in beauty toys sports; do
  make all MODEL=lis-bm25 DATASET=$DATASET
  make all MODEL=sasrec   DATASET=$DATASET
  make all MODEL=bsarec   DATASET=$DATASET
  make all MODEL=gloss    DATASET=$DATASET LLM=1b
  make all MODEL=gloss    DATASET=$DATASET LLM=3b
  make all MODEL=gloss    DATASET=$DATASET LLM=8b
done

# 3. 比較表の表示
make results
```

> TIGER/LIGER の再現は `third_party/liger/README.md` を参照してください。

---

## 7. 評価プロトコル

全モデルを同一プロトコルで評価することでフェアな比較を保証しています。

| 項目 | 設定 |
| :--- | :--- |
| データ分割 | leave-one-out（最後のアイテム = test、最後から 2 番目 = validation） |
| 候補集合 | 全アイテム（full catalog） |
| filter_seen | `True`（学習済みアイテムを候補から除外） |
| 評価指標 | Recall@K / NDCG@K（K = 5, 10, 20） |
| 対象ユーザー | idrec split の全公式テストユーザー |

---

## 8. プロジェクト構成

```text
GLoSS/
├── cli.py                    # 統一 CLI エントリーポイント
├── Makefile                  # make setup / train / eval / results
├── src/gloss/                # GLoSS 本体実装
│   ├── data/                 # データ前処理
│   ├── training/             # QLoRA fine-tuning
│   ├── generation/           # ビームサーチクエリ生成
│   ├── retrieval/            # BM25・dense 検索
│   ├── idrec/                # ID ベース比較プロトコル
│   └── baselines/            # LIS などのベースライン
├── analysis/                 # 分析・比較スクリプト
├── configs/
│   └── finetune/             # データセット・モデル別 fine-tuning 設定
├── data/
│   ├── raw/amazon/           # Amazon 2014 生データ（.gz）
│   ├── processed/            # 前処理済みインタラクション・メタデータ
│   └── hf/                   # HuggingFace Dataset 形式（fine-tuning 用）
├── third_party/
│   ├── BSARec/               # SASRec / BSARec 実装（uv 管理）
│   └── liger/                # TIGER / LIGER 実装（Conda 管理）
└── artifacts/raw/            # 生成された成果物（評価結果・インデックス等）
```

詳細は [PROJECT_LAYOUT.md](PROJECT_LAYOUT.md) を参照してください。
