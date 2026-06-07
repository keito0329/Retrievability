# Source Module Map

`src/` は、役割別に整理した `src/gloss/` パッケージを中心に構成されています。

以前は `src/` 直下に、データ前処理、fine-tuning、生成、評価、baseline、
IDRec 比較用コードが混在していました。現在は GLoSS 本体の実装を
`src/gloss/` に移し、旧 `src/*.py`, `src/utils/*.py`, `src/idrec/*.py` は削除済みです。

## New Organized Paths

```text
src/gloss/
  data/
    process_metadata.py
    process_interactions.py
    make_hfdataset.py
    enrich_meta_corpus.py
    process_ml1m.py
    process_steam.py
  training/
    finetune_with_config.py
  generation/
    generate_withbeams.py
    generate_utils.py
  retrieval/
    bm25_generated.py
    bm25_generated_rankfusion.py
    dense_retriv_generated.py
    dense_faiss_generated.py
    dense_faiss_rankfusion.py
  evaluation/
    user_segments.py
    user_segments_combined.py
  baselines/
    eval_baseline_dataset_agno.py
    lis_bm25.py
    lis_dense.py
    lis_bm25_by_position.py
  idrec/
    prepare_bsarec_data.py
    evaluate_lis_idrec_protocol.py
    evaluate_dense_lis_idrec_protocol.py
    evaluate_gloss_filtered.py
    evaluate_gloss_dense_filtered.py
    summarize_peruser_metrics.py
    analysis_searchexplainability.py
  utils/
    project_dirs.py
```

## Command Rule

Use role-based module commands:

```bash
uv run python -m src.gloss.retrieval.bm25_generated ...
uv run python -m src.gloss.data.make_hfdataset ...
```

## Migration Plan

1. Use `src/gloss/...` as the source of truth for GLoSS data/training/generation/retrieval/evaluation/baseline/idrec code.
2. Update new scripts and docs to call `python -m src.gloss...`.
3. Keep `src/deprecated/` only for old reference code; active workflows should not depend on it.

This makes the intended structure explicit and avoids keeping duplicate active entry points.
