# GLoSS Source Layout

This package is the organized source tree for the project.

GLoSS data processing, fine-tuning, generation, retrieval, evaluation, baseline,
IDRec comparison, and utility implementations live here.

Examples:

```bash
uv run python -m src.gloss.data.make_hfdataset --category toys
uv run python -m src.gloss.training.finetune_with_config --config configs/finetune/toys2014/llama1b_1024_toys.yml --dataset toys
uv run python -m src.gloss.generation.generate_withbeams --help
uv run python -m src.gloss.retrieval.bm25_generated --help
uv run python -m src.gloss.baselines.lis_bm25 --help
```

Use `python -m src.gloss...` for command-line entry points.
