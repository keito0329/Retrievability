CLI := .venv/bin/python cli.py

.DEFAULT_GOAL := help

.PHONY: help setup train eval generate results all

# ── Help ───────────────────────────────────────────────────────────────────────
help:
	@echo ""
	@echo "GLoSS – Generative Language Models with Semantic Search"
	@echo ""
	@echo "Usage:"
	@echo "  make setup                            Download data and prepare all formats"
	@echo "  make setup DATASETS='beauty toys'     Limit to specific datasets"
	@echo ""
	@echo "  make train  MODEL=gloss   DATASET=beauty LLM=1b"
	@echo "  make train  MODEL=sasrec  DATASET=beauty"
	@echo "  make eval   MODEL=gloss   DATASET=beauty LLM=1b"
	@echo "  make eval   MODEL=sasrec  DATASET=beauty"
	@echo "  make all    MODEL=gloss   DATASET=beauty LLM=1b   # prepare+train+generate+eval"
	@echo ""
	@echo "  make results                          Show comparison table (all datasets)"
	@echo "  make results DATASET=beauty           Filter to one dataset"
	@echo "  make results MARKDOWN=1               Output as Markdown table"
	@echo ""
	@echo "Models:   sasrec  bsarec  tiger  liger  gloss  lis-bm25"
	@echo "Datasets: beauty  toys    sports  ml1m  steam"
	@echo "LLM:      1b  3b  8b   (required for model=gloss)"
	@echo ""

# ── Setup ──────────────────────────────────────────────────────────────────────
setup:
	uv sync
	$(CLI) setup $(if $(DATASETS),--datasets $(DATASETS),)

# ── Train ──────────────────────────────────────────────────────────────────────
train:
	@test -n "$(MODEL)"   || (echo "Error: MODEL is required  (e.g. make train MODEL=sasrec DATASET=beauty)"; exit 1)
	@test -n "$(DATASET)" || (echo "Error: DATASET is required"; exit 1)
	$(CLI) --model $(MODEL) --dataset $(DATASET) $(if $(LLM),--llm $(LLM),) --phase train

# ── Generate ───────────────────────────────────────────────────────────────────
generate:
	@test -n "$(MODEL)"   || (echo "Error: MODEL is required"; exit 1)
	@test -n "$(DATASET)" || (echo "Error: DATASET is required"; exit 1)
	$(CLI) --model $(MODEL) --dataset $(DATASET) $(if $(LLM),--llm $(LLM),) --phase generate

# ── Evaluate ───────────────────────────────────────────────────────────────────
eval:
	@test -n "$(MODEL)"   || (echo "Error: MODEL is required  (e.g. make eval MODEL=gloss DATASET=beauty LLM=1b)"; exit 1)
	@test -n "$(DATASET)" || (echo "Error: DATASET is required"; exit 1)
	$(CLI) --model $(MODEL) --dataset $(DATASET) $(if $(LLM),--llm $(LLM),) --phase eval

# ── Full pipeline ──────────────────────────────────────────────────────────────
all:
	@test -n "$(MODEL)"   || (echo "Error: MODEL is required"; exit 1)
	@test -n "$(DATASET)" || (echo "Error: DATASET is required"; exit 1)
	$(CLI) --model $(MODEL) --dataset $(DATASET) $(if $(LLM),--llm $(LLM),)

# ── Results ────────────────────────────────────────────────────────────────────
results:
	$(CLI) compare \
		$(if $(DATASET),--dataset $(DATASET),) \
		$(if $(MARKDOWN),--markdown,)
