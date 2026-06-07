# Diagnosing Lexical Text-Anchor Retrievability in Sequential Recommendation Benchmarks

> CIKM 2026 Short Paper

This repository contains the code for the paper *Diagnosing Lexical Text-Anchor Retrievability in Sequential Recommendation Benchmarks* (CIKM'26).

We diagnose whether next-item targets in sequential recommendation benchmarks are lexically recoverable from recent history-item titles via BM25, and test whether this title-anchor evidence can shift aggregate accuracy when injected into ID-based models without additional training.

---

## Setup

### Requirements

- Python 3.10+, `uv` ([install](https://docs.astral.sh/uv/getting-started/installation/))
- BSARec for SASRec/BSARec training, placed at `third_party/BSARec/`

### Install

```bash
git clone <repository-url>
cd Retrievability
uv sync
```

### Data

```bash
bash scripts/pulldata_process.sh   # download and preprocess Amazon / ML-1M / Steam
```

---

## Reproducing Results

### Section 3 — BM25 Retrievability Diagnostic

```bash
# Last-title and by-position diagnostic (Figure 1)
python -m src.gloss.baselines.lis_bm25 --dataset amazon --data_name beauty
python -m src.gloss.baselines.lis_bm25_by_position --dataset amazon --data_name beauty
```

### Section 4 — Training-Free Reranking (Direct Linear)

#### Step 1: Train SASRec / BSARec and export top-100 predictions

```bash
bash scripts/run_sasrec_multiseed.sh                               # SASRec (3 seeds)
bash scripts/run_bsarec.sh --model_type BSARec --data_name beauty  # BSARec
```

#### Step 2: Run Direct Linear probe

```bash
bash scripts/run_simple_methods.sh   # linear_gate scorer = Direct Linear (DL)
```

Results are written to `artifacts/raw/outputs/search_explainability/`.

#### Step 3: Compile Table 2 / Table 3

```bash
python -m analysis.compile_eval_table
```

---

## Evaluation Protocol

| Setting | Value |
| --- | --- |
| Split | Chronological leave-one-out |
| Candidate set | Full item catalog (no sampled negatives) |
| filter_seen | True |
| Metrics | Recall@K, NDCG@K at K = 5, 10, 20 |
| Regime partition | Recent-5 anchor-union BM25@10 |

---

## Project Structure

```text
├── src/gloss/
│   ├── baselines/        # BM25 diagnostics and evaluation scripts
│   └── evaluation/       # User-segment evaluation
├── analysis/             # Regime-level analysis and Direct Linear
├── scripts/
│   ├── run_sasrec_multiseed.sh
│   ├── run_bsarec.sh
│   └── run_simple_methods.sh
├── configs/
│   └── search_explainability.yaml
└── third_party/BSARec/   # SASRec / BSARec (not tracked; clone separately)
```

---

## Citation

```bibtex
@inproceedings{anon2026diagnosing,
  title     = {Diagnosing Lexical Text-Anchor Retrievability in Sequential Recommendation Benchmarks},
  author    = {Anonymous Author(s)},
  booktitle = {Proceedings of the 35th ACM International Conference on Information and Knowledge Management},
  series    = {CIKM '26},
  year      = {2026}
}
```
