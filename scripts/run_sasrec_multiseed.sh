#!/usr/bin/env bash
# SASRec Beauty を複数シードで学習・予測保存
# Usage: bash scripts/run_sasrec_multiseed.sh

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
BSAREC_SRC="${REPO_ROOT}/third_party/BSARec/src"

PYTHON="${REPO_ROOT}/third_party/BSARec/.venv/bin/python"
if [[ ! -f "${PYTHON}" ]]; then
    PYTHON="python"
fi

for SEED in 0 1 2; do
    echo "====== SASRec Beauty seed=${SEED} at $(date) ======"
    cd "${BSAREC_SRC}"
    "${PYTHON}" main.py \
        --data_dir data/gloss/ \
        --data_name gloss_beauty \
        --model_type SASRec \
        --train_name "SASRec_gloss_beauty_seed${SEED}" \
        --seed "${SEED}" \
        --lr 0.001 \
        --batch_size 256 \
        --epochs 200 \
        --patience 10 \
        --hidden_size 64 \
        --num_hidden_layers 2 \
        --num_attention_heads 1 \
        --max_seq_length 50 \
        --eval_topk 100 \
        --metrics_k 10 \
        --save_eval_split test \
        --id_map_dir data/gloss/gloss_beauty_maps \
        --peruser_output_path "${REPO_ROOT}/artifacts/raw/peruser_metrics/idrec/SASRec/test_seed${SEED}/beauty_test.jsonl" \
        --predictions_output_path "${REPO_ROOT}/artifacts/raw/peruser_metrics/idrec/SASRec/test_seed${SEED}/beauty_predictions.jsonl" \
        2>&1 | tee "${REPO_ROOT}/artifacts/raw/eval_results/sasrec_beauty_seed${SEED}.log"
    echo "====== Done seed=${SEED} at $(date) ======"
done
