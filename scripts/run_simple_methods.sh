#!/usr/bin/env bash
# Run simple search-injection methods for BSARec and SASRec.
# Compares: rrf_w_grid (no training), two_scalar (2 params), linear_gate (linear gate),
#           fixed_search_no_gate (existing ablation), normalized_search_gate (full).
set -euo pipefail

DATASETS="${DATASETS:-beauty toys sports}"
SEED="${SEED:-13}"
CANDIDATE_CACHE="artifacts/raw/outputs/search_explainability/candidate_cache"
# Set to "pos1 recent5_rrf_recency" for the legacy RRF-style candidate set.
CANDIDATE_SEARCH_SOURCES="${CANDIDATE_SEARCH_SOURCES:-recent5_reciprocal_recency}"
RRF_K="${RRF_K:-0}"

run_grid() {
  local model="$1"; local ds="$2"; local field_sets="$3"
  docker compose run --rm --user 1002:1002 gloss \
    python -m analysis.search_gated_ranker \
      --config configs/search_explainability.yaml \
      --datasets "${ds}" --models "${model}" \
      --protocol official_validation \
      --validation_pred_path "artifacts/raw/peruser_metrics/idrec/${model}/validation_top100/{dataset}_predictions.jsonl" \
      --test_pred_path "artifacts/raw/peruser_metrics/idrec/${model}/test_top100/{dataset}_predictions.jsonl" \
      --search_field_sets ${field_sets} \
      --candidate-search-sources ${CANDIDATE_SEARCH_SOURCES} \
      --base_depth 50 --search_depth 80 --popular_depth 0 --max_candidates 120 \
      --policy learned_full \
      --scorer rrf_w_grid \
      --w_grid 0.1 0.2 0.5 1.0 2.0 3.0 5.0 \
      --extra_ks 10 20 \
      --output_prefix simple_rrf_grid \
      --seed "${SEED}" --candidate_cache_dir "${CANDIDATE_CACHE}" --log_level INFO
}

run_learned() {
  local model="$1"; local ds="$2"; local scorer="$3"; local field_sets="$4"; local prefix="$5"
  local base_col="${6:-base_rrf}"
  docker compose run --rm --user 1002:1002 gloss \
    python -m analysis.search_gated_ranker \
      --config configs/search_explainability.yaml \
      --datasets "${ds}" --models "${model}" \
      --protocol official_validation \
      --validation_pred_path "artifacts/raw/peruser_metrics/idrec/${model}/validation_top100/{dataset}_predictions.jsonl" \
      --test_pred_path "artifacts/raw/peruser_metrics/idrec/${model}/test_top100/{dataset}_predictions.jsonl" \
      --search_field_sets ${field_sets} \
      --candidate-search-sources ${CANDIDATE_SEARCH_SOURCES} \
      --base_depth 50 --search_depth 80 --popular_depth 0 --max_candidates 120 \
      --cost_lambdas 0.0 0.0001 0.001 0.01 0.05 \
      --epochs 12 --eval_every 1 --patience 3 \
      --batch_size 512 --score_batch_size 32768 --hidden 32 \
      --policy learned_full --objective listwise --gate_scope candidate \
      --scorer "${scorer}" \
      --gate-cost-mode effective_contribution \
      --missing-target-policy skip \
      --search-evidence-mode rrf_with_agreement \
      --normalize-search-evidence max \
      --rrf-k "${RRF_K}" --extra_ks 10 20 \
      --base_prior_col "${base_col}" \
      --output_prefix "${prefix}" \
      --seed "${SEED}" --candidate_cache_dir "${CANDIDATE_CACHE}" --log_level INFO
}

for ds in ${DATASETS}; do
  case "${ds}" in
    beauty)  fields="title title+brand" ;;
    toys)    fields="title title+category+description+brand" ;;
    sports)  fields="title title+category+description+brand" ;;
    *)       fields="title title+brand" ;;
  esac

  for model in BSARec SASRec; do
    echo "=== ${model} / ${ds} ==="
    run_grid   "${model}" "${ds}" "${fields}"
    run_learned "${model}" "${ds}" "two_scalar"   "${fields}" "simple_two_scalar"   "base_score_norm"
    run_learned "${model}" "${ds}" "linear_gate"  "${fields}" "simple_linear_gate"  "base_rrf"
    run_learned "${model}" "${ds}" "fixed_search_no_gate" "${fields}" "simple_fixed_no_gate" "base_rrf"
  done
done

echo ""
echo "=== Summary ==="
docker compose run --rm --user 1002:1002 gloss python3 - <<'PYEOF'
import pandas as pd, glob, os

methods = [
    ("rrf_w_grid",      "simple_rrf_grid"),
    ("two_scalar",      "simple_two_scalar"),
    ("linear_gate",     "simple_linear_gate"),
    ("fixed_search_no_gate", "simple_fixed_no_gate"),
]

rows = []
for scorer, prefix in methods:
    for ds in ["beauty","toys","sports"]:
        for model in ["BSARec","SASRec"]:
            path = f"artifacts/raw/outputs/search_explainability/{ds}/{prefix}_{model}_selected.csv"
            if not os.path.exists(path): continue
            df = pd.read_csv(path)
            t = df[df["split"]=="test"]
            if t.empty: continue
            t = t.iloc[0]
            rows.append({
                "method": scorer, "dataset": ds, "model": model,
                "R@5": round(t["recall@5"]*100, 2),
                "base_R@5": round(t["base_recall@5"]*100, 2),
                "delta_R@5": round((t["recall@5"]-t["base_recall@5"])*100, 2),
                "N@5": round(t["ndcg@5"]*100, 2),
                "R@10": round(t.get("recall@10",0)*100, 2),
                "R@20": round(t.get("recall@20",0)*100, 2),
            })

df_all = pd.DataFrame(rows)
for model in ["BSARec","SASRec"]:
    print(f"\n## {model}")
    sub = df_all[df_all["model"]==model]
    print(sub[["method","dataset","R@5","base_R@5","delta_R@5","N@5","R@10","R@20"]].sort_values(["dataset","method"]).to_string(index=False))
PYEOF
