#!/usr/bin/env bash
# Compare LIS-BM25 (last-item text search) accuracy across metadata field combinations.
#
# Usage:
#   scripts/compare_lis_fields.sh [OPTIONS]
#
# Options:
#   --datasets   Comma-separated list: beauty,toys,sports  (default: beauty,toys,sports)
#   --split      Dataset split to evaluate             (default: test)
#   --k          Top-k for retrieval metrics           (default: 5)
#   --output_dir Where to save logs and summary table  (default: ./artifacts/raw/eval_results/lis_field_comparison)
#
# Field combinations tested (9 total):
#   title | category | description | brand
#   title+category | title+description | title+brand
#   title+category+description | title+category+description+brand
#
# BM25 indexes are built (once) per dataset×field combination and reused on subsequent runs.
# Each combination's per-user metrics are saved separately under artifacts/raw/peruser_metrics/lis/bm25/.
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# ---------- Defaults ----------
DATASETS="beauty,toys,sports"
SPLIT="test"
K=5
OUTPUT_DIR="${REPO_ROOT}/artifacts/raw/eval_results/lis_field_comparison"

# ---------- Argument parsing ----------
while [[ $# -gt 0 ]]; do
    case "$1" in
        --datasets)   DATASETS="$2";    shift 2 ;;
        --split)      SPLIT="$2";       shift 2 ;;
        --k)          K="$2";           shift 2 ;;
        --output_dir) OUTPUT_DIR="$2";  shift 2 ;;
        *) echo "Unknown option: $1" >&2; exit 1 ;;
    esac
done

mkdir -p "${OUTPUT_DIR}"

# ---------- Field combinations ----------
# Each entry is a space-separated list of fields passed to --fields.
FIELD_COMBOS=(
    "title"
    "category"
    "description"
    "brand"
    "title category"
    "title description"
    "title brand"
    "title category description"
    "title category description brand"
)

# ---------- Python interpreter ----------
if [[ -f "${REPO_ROOT}/.venv/bin/python" ]]; then
    PYTHON="${REPO_ROOT}/.venv/bin/python"
else
    PYTHON="python"
fi

IFS=',' read -ra DATASET_LIST <<< "${DATASETS}"

# TSV to accumulate results
RESULTS_FILE="${OUTPUT_DIR}/results.tsv"
printf "fields\tdataset\trecall@%s\tndcg@%s\tmrr\n" "${K}" "${K}" > "${RESULTS_FILE}"

# ---------- Main loop ----------
for fields_str in "${FIELD_COMBOS[@]}"; do
    # "title category" → "title_category" (used in index / file names)
    fields_label="${fields_str// /_}"

    for dataset in "${DATASET_LIST[@]}"; do
        index_name="${dataset}_${fields_label}_bm25"
        log_file="${OUTPUT_DIR}/${dataset}_${fields_label}.log"

        echo ""
        echo "==> [LIS] dataset=${dataset} | fields=[${fields_str}]"

        PYTHONPATH="${REPO_ROOT}" "${PYTHON}" -m src.gloss.baselines.lis_bm25 \
            --dataset       "${dataset}" \
            --data_family   amazon \
            --bm25_index_name "${index_name}" \
            --split         "${SPLIT}" \
            --k             "${K}" \
            --label         "${fields_label}" \
            --fields        ${fields_str} \
            2>&1 | tee "${log_file}"

        # Extract aggregate metrics and append to TSV
        PYTHONPATH="${REPO_ROOT}" "${PYTHON}" - \
            "${fields_str}" "${dataset}" "${log_file}" "${RESULTS_FILE}" "${K}" <<'PYEOF'
import sys, re

fields_str, dataset, log_file, results_file, k = sys.argv[1:]

with open(log_file) as f:
    content = f.read()

def extract(key):
    m = re.search(rf"'{re.escape(key)}':\s*(?:np\.float64\()?([0-9.eE+\-]+)\)?", content)
    return float(m.group(1)) if m else float('nan')

recall = extract(f"recall@{k}")
ndcg   = extract(f"ndcg@{k}")
mrr    = extract("mrr")

label = fields_str.replace(' ', '+')
with open(results_file, 'a') as f:
    f.write(f"{label}\t{dataset}\t{recall:.6f}\t{ndcg:.6f}\t{mrr:.6f}\n")
PYEOF
    done
done

# ---------- Print comparison table ----------
echo ""
echo "================================================================"
echo " LIS field comparison — ${SPLIT} split"
echo "================================================================"

PYTHONPATH="${REPO_ROOT}" "${PYTHON}" - "${RESULTS_FILE}" "${K}" <<'PYEOF'
import sys

results_file, k = sys.argv[1], sys.argv[2]

with open(results_file) as f:
    lines = f.read().strip().split('\n')

rows = [l.split('\t') for l in lines[1:]]  # skip header

datasets     = sorted({r[1] for r in rows})
fields_order = list(dict.fromkeys(r[0] for r in rows))  # preserve insertion order

lookup = {(r[0], r[1]): (float(r[2]), float(r[3]), float(r[4])) for r in rows}

COL_F = 34   # fields column width
COL_V = 12   # value column width

def print_metric(label, idx):
    print(f"\nMetric: {label}")
    header = f"{'Fields':<{COL_F}}" + "".join(f"{d:>{COL_V}}" for d in datasets)
    print(header)
    print("-" * len(header))
    for fields in fields_order:
        vals = [lookup.get((fields, d), (float('nan'),)*3)[idx] for d in datasets]
        print(f"{fields:<{COL_F}}" + "".join(f"{v:>{COL_V}.4f}" for v in vals))

print_metric(f"recall@{k}", 0)
print_metric(f"ndcg@{k}",   1)
print_metric("mrr",          2)

print(f"\nFull results : {results_file}")
print(f"Run logs     : {results_file.rsplit('/', 1)[0]}/")
PYEOF

echo ""
echo "Done."
