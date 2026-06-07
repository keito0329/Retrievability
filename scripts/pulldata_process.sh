#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH="${PYTHONPATH:-$(pwd)}"
export MPLBACKEND="${MPLBACKEND:-Agg}"

run_category() {
    local category="$1"
    local metadata_url="$2"
    local reviews_url="$3"

    echo "==> Processing metadata for ${category}"
    python -m src.gloss.data.process_metadata \
        --url "${metadata_url}" \
        --category "${category}"

    echo "==> Processing interactions for ${category}"
    python -m src.gloss.data.process_interactions \
        --reviews_url "${reviews_url}" \
        --category "${category}"

    echo "==> Building Hugging Face dataset for ${category}"
    python -m src.gloss.data.make_hfdataset \
        --category "${category}"
}

run_category \
    beauty \
    "https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/meta_Beauty.json.gz" \
    "https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/reviews_Beauty_5.json.gz"

run_category \
    toys \
    "https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/meta_Toys_and_Games.json.gz" \
    "https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/reviews_Toys_and_Games_5.json.gz"

run_category \
    sports \
    "https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/meta_Sports_and_Outdoors.json.gz" \
    "https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/reviews_Sports_and_Outdoors_5.json.gz"
