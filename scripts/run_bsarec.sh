#!/usr/bin/env bash
# Run BSARec main.py for one dataset/model combination.
#
# Usage:
#   scripts/run_bsarec.sh [--model_type MODEL] [--data_name DATA] [EXTRA_ARGS...]
#
# Environment variables:
#   USE_DOCKER=1   Run inside the bsarec Docker service (default: 0, use uv)
#   BSAREC_ROOT    Path to BSARec repo root (default: ./BSARec relative to this script)
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
BSAREC_ROOT="${BSAREC_ROOT:-${REPO_ROOT}/third_party/BSARec}"
BSAREC_SRC="${BSAREC_ROOT}/src"
USE_DOCKER="${USE_DOCKER:-0}"

if [[ ! -f "${BSAREC_SRC}/main.py" ]]; then
    echo "ERROR: BSARec main.py not found at ${BSAREC_SRC}/main.py" >&2
    exit 1
fi

if [[ "${USE_DOCKER}" == "1" ]]; then
    exec docker compose -f "${REPO_ROOT}/docker-compose.yml" \
        run --rm bsarec \
        python main.py "$@"
else
    # uv path: auto-sync BSARec venv if missing, then cd into BSARec/src.
    if [[ -f "${BSAREC_ROOT}/pyproject.toml" && ! -d "${BSAREC_ROOT}/.venv" ]]; then
        echo "==> Running uv sync in ${BSAREC_ROOT} ..."
        (cd "${BSAREC_ROOT}" && uv sync --no-dev)
    fi

    cd "${BSAREC_SRC}"

    # Prefer BSARec's own venv; fall back to GLoSS venv.
    if [[ -f "${BSAREC_ROOT}/.venv/bin/python" ]]; then
        PYTHON="${BSAREC_ROOT}/.venv/bin/python"
    elif [[ -f "${REPO_ROOT}/.venv/bin/python" ]]; then
        PYTHON="${REPO_ROOT}/.venv/bin/python"
    else
        PYTHON="python"
    fi

    exec "${PYTHON}" main.py "$@"
fi
