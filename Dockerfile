FROM ghcr.io/astral-sh/uv:python3.10-bookworm-slim AS base

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/tmp \
    MPLBACKEND=Agg \
    PYTHONPATH=/app \
    HF_HOME=/cache/huggingface \
    MPLCONFIGDIR=/tmp/matplotlib \
    UV_CACHE_DIR=/cache/uv \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:${PATH}"

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        bash \
        build-essential \
        ca-certificates \
        git \
        gzip \
        wget \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /cache/uv /cache/huggingface /tmp/matplotlib \
    && chmod -R 0777 /cache /tmp/matplotlib

FROM base AS deps
COPY pyproject.toml uv.lock README.md .python-version ./
RUN uv sync --no-dev --no-install-project --locked

FROM deps AS app
COPY . .
CMD ["bash"]

FROM base AS tune-deps
COPY pyproject.toml uv.lock README.md .python-version ./
RUN uv sync --no-dev --no-install-project --locked --extra tune

FROM tune-deps AS tune
COPY . .
CMD ["bash"]
