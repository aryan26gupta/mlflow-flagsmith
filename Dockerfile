# Router image for the demo stack.
#
# Reproducible install from uv.lock. The serving extra is `serve`.
# The optional `demo` extra (transformers, torch, datasets, httpx) is already
# declared in pyproject.toml; pass --build-arg INSTALL_DEMO=1 to include it.
# This Dockerfile does not modify pyproject.toml or uv.lock.

FROM python:3.12-slim-bookworm

COPY --from=ghcr.io/astral-sh/uv:0.9.26 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH" \
    HF_HOME=/hf-home \
    MLFLOW_FLAGSMITH_HOST=0.0.0.0 \
    MLFLOW_FLAGSMITH_PORT=8080

WORKDIR /app

RUN useradd --create-home --uid 1000 --shell /usr/sbin/nologin app \
    && mkdir -p /hf-home \
    && chown app:app /hf-home

COPY pyproject.toml uv.lock README.md LICENSE NOTICE ./
COPY src ./src

ARG INSTALL_DEMO=0
RUN set -eu; \
    extras="--extra serve"; \
    if [ "$INSTALL_DEMO" = "1" ]; then extras="$extras --extra demo"; fi; \
    uv sync --frozen --no-dev --no-editable $extras; \
    chown -R app:app /app

USER app

EXPOSE 8080

ENTRYPOINT ["mlflow-flagsmith"]
CMD ["serve"]
