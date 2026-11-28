# Router image for the demo stack.
#
# Reproducible install from uv.lock. The `serve` extra is enough to load a
# models-from-code pyfunc (it includes numpy and pandas, which mlflow.pyfunc
# imports and mlflow-skinny does not). Pass --build-arg INSTALL_DEMO=1 to also
# install the `demo` extra (transformers, torch, datasets) for the real
# Hugging Face classifiers. On Linux the lock pins the CPU torch wheel.
# The default is the light image.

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
