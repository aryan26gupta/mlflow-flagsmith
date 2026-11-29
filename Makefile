.PHONY: install install-all lint format typecheck test test-integration check clean \
	demo-up demo-up-router demo-bootstrap demo-models demo-simulate demo-usage demo-dashboards \
	demo demo-down demo-clean

install:
	uv sync

install-all:
	uv sync --all-extras

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff check --fix .
	uv run ruff format .

typecheck:
	uv run mypy

test:
	uv run pytest tests/unit --cov=mlflow_flagsmith --cov-fail-under=90

test-integration:
	RUN_INTEGRATION=1 uv run pytest -m integration

check: lint typecheck test

COMPOSE = docker compose -f demo/docker-compose.yml --env-file demo/.env

demo-up:
	uv run python -m demo.bootstrap_flagsmith --ensure-secrets-only --env-file demo/.env
	$(COMPOSE) up -d --wait --wait-timeout 180

# Full demo image (torch + transformers). `INSTALL_DEMO=0 make demo-up-router`
# builds the light image used in CI. The `demo` profile also starts Prometheus and Grafana.
demo-up-router:
	uv run python -m demo.bootstrap_flagsmith --ensure-secrets-only --env-file demo/.env
	INSTALL_DEMO=$${INSTALL_DEMO:-1} $(COMPOSE) --profile demo up -d --build --wait --wait-timeout 900

demo-bootstrap:
	uv run python -m demo.bootstrap_flagsmith --api-url http://localhost:8000/api/v1 --env-file demo/.env

# Real Hugging Face models. `TINY=1` registers the keyword stand-ins (no downloads).
demo-models:
	set -a; if [ -f demo/.env ]; then . ./demo/.env; fi; set +a; \
	uv run python -m demo.register_models $(if $(TINY),--tiny,)

# Short offline traffic. Override with `SIMULATE_ARGS="--offline-samples --users 20"`.
SIMULATE_ARGS ?= --offline-samples --users 40 --concurrency 4

demo-simulate:
	uv run python -m demo.simulate $(SIMULATE_ARGS)

# Flagsmith rolls usage into the flag's Usage chart hourly, in closed 15-minute buckets.
# This runs that job now; usage from the still-open bucket appears after it closes.
demo-usage:
	$(COMPOSE) exec -T flagsmith python manage.py shell -c \
		"from app_analytics.tasks import populate_bucket; populate_bucket(15, 60)"

# Prometheus and Grafana come up with `demo-up-router`. `OPEN=1` also opens the dashboard.
demo-dashboards:
	@echo "Grafana dashboard: http://localhost:3000/d/mlflow-flagsmith-router"
	@echo "Prometheus:        http://localhost:9090/targets"
	@if [ -n "$(OPEN)" ]; then \
		if command -v open >/dev/null; then open http://localhost:3000/d/mlflow-flagsmith-router; \
		else xdg-open http://localhost:3000/d/mlflow-flagsmith-router; fi; \
	fi

# Full walkthrough: real models and the demo extra. `TINY=1 make demo` stays small.
demo:
	$(MAKE) demo-up
	$(MAKE) demo-bootstrap
	$(MAKE) demo-models
	$(MAKE) demo-up-router
	$(MAKE) demo-simulate

demo-down:
	$(COMPOSE) --profile demo down

demo-clean:
	$(COMPOSE) --profile demo down -v

clean:
	rm -rf .venv dist build .mypy_cache .ruff_cache .pytest_cache .coverage htmlcov
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
