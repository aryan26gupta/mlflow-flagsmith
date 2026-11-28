.PHONY: install install-all lint format typecheck test test-integration check clean \
	demo-up demo-up-router demo-bootstrap demo-down demo-clean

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

demo-up-router:
	uv run python -m demo.bootstrap_flagsmith --ensure-secrets-only --env-file demo/.env
	$(COMPOSE) --profile demo up -d --build --wait --wait-timeout 300

demo-bootstrap:
	uv run python -m demo.bootstrap_flagsmith --api-url http://localhost:8000/api/v1 --env-file demo/.env

demo-down:
	$(COMPOSE) --profile demo down

demo-clean:
	$(COMPOSE) --profile demo down -v

clean:
	rm -rf .venv dist build .mypy_cache .ruff_cache .pytest_cache .coverage htmlcov
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
