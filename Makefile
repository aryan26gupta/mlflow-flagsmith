.PHONY: install install-all lint format typecheck test test-integration check clean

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

clean:
	rm -rf .venv dist build .mypy_cache .ruff_cache .pytest_cache .coverage htmlcov
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
