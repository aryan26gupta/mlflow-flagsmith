# mlflow-flagsmith

An MLflow plugin that routes inference requests between MLflow Model Registry aliases
(e.g. `@champion`, `@challenger`) using Flagsmith multivariate flags with sticky
per-identity bucketing, and records exposures and outcomes for experimentation.

**Status:** pre-alpha. Nothing is implemented yet.

## Development

Requires [uv](https://docs.astral.sh/uv/) (Python 3.12 is pinned; 3.10+ is supported).

```sh
make install       # uv sync with dev group
make install-all   # also install all extras (serve, demo)
make check         # lint + typecheck + unit tests
make test-integration
```

## License

Apache-2.0. See [LICENSE](LICENSE).
