# mlflow-flagsmith

An MLflow plugin that routes inference requests between MLflow Model Registry aliases
(e.g. `@champion`, `@challenger`) using Flagsmith multivariate flags with sticky
per-identity bucketing, and records exposures and outcomes for experimentation.

**Status:** pre-alpha. Nothing is implemented yet.

## Routing semantics

Each request is routed by evaluating a Flagsmith flag for the caller's identity. The
flag value is an alias name (`champion`) or a JSON object (`{"alias": "challenger"}`).

| `RouteSource` | Meaning |
| --- | --- |
| `flag` | Served the alias the flag assigned. |
| `flag_disabled` | Flag disabled (kill switch): default alias, not a fallback. |
| `fallback` | Default alias served because of a `FallbackReason`. |

| `FallbackReason` | Cause |
| --- | --- |
| `evaluation_error` | The flag evaluation raised. |
| `invalid_flag_value` | The flag value could not be parsed. |
| `unknown_alias` | The assigned alias is not loaded (never resolved, or never loaded). |

If a non-default alias fails to refresh, the previously loaded version keeps serving
(logged with `stale=True`); a default-alias refresh failure raises and keeps the old snapshot.

**Exposures** are recorded (via the optional `exposure_recorder`) only when the source is
`flag`, the identity is in a running experiment, and the flag carries a variant key and
experiment id. The exposure value is the flag's variant key, exactly as the Flagsmith SDK
sends it: identities in the control bucket are exposed as `control` even though they are
served the control value (e.g. `champion`). Variant keys and aliases are independent;
`source == flag` already guarantees the served alias is the one the flag assigned. Exposures
are recorded after a successful prediction and never on `flag_disabled` or `fallback`;
recording failures are logged and never fail the request. Model errors surface as
`PredictionError`.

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
