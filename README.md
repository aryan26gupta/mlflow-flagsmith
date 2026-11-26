# mlflow-flagsmith

An MLflow plugin that routes inference requests between MLflow Model Registry aliases
(e.g. `@champion`, `@challenger`) using Flagsmith multivariate flags with sticky
per-identity bucketing, and records exposures and outcomes for experimentation.

**Status:** pre-alpha. Routing, exposures, conversion tracking and the runtime lifecycle are implemented.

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

## Lifecycle

`RouterRuntime` is the composition root: it builds the Flagsmith client, router and
conversion tracker, runs a background alias refresher, and flushes events on shutdown.

```python
from mlflow_flagsmith import RouterRuntime, RouterSettings

settings = RouterSettings()  # reads MLFLOW_FLAGSMITH_* from the environment
with RouterRuntime.from_settings(settings) as runtime:
    result = runtime.predict("user-42", "I love this")
    runtime.track_conversion("user-42", "thumbs_up", value=1)
```

- `start()` (or entering the `with` block) refreshes aliases synchronously. If that first
  refresh fails it raises `RuntimeStartupError` so a server fails fast; later refresh
  failures are logged and the previous snapshot keeps serving.
- A single background thread re-resolves aliases every `alias_refresh_interval_seconds`.
- **`close()` must run at shutdown** (the context manager does it). It refuses new
  conversions, stops the refresher, then closes the Flagsmith client, which flushes its
  event buffer. Without it, buffered exposures and conversions are lost. (The
  refresher is a daemon thread, so a forgotten `close()` does not hang interpreter exit.) `close()` is idempotent and
  thread-safe.

## Tracking conversions

```python
accepted = runtime.track_conversion("user-42", "purchase", value=19.99, metadata={"plan": "pro"})
```

Conversions are joined to exposures by identity, so use the same identifier you pass to
`predict`. The API is generic: pick event names that match the metrics you define in
Flagsmith Experimentation.

- Bad input (blank/over-long identifier, empty/over-128-character event name, a `$` prefix,
  non-finite or unsupported `value`, non-scalar `metadata`) raises `InvalidConversionError`
  or `InvalidIdentityError`.
- Sink failures never reach your request path: they are logged (identity hash, event name,
  error type only), counted, and the call returns `False`. So does tracking after `close()`
  or when `MLFLOW_FLAGSMITH_ENABLE_EVENTS=false` (one warning at startup).
- `runtime.stats` returns frozen counters (`accepted`, `failed`, `dropped`, refresh counts).
- Flagsmith stores `value` as text and reads it as a number for `sum`/`mean` metrics, so
  the Flagsmith adapter sends a `bool` value as `1`/`0` (otherwise `True` would aggregate as 0).

## Configuration

All settings are environment variables prefixed `MLFLOW_FLAGSMITH_`.

| Variable | Default | Meaning |
| --- | --- | --- |
| `FLAGSMITH_ENVIRONMENT_KEY` | required | Flagsmith server-side environment key. |
| `MODEL_NAME` / `FLAG_KEY` | required | Registered model and routing flag. |
| `ALIASES` / `DEFAULT_ALIAS` | required / `champion` | Routable aliases (JSON list or comma-separated) and the fallback. |
| `FLAGSMITH_API_URL` / `EVENTS_API_URL` | SDK defaults | Self-hosted API and events endpoints. |
| `ENABLE_EVENTS` | `true` | Record exposures and conversions. |
| `ENABLE_LOCAL_EVALUATION` | `true` | Evaluate flags locally. |
| `ENVIRONMENT_REFRESH_INTERVAL_SECONDS` | `60` | Flagsmith environment poll interval. |
| `ALIAS_REFRESH_INTERVAL_SECONDS` | `30` | How often registry aliases are re-resolved. |
| `SHUTDOWN_TIMEOUT_SECONDS` | `10` | Bound on joining the refresher and flushing events at `close()`. |
| `EVENTS_MAX_BUFFER_ITEMS` | `1000` | SDK event buffer size (oldest dropped when full). |
| `EVENTS_FLUSH_INTERVAL_SECONDS` | `10` | SDK event batch interval. |
| `MLFLOW_TRACKING_URI` | MLflow default | Becomes the process-wide MLflow tracking URI. |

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
