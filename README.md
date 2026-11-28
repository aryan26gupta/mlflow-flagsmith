# mlflow-flagsmith

An MLflow plugin that routes inference requests between MLflow Model Registry aliases
(e.g. `@champion`, `@challenger`) using Flagsmith multivariate flags with sticky
per-identity bucketing, and records exposures and outcomes for experimentation.

**Status:** pre-alpha. Routing, exposures, conversion tracking, the runtime lifecycle and an HTTP serving API are implemented.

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

## Syncing aliases to Flagsmith

The `mlflow-flagsmith` CLI keeps the Flagsmith multivariate flag in step with your MLflow registry aliases, manages
the experiment on that flag, and checks the setup. **Every mutating command is a dry run by default**: it prints the
plan and changes nothing until you add `--apply`.

```sh
export MLFLOW_FLAGSMITH_ADMIN_API_URL=http://localhost:8000/api/v1/
export MLFLOW_FLAGSMITH_ADMIN_API_KEY=...        # organisation master API key
export MLFLOW_FLAGSMITH_ENVIRONMENT_KEY=...      # Flagsmith environment key
export MLFLOW_FLAGSMITH_PROJECT_ID=1
export MLFLOW_FLAGSMITH_MODEL_NAME=sentiment-classifier
export MLFLOW_FLAGSMITH_FLAG_KEY=sentiment-routing
export MLFLOW_FLAGSMITH_MLFLOW_TRACKING_URI=sqlite:///mlflow.db

mlflow-flagsmith warehouse ensure --apply          # Flagsmith database mode, verified `connected`
mlflow-flagsmith sync --weights challenger=20      # plan; add --apply to execute
mlflow-flagsmith experiment create --metric-event thumbs_up --apply
mlflow-flagsmith experiment start --apply
mlflow-flagsmith experiment status
mlflow-flagsmith experiment complete --decision control --apply
mlflow-flagsmith doctor                            # read-only checks
```

- **`sync`** creates the feature (control value = default alias), one variant per registry alias (key = value =
  alias) and sets the weights. `--weights challenger=20,social=10` sets percentages; the control alias gets the
  remainder and aliases you omit keep their current allocation. An alias that exists in Flagsmith but not in the
  registry is reported and only deleted with `--prune`. `--enable` turns the flag on.
- **Refusals (exit 2, nothing changed).** `sync` never converts or rewrites an existing flag. It blocks when the
  feature exists but is not `MULTIVARIATE`, or when its control value in the environment is not the default
  alias. To fix: delete and recreate the feature (`sync` recreates it as multivariate), or set the control value
  to the default alias in Flagsmith by hand, then re-run.
- **Experiments**: `sync` refuses (exit 2) to change weights while an experiment on the flag is running or paused,
  because Flagsmith will not stop you and doing so invalidates the results.
- **Experiment side effects (Flagsmith behaviour, observed on 2.295.2).** Creating an experiment resets every
  variant's *environment-default* allocation to 0%: identities outside the experiment cohort are served control,
  and the router records no exposure for them because they are not in the experiment. `experiment complete`
  rewrites the environment default according to the rollout decision (`control`, `variant` or `disable`).
- **`doctor` checks the server too**: it reads `<host>/version/` and fails if Experimentation is disabled, and only
  warns for versions below 2.291.0, versions other than 2.295.x (the only series verified) or an unreachable
  `/version/` (for example on SaaS). `experiment create` and `warehouse ensure` refuse when Experimentation is
  reported disabled.
- **`--output json`** gives machine-readable output. **Exit codes**: `0` nothing to do or applied, `1` error or failed
  checks, `2` blocked, `3` a dry run found changes to apply.
- **Credentials** come from the environment only (`MLFLOW_FLAGSMITH_ADMIN_API_KEY`, optional
  `MLFLOW_FLAGSMITH_ADMIN_USER_TOKEN` with `--auth token`); they are never accepted as flags or logged.

> **Warehouse mode matters.** Use the *Flagsmith database* mode (`postgres` with
> `{"source": "flagsmith_database"}`). The `flagsmith` (managed ClickHouse) type makes a self-hosted server's events
> endpoint return 404, so exposures and conversions are **silently dropped**. `warehouse ensure` and `doctor` detect
> and fix this, and `doctor` also checks that `EVENTS_API_URL` ends in `/api/` rather than `/api/v1/`.

Admin settings (prefix `MLFLOW_FLAGSMITH_`): `ADMIN_API_URL`, `ADMIN_API_KEY`, `ADMIN_USER_TOKEN`, `ENVIRONMENT_KEY`,
`PROJECT_ID`, `ADMIN_TIMEOUT_SECONDS` (default `10`), plus `MODEL_NAME`, `FLAG_KEY`, `DEFAULT_ALIAS`, `ALIASES`,
`MLFLOW_TRACKING_URI` and `EVENTS_API_URL` as above. Every setting can also be given as a flag except credentials.
Endpoint details: [docs/flagsmith-admin-api.md](docs/flagsmith-admin-api.md).

## Serving

`mlflow-flagsmith serve` loads `RouterSettings` and `ServeSettings` from `MLFLOW_FLAGSMITH_*`, builds one `RouterRuntime`, and serves it with a single uvicorn worker.

```sh
export MLFLOW_FLAGSMITH_FLAGSMITH_ENVIRONMENT_KEY=ser....   # server-side SDK key
export MLFLOW_FLAGSMITH_MODEL_NAME=sentiment-classifier
export MLFLOW_FLAGSMITH_FLAG_KEY=sentiment-routing
export MLFLOW_FLAGSMITH_ALIASES=champion,challenger,social
export MLFLOW_FLAGSMITH_MLFLOW_TRACKING_URI=sqlite:///mlflow.db

mlflow-flagsmith serve --host 127.0.0.1 --port 8080
```

Install the server extra first: `pip install 'mlflow-flagsmith[serve]'` (or `make install-all`). The rest of the package imports without it.

| Variable | Default | Meaning |
| --- | --- | --- |
| `HOST` / `PORT` | `127.0.0.1` / `8080` | Bind address. Also `--host` / `--port`. |
| `MAX_IN_FLIGHT` | `32` | Predictions allowed at once. The next request is **503** with `Retry-After` (`RETRY_AFTER_SECONDS`, default `1`). Nothing is queued. |
| `MAX_BODY_BYTES` | `1048576` | Raw body cap. Larger requests are **413**. |
| `MAX_INPUTS` | `64` | Max rows in `inputs` (a list, or the longest list column of a dataframe-like dict). |
| `LOG_LEVEL` | `info` | `debug`, `info`, `warning`, `error`, `critical`. |

Router settings (`FLAGSMITH_ENVIRONMENT_KEY`, `MODEL_NAME`, `FLAG_KEY`, `ALIASES`, `SHUTDOWN_TIMEOUT_SECONDS`, …) are the same ones documented above.

### Endpoints

Probes and metrics are unversioned. Inference is under `/v1`.

```sh
curl -sS -D- -X POST localhost:8080/v1/predict \
  -H 'content-type: application/json' \
  -H 'X-Request-ID: demo-1' \
  -d '{"identifier":"user-42","inputs":["I love this"],"traits":{"plan":"pro"}}'

curl -sS -X POST localhost:8080/v1/feedback \
  -H 'content-type: application/json' \
  -d '{"identifier":"user-42","event":"thumbs_up","value":1}'

curl -sS localhost:8080/healthz
curl -sS localhost:8080/readyz
curl -sS localhost:8080/metrics
```

`X-Request-ID` is accepted when it is 1–128 characters of `[A-Za-z0-9._-]` and otherwise replaced with a UUID4. It is returned on every response and bound onto the request's logs. Access logs record method, route template, status, duration and request id; predict lines also record alias, source, fallback reason and an identity hash. Identifiers, inputs and traits are not logged.

| Status | When |
| --- | --- |
| 200 | `POST /v1/predict` succeeded. `GET /healthz` (the process can answer, including while it is draining). `GET /readyz` when the runtime is ready and the process is not shutting down. |
| 202 | `POST /v1/feedback` was valid and was processed. Body is `{"accepted": true}` when the recorder took the event, and `{"accepted": false}` when it did not: events are disabled, the runtime is already closed, or the sink failed and was isolated. A 5xx here would invite retries that cannot succeed for a disabled or closed tracker; sink failures are already counted. Read `accepted` if you need a delivery signal. |
| 413 | Body larger than `MAX_BODY_BYTES`. |
| 422 | Bad JSON, a failed schema check, an invalid identifier, an invalid conversion, or too many input rows. Error bodies do not echo the identifier, the inputs or the traits. |
| 503 | Runtime not ready, shutting down (`/readyz` and `/v1/predict`), or at capacity (`Retry-After` is set). |
| 500 | The model raised, or its output could not be turned into JSON. The model-failure body names the alias and model version only. Serialization failures are a fixed message. Stack traces and exception text are not returned. |

Pandas `DataFrame` values are returned as records, `Series` and NumPy arrays as lists, and NumPy scalars as Python numbers or bools.

### Metrics

Names are prefixed `mlflow_flagsmith_` and scraped from a registry private to the app (not the process-global one):

- `predictions_total{alias,source,fallback_reason}` — completed, serialized predictions. `fallback_reason="none"` when there was no fallback.
- `prediction_latency_seconds{alias}` — histogram of the router-reported latency.
- `prediction_errors_total{alias}` — the model raised, or the output was not JSON-serialisable.
- `exposures_recorded_total{alias}` — the exposure recorder accepted the event.
- `requests_rejected_total{reason}` — `overload` or `too_large`.
- `feedback_total{result}` — `accepted`, `not_accepted`, or `invalid`.
- `conversions_accepted_total`, `conversions_failed_total`, `conversions_dropped_total`, `refresh_successes_total`, `refresh_failures_total` — read from `runtime.stats` at scrape time, so scrapes do not double-count. They move only when the runtime's own counters move.
- `ready` — 1 when the process should receive traffic, else 0.

`alias` is one of the configured aliases, or `other`.

### Graceful shutdown

This process does not install signal handlers. Uvicorn owns `SIGTERM` and `SIGINT`:

1. Uvicorn stops accepting connections.
2. It waits for in-flight requests, up to `timeout_graceful_shutdown`. The CLI sets that to `SHUTDOWN_TIMEOUT_SECONDS` rounded up, plus one second, because `runtime.close()` may use a 0.5s floor for the Flagsmith flush after the refresher has spent the budget. Uvicorn's timeout is a whole number of seconds.
3. Uvicorn then runs the app lifespan, which marks `/readyz` failed and calls `runtime.close()` **once**.
4. `close` refuses new conversions, joins the alias refresher, and flushes buffered exposures and conversions.

`/healthz` stays 200 through that drain. A liveness probe that went false here would `SIGKILL` the process before the flush finished. Point readiness probes at `/readyz` and liveness probes at `/healthz`.

`SIGKILL` skips `close`, and anything still buffered at Flagsmith is dropped.

### Scaling

`serve` always starts **one worker**. Each OS process has its own runtime, its own Flagsmith client and its own refresher thread. Do not raise uvicorn's `--workers`: pass an app object and you cannot, and even via an import string that would be several independent routers. Scale by running more processes or containers, each with `mlflow-flagsmith serve`.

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
