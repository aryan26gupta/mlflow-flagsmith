# mlflow-flagsmith

An MLflow plugin that routes inference between Model Registry aliases using a Flagsmith
multivariate flag. The same identity keeps the same alias. Exposures and conversions go
to Flagsmith Experimentation, and flag changes can be written back onto the registered
model as tags. It is pre-alpha: routing, conversion tracking, the HTTP API, and the webhook audit trail are implemented.

- `RouterRuntime` evaluates the flag, serves the model version behind the chosen alias, and flushes events on shutdown.
- The `mlflow-flagsmith` CLI syncs registry aliases onto that flag, manages the experiment, and checks the warehouse.
- `mlflow-flagsmith serve` exposes prediction, feedback, probes, and metrics, and can mount the audit webhook.
- `FlagsmithRunContextProvider` tags new MLflow runs with the routing configuration.

The Admin API contract is [docs/flagsmith-admin-api.md](docs/flagsmith-admin-api.md). Webhook payloads, signature, retries, and timestamp ordering are [docs/flagsmith-webhooks.md](docs/flagsmith-webhooks.md).

## Installation

```sh
pip install mlflow-flagsmith
pip install 'mlflow-flagsmith[serve]'   # fastapi, uvicorn, prometheus-client
pip install 'mlflow-flagsmith[demo]'    # mlflow, transformers, torch, datasets, httpx
```

`sync`, `experiment`, `warehouse`, `doctor`, and `webhook` import without the `serve` extra.
With [uv](https://docs.astral.sh/uv/), `make install` syncs the dev group and `make install-all` installs every extra.

## Configuration

Every setting is an environment variable prefixed `MLFLOW_FLAGSMITH_`.
`FLAGSMITH_ENVIRONMENT_KEY` is the server-side SDK key (`ser.…`) used to evaluate flags.
`ENVIRONMENT_KEY` is the client-side environment key used in Admin API URLs. They are different secrets.
On admin commands, flags such as `--model-name` override the matching variable. Credentials are environment-only.

| Variable | Default | Role |
| --- | --- | --- |
| `FLAGSMITH_ENVIRONMENT_KEY` | required for the router | Server-side SDK key. |
| `MODEL_NAME`, `FLAG_KEY` | required for the router, `sync`, and `experiment` | Registered model and Flagsmith feature name. `doctor` skips registry aliases when `MODEL_NAME` is unset, and skips the feature check when `FLAG_KEY` or `PROJECT_ID` is unset. |
| `ALIASES` | required for the router | JSON list or comma-separated aliases. When unset, `sync` includes every registry alias. `DEFAULT_ALIAS` must be in the list when the list is set. |
| `DEFAULT_ALIAS` | `champion` | Fallback alias and the flag's control value. |
| `MLFLOW_TRACKING_URI` | unset | When set, the runtime makes it process-wide. |
| `ENABLE_EVENTS` | `true` | Record exposures and conversions. |
| `ADMIN_API_URL`, `ADMIN_API_KEY` | required for admin commands | Admin API base (for example `http://localhost:8000/api/v1/`) and organisation master API key. |
| `ADMIN_USER_TOKEN` | unset | User token. Select it with `--auth token`. |
| `ENVIRONMENT_KEY` | required for admin commands | Client-side environment key used in Admin API URLs. |
| `PROJECT_ID` | required for `sync` and `experiment` | Numeric project id. |
| `WEBHOOK_SECRET` | unset | HMAC secret. `serve` mounts the receiver when this is set or `ALLOW_UNSIGNED=true`. |
| `WEBHOOK_PATH` | `/webhooks/flagsmith` | Path mounted on `serve`. |
| `ALLOW_UNSIGNED` | `false` | Accept deliveries with no signature. A configured secret still rejects a bad signature. |
| `ENVIRONMENT` | unset | Apply only this environment name or numeric id. |
| `ENVIRONMENT_NAME` | unset | Name the run context provider may tag. |
| `AUDIT_RECORD_ACTOR_RAW` | `false` | Store the raw operator identity in `flagsmith.changed_by`. |
| `CONTEXT_FETCH_SPLIT` | `false` | Also tag runs with the live environment-default split. |
| `HOST`, `PORT`, `LOG_LEVEL` | `127.0.0.1`, `8080`, `info` | Bind address and log level for `serve`. |

Other knobs, with defaults: `FLAGSMITH_API_URL` and `EVENTS_API_URL` (SDK defaults), `ENABLE_LOCAL_EVALUATION` (`true`), `ENVIRONMENT_REFRESH_INTERVAL_SECONDS` (`60`), `ALIAS_REFRESH_INTERVAL_SECONDS` (`30`), `SHUTDOWN_TIMEOUT_SECONDS` (`10`), `EVENTS_MAX_BUFFER_ITEMS` (`1000`), `EVENTS_FLUSH_INTERVAL_SECONDS` (`10`), `ADMIN_TIMEOUT_SECONDS` (`10`), `MAX_BODY_BYTES` (`1048576`), `MAX_IN_FLIGHT` (`32`), `MAX_INPUTS` (`64`), `RETRY_AFTER_SECONDS` (`1`), `CONTEXT_FETCH_TIMEOUT_SECONDS` (`0.5`, maximum `2`).

## Routing

```python
from mlflow_flagsmith import RouterRuntime, RouterSettings

settings = RouterSettings()  # reads MLFLOW_FLAGSMITH_* from the environment
with RouterRuntime.from_settings(settings) as runtime:
    result = runtime.predict("user-42", ["I love this"], traits={"plan": "pro"})
    runtime.track_conversion("user-42", "thumbs_up", value=1)
```

The flag value is an alias (`champion`) or a JSON object (`{"alias": "challenger"}`).
A disabled flag serves `DEFAULT_ALIAS` with `source=flag_disabled` (a kill switch, not a fallback).
Evaluation errors (`evaluation_error`), unparseable values (`invalid_flag_value`), and aliases that are not loaded (`unknown_alias`) serve that default with `source=fallback`.
Exposures are recorded only when `source=flag`. Leaving the `with` block calls `close()`, which flushes buffered events.

## Conversions

```python
accepted = runtime.track_conversion("user-42", "purchase", value=19.99, metadata={"plan": "pro"})
```

Pass the same identifier you passed to `predict`. Invalid input raises. A sink failure, a closed runtime, or `ENABLE_EVENTS=false` returns `False`.

## Sync and experiments

Mutating commands print a plan and change nothing until `--apply`.

```sh
export MLFLOW_FLAGSMITH_ADMIN_API_URL=http://localhost:8000/api/v1/
export MLFLOW_FLAGSMITH_ADMIN_API_KEY=...
export MLFLOW_FLAGSMITH_ENVIRONMENT_KEY=...
export MLFLOW_FLAGSMITH_PROJECT_ID=1
export MLFLOW_FLAGSMITH_MODEL_NAME=sentiment-classifier
export MLFLOW_FLAGSMITH_FLAG_KEY=sentiment-routing
export MLFLOW_FLAGSMITH_MLFLOW_TRACKING_URI=sqlite:///mlflow.db

mlflow-flagsmith warehouse ensure --apply
mlflow-flagsmith sync --weights challenger=20,social=10 --apply
mlflow-flagsmith experiment create --metric-event thumbs_up --apply
mlflow-flagsmith experiment start --apply
mlflow-flagsmith experiment status
mlflow-flagsmith experiment complete --decision control --apply
mlflow-flagsmith doctor
```

`sync` creates a multivariate feature whose control value is the default alias, and one variant per other registry alias (`key` and value both equal the alias). `--weights` sets variant percentages; omitted aliases keep their current allocation, and the default alias gets the remainder (it cannot appear in `--weights`). `--prune` deletes variants missing from the registry. `--enable` turns the flag on. `sync` exits `2` and changes nothing when the feature is not multivariate, when the environment control value is not the default alias, or while an experiment on the flag is `running` or `paused`.

| Exit | Meaning |
| --- | --- |
| `0` | Nothing to do, or the plan was applied. `doctor` also uses `0` when every check passed or only warned. |
| `1` | Error, usage error, or a failed `doctor` check. |
| `2` | Blocked. Nothing changed. |
| `3` | Dry run with pending changes. |

Creating an experiment sets every variant's environment-default weight to 0, so identities outside the cohort get the default alias. `experiment complete --decision` rewrites that default: `control` serves the default alias, `variant` serves `--variant`, and `disable` turns the flag off.

Use Flagsmith database warehouse mode (`postgres`, `{"source": "flagsmith_database"}`). In managed ClickHouse mode a self-hosted server's events endpoint returns 404 and drops exposures and conversions. `warehouse ensure` and `doctor` check this. `doctor` reads `<host>/version/`, fails when Experimentation is disabled, and warns below `2.291.0`, outside `2.295.x`, or when `/version/` cannot be read. Endpoint reference: [docs/flagsmith-admin-api.md](docs/flagsmith-admin-api.md).

## Serving

```sh
export MLFLOW_FLAGSMITH_FLAGSMITH_ENVIRONMENT_KEY=ser....
export MLFLOW_FLAGSMITH_MODEL_NAME=sentiment-classifier
export MLFLOW_FLAGSMITH_FLAG_KEY=sentiment-routing
export MLFLOW_FLAGSMITH_ALIASES=champion,challenger,social
export MLFLOW_FLAGSMITH_MLFLOW_TRACKING_URI=sqlite:///mlflow.db

mlflow-flagsmith serve --host 127.0.0.1 --port 8080
```

Install the `serve` extra first. `serve` runs one runtime and one worker; scale by starting more processes. On SIGTERM it stops accepting, then `close()` flushes events. Further predictions past `MAX_IN_FLIGHT` get 503 and `Retry-After`.

| Request | Result |
| --- | --- |
| `POST /v1/predict` | 200 with `prediction`, `alias`, `model_version`, `source`, `fallback_reason`, and `request_id`. 422 invalid input, 503 not ready or at capacity, 500 model or serialization failure. |
| `POST /v1/feedback` | 202 and `{"accepted": true\|false}`. 422 invalid input. 503 if the runtime never started. |
| `GET /healthz` | 200, including while draining. |
| `GET /readyz` | 200 when ready, otherwise 503. |
| `GET /metrics` | Prometheus text for this process. |
| `POST /webhooks/flagsmith` | See [Audit webhook](#audit-webhook). |

`GET /metrics` names: `mlflow_flagsmith_predictions_total` (`alias`, `source`, `fallback_reason`), `mlflow_flagsmith_prediction_latency_seconds`, `mlflow_flagsmith_prediction_errors_total`, `mlflow_flagsmith_exposures_recorded_total`, `mlflow_flagsmith_requests_rejected_total` (`overload`, `too_large`), `mlflow_flagsmith_feedback_total` (`accepted`, `not_accepted`, `invalid`), `mlflow_flagsmith_conversions_accepted_total`, `mlflow_flagsmith_conversions_failed_total`, `mlflow_flagsmith_conversions_dropped_total`, `mlflow_flagsmith_refresh_successes_total`, `mlflow_flagsmith_refresh_failures_total`, and `mlflow_flagsmith_ready`. An alias outside `ALIASES` is labelled `other`. `fallback_reason` is `none` when the route is not a fallback.

## Audit webhook

```sh
export MLFLOW_FLAGSMITH_WEBHOOK_SECRET="$(openssl rand -hex 32)"
mlflow-flagsmith webhook register \
  --url https://models.example.com/webhooks/flagsmith --apply
```

The secret is read from `WEBHOOK_SECRET` only. `--allow-unsigned` registers an empty secret when that variable is unset. Accepted, ignored, stale, and duplicate deliveries return 200 so Flagsmith does not retry them. A malformed body is 400, a bad `X-Flagsmith-Signature` is 401, a body over `MAX_BODY_BYTES` is 413, and an MLflow or experiment-lookup failure is 500. Payloads and retries: [docs/flagsmith-webhooks.md](docs/flagsmith-webhooks.md).

A repeated `change_id`, or a timestamp older than `flagsmith.last_change_at.<environment_id>.<feature_id>`, writes nothing, and a newer timestamp is applied. An equal timestamp is re-read from the Admin API and written only when the live split differs (ignored when no admin lookup is configured). Cohort tags use `flagsmith.experiment.last_change_at.<environment_id>.<feature_id>` the same way. A missing id in either key falls back to the environment or feature name.

`flagsmith.changed_by` is the first 12 hex characters of the SHA-256 of the operator email or API-key name, unless `AUDIT_RECORD_ACTOR_RAW=true`.

| Tag | Written on | Value |
| --- | --- | --- |
| `flagsmith.flag_key`, `flagsmith.environment`, `flagsmith.enabled`, `flagsmith.last_change_at`, `flagsmith.change_id`, `flagsmith.changed_by`, `flagsmith.source` | model and the version the alias points at | Feature name, environment name or id, `true`/`false`, apply time, change id, actor, `FLAG_UPDATED` or `FLAG_DELETED`. `last_change_at` is not the ordering watermark. |
| `flagsmith.alias`, `flagsmith.allocation_pct` | model version | Aliases on this version, and their percentage. Control is `100` minus the variant total. |
| `flagsmith.alias_removed_at` | model version | Set, with `allocation_pct=0` and an empty `alias`, when this version no longer holds an alias. Other `flagsmith.*` tags stay. |
| `flagsmith.split`, `flagsmith.active_versions` | registered model | JSON alias-to-percentage object, and the versions that currently hold an alias. |
| `flagsmith.last_change_at.<environment_id>.<feature_id>` | registered model | Ordering watermark for that flag. |
| `flagsmith.experiment.allocation_pct` | model version | This version's share of the enrolled cohort. `0` after the experiment ends. |
| `flagsmith.experiment.id`, `.status`, `.split`, `.rollout_pct`, `.last_change_at`, `.change_id`, `.ended_at`, `.active_versions` | registered model, while an experiment is known | Cohort id, status (`created`, `running`, `paused`, `completed`), JSON split, enrolled percentage, last cohort apply time, change id, end time (empty while open), and versions with a non-zero cohort share. |
| `flagsmith.experiment.last_change_at.<environment_id>.<feature_id>` | registered model | Ordering watermark for the cohort tags of that flag. |

## Run context provider

`FlagsmithRunContextProvider` is registered on MLflow's `mlflow.run_context_provider` entry point and runs when a run starts. It tags the run when `FLAG_KEY` and `MODEL_NAME` are set and valid, and adds no tags when those settings are missing or malformed. Tags are `flagsmith.flag_key`, `flagsmith.model_name`, and `flagsmith.default_alias`, plus `flagsmith.aliases` when `ALIASES` is set and `flagsmith.environment_name` when `ENVIRONMENT_NAME` is set or `ENVIRONMENT` is a non-numeric name. `CONTEXT_FETCH_SPLIT=true` also adds `flagsmith.split` and `flagsmith.enabled` from the live environment default. That call needs `ADMIN_API_URL`, `ADMIN_API_KEY`, `ENVIRONMENT_KEY`, and `PROJECT_ID`, and uses `CONTEXT_FETCH_TIMEOUT_SECONDS`. A fetch failure still returns the static tags. Secrets are never tags.

## Demo

The demo is a Docker Compose stack with Flagsmith, MLflow, and this router. It registers a Hugging Face sentiment model as `sentiment-classifier` with aliases `champion`, `challenger`, and `social`, bootstraps the Flagsmith flag and experiment, and sends simulated traffic through the router.

Start it with `make demo`. The walkthrough is in `demo/RUNBOOK.md`.

## Development

Requires [uv](https://docs.astral.sh/uv/). Python 3.12 is pinned; 3.10 and later are supported.

```sh
make install           # uv sync, dev group
make install-all       # also the serve and demo extras
make check             # lint, typecheck, and unit tests
make test-integration  # RUN_INTEGRATION=1 pytest -m integration
```

## License

Apache-2.0. See [LICENSE](LICENSE).
