# Flagsmith Admin API: what `mlflow-flagsmith` relies on

Verified against a self-hosted Flagsmith **2.295.2** (Experimentation enabled) at
`http://localhost:8000/api/v1/`, by calling it and by reading its source. Other versions may differ; run
`mlflow-flagsmith doctor` to check a server. All paths are relative to the Admin API base (`.../api/v1`).

## Authentication

| Scheme | Header | Used for |
| --- | --- | --- |
| Organisation master API key (primary) | `Authorization: Api-Key <key>` | Every command. |
| User token (fallback) | `Authorization: Token <token>` | Same endpoints; select with `--auth token`. |

The master key is accepted by **every** endpoint below, including experiment create/start/complete/results, so the
user-token fallback is not required on this version. It exists for Flagsmith versions or deployments where an
endpoint rejects the master key. Credentials are read from the environment only (never flags) and are redacted
from errors and logs.

## Endpoints

| Purpose | Method and path | Notes |
| --- | --- | --- |
| Version and capabilities | `GET <host>/version/` (host root, **not** under `/api/v1`) | Unauthenticated JSON: `image_tag`, `experimentation_enabled`, `is_saas`, `package_versions`. |
| Environment | `GET /environments/{env_key}/` | Returns `id`, `name`, `project`. |
| Features | `GET /projects/{pid}/features/?search=` | Paginated; match the exact `name`. |
| Create feature | `POST /projects/{pid}/features/` | `type: "MULTIVARIATE"`, `initial_value` = control value. |
| MV options | `POST/PUT/DELETE /projects/{pid}/features/{fid}/mv-options/[{id}/]` | Each option has `key`, `string_value`, `type: "unicode"`. |
| Environment state | `GET /environments/{env_key}/featurestates/?feature={fid}` | Holds `enabled`, control value and `multivariate_feature_state_values`. |
| Update state | `PUT /environments/{env_key}/featurestates/{id}/` | Enabled flag and per-environment allocations. |
| Warehouse | `GET/POST /environments/{env_key}/warehouse-connections/`, `PATCH .../{id}/` | `warehouse_type`, `config`, `status`. |
| Test warehouse | `POST .../warehouse-connections/{id}/test-warehouse-connection/` | Status becomes `connected` on success. |
| Metrics | `GET/POST /environments/{env_key}/experiment-metrics/` | Event name plus aggregation. |
| Experiments | `GET/POST /environments/{env_key}/experiments/` | Paginated. |
| Start | `POST .../experiments/{id}/start/` | `created` or `paused` to `running`. |
| Complete | `POST .../experiments/{id}/complete/` | Body carries the rollout decision. |
| Results | `GET .../experiments/{id}/results/` | Fields are null until the server computes them. |

## Behaviour that shapes the implementation

- **PUT, not PATCH, for mv-options and feature states.** `PATCH` on an mv-option returned HTTP 500, and `PATCH` on a
  feature state was accepted but ignored. The client uses `PUT` with the full payload for both. Warehouse
  connections *do* accept `PATCH`.
- **Weights live per environment.** An option's own `default_percentage_allocation` is the project default; the
  per-environment value is the `percentage_allocation` on the matching entry of the feature state's
  `multivariate_feature_state_values` (matched by option id). The control bucket is the remainder (100 minus the sum).
- **Routing contract.** The control value is the default alias (`champion`); every other option has
  `key == string_value == alias`. The engine reports the control bucket as variant `"control"`. An option without a
  key produces a null variant and the exposure event is dropped, so `doctor` fails on keyless options and `sync`
  repairs them.
- **No server-side lock.** Flagsmith does not stop you changing allocations of a flag that has a running experiment,
  which would invalidate the experiment. `sync` therefore blocks client-side (exit code 2) while any experiment on the
  flag is `running` or `paused`.
- **Experiment status machine.** `created` to `running` to `completed`; `paused` can be resumed with `start`.
  Completing with `control` serves the default alias to everyone, `variant` serves the chosen alias to everyone,
  `disable` turns the flag off.
- **Plan limit.** The free plan allows one project per organisation. The integration tests therefore create a
  throwaway organisation per test and delete it afterwards.

## Warehouse mode (events are silently dropped in the wrong mode)

| Mode | `warehouse_type` | `config` | Effect on a self-hosted server |
| --- | --- | --- | --- |
| Flagsmith database (**required**) | `postgres` | `{"source": "flagsmith_database"}` | The SDK events endpoint (`POST /api/v1/events`) exists and stores events. |
| Managed ClickHouse | `flagsmith` | n/a | The self-hosted events endpoint answers **404**; SDK events are dropped without any error. |

`warehouse ensure` and `doctor` share one module (`mlflow_flagsmith.warehouse`) that detects a missing, wrong-type or
wrong-config connection, fixes it (`POST` or `PATCH`) and then calls the test endpoint, which must report `connected`.

The SDK `events_api_url` must be the API base ending in `/api/`, not `/api/v1/`; the SDK appends the `v1/...`
path itself. `doctor` warns when it does not match.

## Environment webhooks

`GET/POST /environments/{env_key}/webhooks/` and `PUT /environments/{env_key}/webhooks/{id}/` with `url`, `enabled`, and `secret`. The URL is rejected when it resolves to a private address. Payload, signature (`X-Flagsmith-Signature`, HMAC-SHA256 of the raw body), and retries are documented in [flagsmith-webhooks.md](flagsmith-webhooks.md).
