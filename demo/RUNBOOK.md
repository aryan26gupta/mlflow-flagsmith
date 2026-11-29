# Demo runbook

Local Flagsmith, MLflow, and the `mlflow-flagsmith` router, using the
`sentiment-classifier` aliases `champion`, `challenger`, and `social`.

## Prerequisites

- Docker, with Compose v2.
- `uv` on the host (the Makefile runs the bootstrap, model registration, and simulator through it).
- Disk for the real-model router image. Linux installs `torch` from the PyTorch CPU index, so the image is 4.71 GB (`docker images` reports `mlflow-flagsmith-demo-router` at 4.71GB; `docker image inspect` size is 4706085917 bytes). The rebuild that produced it took 170 seconds (the `uv sync` layer was 51 seconds, exporting and unpacking 116 seconds). The previous CUDA wheel build was 20.6 GB and spent 413 seconds exporting layers. The tiny path does not install torch.
- Laptop path: `make demo-models TINY=1` and `INSTALL_DEMO=0 make demo-up-router`. The tiny models are keyword classifiers. They do not download weights, and the router image does not install torch.

Port 8000 must be free. Another Flagsmith stack on that port has to be stopped first (`docker compose -p <project> stop`, not `down -v`). `make demo-up-router` also needs ports 3000 (Grafana) and 9090 (Prometheus).

## Startup

From the repository root.

Full demo (real models, router image with torch and transformers):

```bash
make demo
```

That runs `demo-up`, `demo-bootstrap`, `demo-models`, `demo-up-router`, then a short offline `demo-simulate`.

The router healthcheck `start_period` is 12 minutes so a cold Hugging Face download can finish before Compose gives up. A successful probe during that window still counts, so the light image does not sit for 12 minutes.

With the CPU image and the Hugging Face cache already warm, bringing the stack up, bootstrapping, starting the router, and simulating took about a minute. The router container became healthy in that window. `make demo-simulate` (40 offline users, seed 0), with `challenger` left at 40% and the social segment still on, was:

```text
alias        requests accuracy   p50_ms   p95_ms   errors
challenger          9    1.000    751.6   3504.1        0
champion           19    1.000    140.6    550.9        0
social             12    1.000    273.3   2284.0        0
```

The router was running `torch` 2.15.0+cpu. Accuracy on the bundled offline samples is still 1.000 for every alias. The latency gap is the part the tiny models do not show: `challenger` (RoBERTa large) is slower than `champion` (DistilBERT). Bootstrap did not reset the 40% weight before this simulate. On a fresh volume the same command serves review traffic on `champion` only, as in moment 2.

The same steps by hand:

```bash
make demo-up
make demo-bootstrap
make demo-models
make demo-up-router
make demo-simulate
```

Tiny models and the light router image (what CI runs):

```bash
cp demo/.env.example demo/.env
make demo-up
make demo-bootstrap
make demo-models TINY=1
INSTALL_DEMO=0 make demo-up-router
make demo-simulate
```

`make demo-up` fills blank infra secrets in `demo/.env`. `make demo-bootstrap` creates the Flagsmith project and writes the API keys into that file. Do not commit `demo/.env`.

## What bootstrap changes on a re-run

The first bootstrap creates the admin user, organisation, project, environment, server-side key, webhook, warehouse, segment, and the routing flag. `sentiment_model` is created enabled, with `challenger` and `social` at 0% so `champion` gets the whole default split. The `social_users` override is created enabled and serves `social` at 100%.

A later `make demo-bootstrap` reuses those named resources. It does not create a second organisation, project, feature, or webhook. Checked after `sync --weights challenger=40 --apply` and a PUT that disabled `sentiment_model`: the second bootstrap printed `reused` for every step, left the flag disabled, left the allocations at challenger 40% and social 0%, and left the segment override enabled at social 100%.

It does not treat the kill switch or a `sync` split as drift. It also does not turn a disabled segment override back on, and it does not force that override back to 100% if you changed it.

The router caches Flagsmith locally and refreshes every 5 seconds. After each flag change below, wait for that refresh before simulating:

```bash
sleep 8
```

## URLs

| What | URL |
| --- | --- |
| Flagsmith UI | http://localhost:8000 |
| MLflow | http://localhost:5001 |
| Router liveness | http://localhost:8080/healthz |
| Router readiness | http://localhost:8080/readyz |
| Router metrics | http://localhost:8080/metrics |
| Grafana dashboard | http://localhost:3000 |
| Prometheus | http://localhost:9090 |

`make demo-up-router` also starts Prometheus and Grafana (same `demo` profile); `make demo-dashboards` prints the links. Grafana opens on the `mlflow-flagsmith router` dashboard with no login: anonymous users are Editors, which is why both ports are bound to 127.0.0.1 only. Prometheus scrapes the router every 5 seconds and the panels use 1-minute rate windows, so a simulate shows up within a scrape and settles over about a minute. Metrics are held in memory; `make demo-down` clears them.

The latency panels estimate p50 and p95 from the router's histogram buckets (5 ms to 10 s, default `prometheus_client` buckets), so they are approximate and differ from the simulator's exact percentiles. The exposures panel stays at 0 unless a Flagsmith experiment is running; plain flag splits do not send exposures.

Sign in to Flagsmith with `FLAGSMITH_ADMIN_EMAIL` and `FLAGSMITH_ADMIN_PASSWORD` from `demo/.env`. On a fresh bootstrap those are `admin@mlflow-flagsmith.demo` and `local-demo-password` unless you set them first. Open project `mlflow-flagsmith-demo`, environment `demo`.

The router reports flag evaluations (`MLFLOW_FLAGSMITH_ENABLE_ANALYTICS=true`), but Flagsmith only rolls them into the `sentiment_model` Usage chart hourly, in closed 15-minute buckets. Run `make demo-usage` to do that now; traffic from the current 15 minutes shows up once that window has closed. The Identities page stays empty because the router evaluates flags locally.

Load the env file before the CLI and curl commands:

```bash
set -a
. ./demo/.env
set +a
```

## 1. A/B test: champion vs challenger

The first bootstrap leaves `challenger` and `social` at 0% on the environment default, so the control value `champion` gets the remainder. A re-run leaves whatever `sync` wrote. Review traffic stays on `champion`. Social traffic is a separate segment (moment 2).

Flagsmith UI: Features → `sentiment_model`. The control value is `champion`. Set the `challenger` variation to 50. `social` stays 0. The control bucket is the remainder (50).

CLI (registry aliases must already exist):

```bash
uv run mlflow-flagsmith sync --weights challenger=50 --apply
sleep 8
uv run python -m demo.simulate --offline-samples --users 40 --concurrency 4 --seed 0
```

`sync` prints `challenger=50% (was 0%), social=0%, control=50% (remainder)`.

With 40 offline users (28 review, 12 social) after this change:

```text
alias        requests accuracy   p50_ms   p95_ms   errors
challenger         12    1.000      3.0     10.7        0
champion           16    1.000      3.7     23.4        0
social             12    1.000      3.4      5.0        0
```

The review users split between `champion` and `challenger`. The 12 `social` requests are the segment, not the A/B split.

On the tiny models every bundled sample is classified correctly, and latency is a few milliseconds for every alias. There is no accuracy or latency gap to compare. The real Hugging Face models are what make those two columns interesting; the alias counts are the signal in tiny mode.

`/metrics` counts the same traffic as `mlflow_flagsmith_predictions_total` with labels `alias`, `source="flag"`, and `fallback_reason="none"`.

Grafana: **Traffic share by alias** shows `challenger` taking about half of the review traffic, and **p50 latency by alias** / **p95 latency by alias** compare it with `champion`.

## 2. Segment targeting

Bootstrap creates segment `social_users`: trait `source` equals `social`, and the segment override serves the `social` alias at 100%. The simulator marks about 30% of users `social` and the rest `review`.

Flagsmith UI: Segments → `social_users`. The rule is `source` EQUAL `social`. The `sentiment_model` override value is `social`.

No extra write is required. Before any weight change, `make demo-simulate` (40 offline users) returns:

```text
alias        requests accuracy   p50_ms   p95_ms   errors
champion           28    1.000      3.5     32.5        0
social             12    1.000      3.2      5.1        0
```

Review users get `champion`. Social users get `social`. Changing the environment percentages in moment 1 does not move the social users; the segment override wins.

Grafana: `social` is its own series in **Requests/sec by alias** and holds about 30% in **Traffic share by alias** whatever the flag weights are.

## 3. Kill switch

The router serves `champion` (its default alias) when `sentiment_model` evaluates as disabled. The segment override is a second feature state. Disabling only the environment default does not turn that override off, so social users keep `social` until the override is disabled too.

Flagsmith UI: Features → `sentiment_model` → turn the feature off. Then open the `social_users` override on that feature and turn the override off as well.

Environment default (fresh bootstrap: feature state id `1`). `PATCH` is not allowed on this server; `PUT` the current allocations with `enabled` false:

```bash
curl -sS -H "Authorization: Api-Key $MLFLOW_FLAGSMITH_ADMIN_API_KEY" \
  "${MLFLOW_FLAGSMITH_ADMIN_API_URL}environments/${MLFLOW_FLAGSMITH_ENVIRONMENT_KEY}/featurestates/1/" \
  -o /tmp/sentiment-model-state.json
uv run python - <<'PY'
import json
from pathlib import Path
row = json.loads(Path("/tmp/sentiment-model-state.json").read_text())
body = {
    "feature": row["feature"],
    "enabled": False,
    "feature_state_value": row["feature_state_value"],
    "multivariate_feature_state_values": [
        {
            "id": item["id"],
            "multivariate_feature_option": item["multivariate_feature_option"],
            "percentage_allocation": item["percentage_allocation"],
        }
        for item in row["multivariate_feature_state_values"]
    ],
}
Path("/tmp/sentiment-model-put.json").write_text(json.dumps(body))
PY
curl -sS -X PUT \
  -H "Authorization: Api-Key $MLFLOW_FLAGSMITH_ADMIN_API_KEY" \
  -H "Content-Type: application/json" \
  --data @/tmp/sentiment-model-put.json \
  "${MLFLOW_FLAGSMITH_ADMIN_API_URL}environments/${MLFLOW_FLAGSMITH_ENVIRONMENT_KEY}/featurestates/1/"
sleep 8
uv run python -m demo.simulate --offline-samples --users 40 --concurrency 4 --seed 0
```

After only that PUT, with `challenger` still at 100% from moment 4:

```text
alias        requests accuracy   p50_ms   p95_ms   errors
champion           28    1.000      3.7     15.8        0
social             12    1.000      3.5      5.8        0
```

Review users fell back to `champion`. Social users still matched the override. The MLflow tag `flagsmith.enabled` becomes `false`. `flagsmith.split` still shows the saved percentages (`challenger` 100 in this run); the webhook records the allocation even when the feature is off. `/metrics` labels those champion requests `source="flag_disabled"`.

Segment override (fresh bootstrap: feature state id `2`, environment id `1`, feature id `1`):

```bash
curl -sS -H "Authorization: Api-Key $MLFLOW_FLAGSMITH_ADMIN_API_KEY" \
  "${MLFLOW_FLAGSMITH_ADMIN_API_URL}features/featurestates/?environment=1&feature=1" \
  -o /tmp/all-states.json
uv run python - <<'PY'
import json
from pathlib import Path
body = json.loads(Path("/tmp/all-states.json").read_text())
rows = body["results"] if isinstance(body, dict) else body
override = next(row for row in rows if row.get("feature_segment"))
payload = {
    "feature": override["feature"],
    "environment": override["environment"],
    "enabled": False,
    "feature_segment": override["feature_segment"],
    "feature_state_value": override["feature_state_value"],
    "multivariate_feature_state_values": override["multivariate_feature_state_values"],
}
Path("/tmp/segment-override-put.json").write_text(json.dumps(payload))
Path("/tmp/segment-id.txt").write_text(str(override["id"]))
PY
curl -sS -X PUT \
  -H "Authorization: Api-Key $MLFLOW_FLAGSMITH_ADMIN_API_KEY" \
  -H "Content-Type: application/json" \
  --data @/tmp/segment-override-put.json \
  "${MLFLOW_FLAGSMITH_ADMIN_API_URL}features/featurestates/$(cat /tmp/segment-id.txt)/"
sleep 8
uv run python -m demo.simulate --offline-samples --users 40 --concurrency 4 --seed 0
```

```text
alias        requests accuracy   p50_ms   p95_ms   errors
champion           40    1.000      3.4     13.1        0
```

There is no CLI subcommand that disables a flag. `sync` only has `--enable`.

Grafana: in **Predictions/sec by routing source** the review traffic moves from `flag` to `flag_disabled`; `flag` drops to 0 once the segment override is off too. **Fallbacks/sec by reason** stays empty, because a disabled flag is not a fallback.

## 4. Ramp challenger from 10% to 100%

Same UI control as moment 1. `social` stays 0, so its current allocation is kept. The control percentage is whatever is left. From the bootstrap weights (or any earlier split), apply each step, wait, and simulate:

```bash
uv run mlflow-flagsmith sync --weights challenger=10 --apply
sleep 8
uv run python -m demo.simulate --offline-samples --users 40 --concurrency 4 --seed 0
```

```text
alias        requests accuracy   p50_ms   p95_ms   errors
challenger          4    1.000      4.1      5.4        0
champion           24    1.000      3.5     14.6        0
social             12    1.000      3.4      5.3        0
```

```bash
uv run mlflow-flagsmith sync --weights challenger=50 --apply
sleep 8
uv run python -m demo.simulate --offline-samples --users 40 --concurrency 4 --seed 0
```

The table is the one in moment 1 (12 challenger, 16 champion, 12 social).

```bash
uv run mlflow-flagsmith sync --weights challenger=100 --apply
sleep 8
uv run python -m demo.simulate --offline-samples --users 40 --concurrency 4 --seed 0
```

```text
alias        requests accuracy   p50_ms   p95_ms   errors
challenger         28    1.000      4.1      8.8        0
social             12    1.000      4.2      5.4        0
```

At 100% the control remainder is 0, so review users all get `challenger`. Social users still get `social` until the segment override is disabled (moment 3).

Grafana: `challenger` steps up in **Traffic share by alias** after each simulate, and `champion` disappears from **Requests/sec by alias** at 100%.

## Audit trail

The router receives Flagsmith webhooks at `http://router.demo:8080/webhooks/flagsmith` and writes `flagsmith.*` tags on the MLflow registered model. The task processor delivers them a few seconds after the admin write.

```bash
uv run python - <<'PY'
from mlflow import MlflowClient
tags = MlflowClient("http://localhost:5001").get_registered_model("sentiment-classifier").tags
for key in sorted(tags):
    if key.startswith("flagsmith."):
        print(f"{key}={tags[key]}")
PY
```

After `sync --weights challenger=100 --apply`, while the flag was still enabled:

```text
flagsmith.active_versions=["2","3","4"]
flagsmith.enabled=true
flagsmith.environment=demo
flagsmith.flag_key=sentiment_model
flagsmith.source=FLAG_UPDATED
flagsmith.split={"challenger":100,"champion":0,"social":0}
```

`flagsmith.change_id`, `flagsmith.changed_by`, and `flagsmith.last_change_at` are also set. `changed_by` is a hash, not the admin email. After the kill-switch PUT, `flagsmith.enabled` is `false` and `flagsmith.split` still holds the last percentages.

Version numbers depend on how many times the models were registered. A first tiny registration is versions 1, 2, and 3. This run also kept an unaliased first attempt, so the aliases were versions 2, 3, and 4.

In the MLflow UI the same tags are on Models → `sentiment-classifier`.

## Teardown

Stop the containers and keep the Postgres, MLflow, and Hugging Face volumes:

```bash
make demo-down
```

Stop the containers and delete those volumes:

```bash
make demo-clean
```

`demo-clean` drops the Flagsmith database and the registered models. The next `make demo-up` creates empty volumes and needs `make demo-bootstrap` and `make demo-models` again.
