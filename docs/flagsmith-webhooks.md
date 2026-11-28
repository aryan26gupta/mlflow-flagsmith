# Flagsmith webhooks (verified on 2.295.2)

Verified by reading the Flagsmith **2.295.2** image (`docker.flagsmith.com/flagsmith/flagsmith:2.295.2`, compose project `flagsmith-local`) and by calling the Admin API. Paths below are inside the image under `/app` unless noted. Other versions may differ.

## Which webhooks exist

| Scope | Model | Admin API | Events it receives |
| --- | --- | --- | --- |
| Environment | `environments/models.py` `Webhook` | `GET/POST /api/v1/environments/{api_key}/webhooks/` and `PUT/DELETE .../{id}/` (`environments/views.py` `WebhookViewSet`, serializer fields `id`, `url`, `enabled`, `secret`) | `FLAG_UPDATED`, `FLAG_DELETED`, and on versioned environments `NEW_VERSION_PUBLISHED` |
| Organisation | `organisations/models.py` `OrganisationWebhook` | `GET/POST /api/v1/organisations/{id}/webhooks/` | The same flag events, plus `AUDIT_LOG_CREATED` for every audit log |

`mlflow-flagsmith` registers an **environment** webhook. That is the delivery that carries the multivariate allocations. Organisation audit-log webhooks do not include the split; they are parsed and ignored (`reason=audit_log`).

Both kinds are invoked from `webhooks/webhooks.py` (`call_environment_webhooks`, `call_organisation_webhooks`). A master API key can create environment webhooks. The URL must be `http` or `https` and must not resolve to a private, loopback, link-local, or reserved address (`core/validators.py` `validate_no_internal_address`, `core/network.py` `is_internal_address`). `SSRF_ALLOWED_HOSTS` defaults to empty (`app/settings/common.py`).

## Event types

`WebhookEventType` in `webhooks/webhooks.py`:

| Event | When | `data` shape |
| --- | --- | --- |
| `FLAG_UPDATED` | A feature state goes live (`audit/signals/__init__.py` `trigger_feature_state_change_webhooks` → `features/tasks.py`) | `changed_by`, `timestamp`, `new_state`, optional `previous_state` |
| `FLAG_DELETED` | A feature state is deleted (`features/tasks.py`; `new_state` is `null`, `previous_state` is the deleted state) | same keys |
| `AUDIT_LOG_CREATED` | Any `AuditLog` row, organisation webhooks only (`audit/signals/__init__.py` `call_webhooks`) | the audit-log serializer: `id`, `created_date`, `log`, `author` (includes email), `environment`, `project`, `related_object_type`, `related_object_id` |
| `NEW_VERSION_PUBLISHED` | A versioned environment publishes (`features/versioning/tasks.py`). Not sent to organisation webhooks | `uuid`, `feature` (`id`, `name`), `published_by` (includes email), `feature_states` |

`webhooks/serializers.py` `WebhookSerializer` only *lists* `FLAG_UPDATED` and `AUDIT_LOG_CREATED` as choices, but `_call_webhooks` calls `is_valid(raise_exception=False)` and then posts `serializer.data`. On a validation failure DRF falls back to the initial payload, so `FLAG_DELETED` and `NEW_VERSION_PUBLISHED` are still delivered.

The outer body is always `{"event_type": "...", "data": { ... }}`.

### `new_state` / `previous_state`

Built by `Webhook.generate_webhook_feature_state_data` in `environments/models.py`:

- `feature`: `id`, `name`, `created_date`, `default_enabled`, `description`, `initial_value`, `type`, `project` (`id`, `name`)
- `environment`: `id`, `name` (not the client API key)
- `enabled`
- `feature_state_value`: the control value (the default alias, for a flag this library synced)
- `multivariate_feature_state_values[]`: `id`, `percentage_allocation`, `multivariate_feature_option` (`id`, `value`). The option **key is not included**; `value` is the alias because sync sets key and value to the same string
- `identity`, `identity_identifier`: set for an identity override, otherwise `null`
- `feature_segment`: set for a segment override (the experiment rollout lives here), otherwise `null`

`changed_by` is the history user's **email**, or the master API key's **name**, or `""` (`features/tasks.py`, `webhooks/mappers.py` `user_or_key_to_changed_by`). `timestamp` is `history_date` formatted with `webhooks/constants.py` `WEBHOOK_DATETIME_FORMAT` (`%Y-%m-%dT%H:%M:%S.%fZ`).

### Where `data.timestamp` comes from

`features/tasks.py` `trigger_feature_state_change_webhooks` sets it from the environment `FeatureState` history row:

```text
history_instance = instance.history.first()
timestamp = history_instance.history_date  # formatted as above
```

`instance` is the environment feature state, not a `MultivariateFeatureStateValue`. Variant percentages live on those child rows and have their own history, so a **weight-only** change (a variant percentage edit, or experiment create/start resetting the default weights to 0%) does **not** advance `data.timestamp`. Several deliveries then share one timestamp. The task processor also delays the trigger by about a second and reads the feature state when the task runs, so intermediate states are queued out of order and can arrive after the final one.

Creating a feature also emits `FLAG_UPDATED`. `previous_state` is absent and `data.timestamp` is about `feature.created_date`. That delivery is the baseline: it is applied, and it must not overwrite a newer watermark.

Ordering therefore does not break timestamp ties by arrival. The registered model stores one watermark per flag, `flagsmith.last_change_at.<environment_id>.<feature_id>` (names stand in only when an id is missing). `flagsmith.last_change_at` remains the time of the last apply and is not consulted for ordering. The experiment watermark is keyed the same way (`flagsmith.experiment.last_change_at.<environment_id>.<feature_id>`).

| Comparison with the keyed watermark | Result |
| --- | --- |
| Incoming timestamp is older | `stale` (200, no writes) |
| Incoming timestamp is newer, or no watermark is stored | Apply the payload, then advance the watermark |
| Timestamps are equal | Do not trust the body. Re-read the current environment-default state (enabled, control value, multivariate percentages) from the Admin API and apply it when it differs from the tags already stored; if it is the same, `duplicate`. Option values are parsed with `parse_flag_value`, the same path as payload values. With no admin lookup configured the delivery is `ignored` (`reason=equal_timestamp_no_lookup`). A lookup failure is 500 so Flagsmith retries. |
| Same `change_id` | `duplicate`, before the timestamp comparison. An identical retry does not re-read. |

`FLAG_DELETED` uses the keyed watermark too. On an equal timestamp it still applies the deleted state from the payload (every alias at 0%, `enabled=false`) rather than re-reading. An active-experiment lookup still runs for a delivery that is applied, including an equal-timestamp re-read, so `flagsmith.experiment.*` stays on the live cohort.

## Signature

`core/constants.py`: header `X-Flagsmith-Signature`.

`core/signing.py` `sign_payload`: HMAC-SHA256 hex digest (lowercase) of the exact JSON body. The body is `json.dumps(data, sort_keys=True, cls=DjangoJSONEncoder)` (`webhooks/webhooks.py`). Verify the raw request bytes; do not re-serialise. If `secret` is blank, the header is omitted.

## Retries

`app/settings/common.py`: `WEBHOOK_BACKOFF_RETRIES` defaults to **3**, `WEBHOOK_BACKOFF_BASE` defaults to **2**. `RETRY_WEBHOOKS` is true when `TASK_RUN_METHOD` is `TASK_PROCESSOR`, which this compose file sets.

`call_webhook_with_failure_mail_after_retries` POSTs with a 10 second timeout and `allow_redirects=False`. Any non-2xx response or connection error is retried. The next attempt is delayed by `base ** try_count` seconds (2s, then 4s) and runs in the task processor. After the last failure an email is sent to the organisation's `webhook_notification_email`. A 2xx is success and is not retried. The receiver therefore answers 2xx for accepted, ignored, and stale deliveries, and 5xx only when MLflow could not be updated.

## Experiment lifecycle

There is no experiment-specific webhook event. Experiment writes show up only when they change a feature state (flag webhooks) or write an audit log (organisation webhooks).

From `experimentation/services.py`:

- **Create** (`apply_experiment_rollout`): the rollout segment is named `experiment-{id}-rollout` (`_create_rollout_segment`: `is_system_segment=True`, `managed_by=experiment`). Its first rule is a `PERCENTAGE_SPLIT` on `$.identity.key` whose value is the enrolled percentage (`_rollout_segment_rules`). That percentage is **not** in the webhook. It is on `GET /api/v1/environments/{key}/experiments/{id}/` as `experiment_rollout.rollout_percentage` (`ExperimentDetailSerializer` → `get_experiment_rollout`). The same object carries the cohort weights (`multivariate_feature_state_values`, option id + percentage) and the control `feature_state_value`. The list endpoint omits `experiment_rollout`.
- The first rollout also calls `_reset_default_allocations_to_control`, which writes the environment-default feature state with every variant weight at 0 (control gets the remainder, 100%). That write is the `FLAG_UPDATED` the environment webhook actually receives.
- **Start** (`enable_experiment_rollout` after the status change): returns immediately when the rollout was created already enabled, which is what `mlflow-flagsmith experiment create` does (`enabled: true`). Start then emits no flag webhook. It does set `started_at` and status `running`, which a later lookup sees.
- **Complete** (`_apply_rollout_decision`): `update_flag` sets the environment default to the decision and `_delete_experiment_rollout_override` deletes the segment override. The default rewrite is a `FLAG_UPDATED`. The delete is an audit log whose `related_object_type` is `FEATURE` (`Flag state deleted ... segment 'experiment-{id}-rollout'`). `send_feature_flag_went_live_signal` only listens for `FEATURE_STATE`, and the flag-webhook task skips a feature state that no longer exists, so **no `FLAG_DELETED` is delivered** for the rollout segment.

Confirmed against a throwaway organisation (CLI `sync`, `experiment create --weights challenger=50 --rollout-percentage 40`, `experiment start`, `experiment complete --decision variant --variant social`). The queued environment-webhook bodies for the flag were environment-default states only: variants at 0% after create, then `social` at 100% after complete. No task row contained `experiment-14-rollout` or `FLAG_DELETED`. The detail endpoint at start time returned `status=running`, `rollout_percentage=40`, and the cohort weights.

If a future payload does include `feature_segment`, the shape from `generate_webhook_feature_state_data` is `{segment: {id, name, description}, priority}`. `priority` is override order, not the enrolled percentage. This receiver treats `segment.name` matching `experiment-{id}-rollout` as the cohort and still reads status and `rollout_percentage` from the admin API. Any other segment, and every identity override, is ignored (`not_environment_default`).

The environment-default tags stay the outside-cohort split (100% control while the experiment runs; the rollout decision after complete). The cohort is stored under `flagsmith.experiment.*`. See the README [Audit webhook](../README.md#audit-webhook) section. A lookup failure answers 500 so Flagsmith retries, and the default tags are not advanced until the lookup succeeds.

Versioned environments (not the default here) also emit one `FLAG_UPDATED` per changed feature state in the same shape, then a `NEW_VERSION_PUBLISHED` summary. The summary is ignored (`summary_event`); the per-state `FLAG_UPDATED` is applied.

## Container to host

From inside the `flagsmith` container, `host.docker.internal` resolves to `192.168.65.254` (and an IPv6 ULA) and `is_internal_address` returns true. `POST /api/v1/environments/{key}/webhooks/` therefore rejects `http://host.docker.internal:<port>/...` with HTTP 400 (`URLs must not target internal or private network addresses`). A direct HTTP GET from the container to a server bound on the host **does** succeed, so the blocker is the SSRF check, not Docker networking. An unresolvable hostname such as `mlflow-flagsmith.invalid` passes the check (unresolvable hosts are not treated as internal) but the task processor then cannot connect.

Phase 6's compose file has to set `SSRF_ALLOWED_HOSTS` (see `app/settings/common.py`; it defaults to empty) to the host name the webhook will use, or the webhook URL has to be a public address. Until then a container cannot be configured to deliver to the host.

The integration test registers that rejection, points a webhook at `http://mlflow-flagsmith.invalid/...` so Flagsmith still builds a real `FLAG_UPDATED` body, reads the bodies queued after each admin action out of `task_processor_task`, and posts them to an in-process receiver that has the admin-backed lookups. Tags are then compared to the live environment default, and an older payload is replayed to show it does not move them. See `tests/integration/test_webhook_audit.py`.

## Tags this library writes

Prefix `flagsmith.` on the model version the alias currently points at, and a summary on the registered model. See the README [Audit webhook](../README.md#audit-webhook) section for the tag names, how ordering behaves, the actor hash, and what happens to a version that loses its alias.
