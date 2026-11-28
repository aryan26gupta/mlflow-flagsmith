"""Idempotent Flagsmith bootstrap for the local demo stack.

Creates or reuses the admin user, organisation, project, environment, routing flag,
social segment override, remote-config flag, Flagsmith-database warehouse, and the
audit webhook. Re-running prints a created-versus-reused summary and does not
duplicate those resources.

Usage (from the repo root)::

    uv run python -m demo.bootstrap_flagsmith --ensure-secrets-only
    uv run python -m demo.bootstrap_flagsmith --api-url http://localhost:8000/api/v1
"""

from __future__ import annotations

import argparse
import logging
import os
import secrets
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import requests
import structlog
from pydantic import SecretStr

from demo.bootstrap_logic import (
    CONFIG_FLAG,
    CONFIG_VALUE,
    CONTROL_ALIAS,
    ENVIRONMENT_NAME,
    MASTER_KEY_NAME,
    ORG_NAME,
    PROJECT_NAME,
    ROUTING_FLAG,
    SEGMENT_NAME,
    SEGMENT_TRAIT,
    SEGMENT_TRAIT_VALUE,
    SERVER_KEY_NAME,
    VARIANT_ALIASES,
    WEBHOOK_URL,
    BootstrapConflict,
    NamedId,
    ServerKeyView,
    StepResult,
    VariantOption,
    bootstrap_assignments,
    choose_named,
    choose_server_key,
    choose_webhook_secret,
    classify_webhook,
    fill_infra_secrets,
    merge_env,
    named_status,
    normalise_api_url,
    override_is_current,
    parse_env_file,
    plan_variants,
    render_env_file,
    render_summary,
    require_feature_shape,
    resolve_admin_login,
    segment_override_allocations,
    trait_equals_rules,
    variant_summary,
    warehouse_status,
)
from mlflow_flagsmith.adapters.flagsmith_admin import AdminCredential, FlagsmithAdminClient
from mlflow_flagsmith.warehouse import WarehouseExecutor, plan_warehouse, read_assessment
from mlflow_flagsmith.webhook_admin import WebhookRegistrar, plan_register

_TIMEOUT = 30.0


class BootstrapError(Exception):
    """The demo bootstrap could not finish."""


class FlagsmithHttp:
    """Admin API helper for the calls the package client does not cover."""

    def __init__(self, api_url: str, *, secret_values: list[str]) -> None:
        self.api_url = api_url.rstrip("/")
        self._secrets = secret_values
        self._session = requests.Session()

    def close(self) -> None:
        self._session.close()

    def request(
        self,
        method: str,
        path: str,
        *,
        token: str | None = None,
        api_key: str | None = None,
        json: Mapping[str, Any] | None = None,
        params: Mapping[str, Any] | None = None,
        ok: tuple[int, ...] = (200, 201, 204),
    ) -> Any:
        url = path if path.startswith("http") else f"{self.api_url}/{path.lstrip('/')}"
        headers: dict[str, str] = {}
        if token:
            headers["Authorization"] = f"Token {token}"
        elif api_key:
            headers["Authorization"] = f"Api-Key {api_key}"
        try:
            response = self._session.request(
                method, url, headers=headers, json=json, params=params, timeout=_TIMEOUT
            )
        except requests.RequestException as err:
            raise BootstrapError(
                f"{method} {path} failed: {err.__class__.__name__}. "
                "Start Flagsmith with `make demo-up` and pass --api-url."
            ) from err
        if response.status_code not in ok:
            detail = self.redact(response.text[:500])
            raise BootstrapError(
                f"{method} {urlsplit(url).path} -> HTTP {response.status_code}: {detail}"
            )
        if response.status_code == 204 or not response.content:
            return None
        return response.json()

    def request_status(
        self,
        method: str,
        path: str,
        *,
        json: Mapping[str, Any] | None = None,
        ok: tuple[int, ...] = (200, 201, 400),
    ) -> tuple[int, Any]:
        """Like ``request``, but HTTP 400 is returned so signup can treat 'email taken' as reuse."""
        url = f"{self.api_url}/{path.lstrip('/')}"
        try:
            response = self._session.request(method, url, json=json, timeout=_TIMEOUT)
        except requests.RequestException as err:
            raise BootstrapError(
                f"{method} {path} failed: {err.__class__.__name__}. Is Flagsmith up?"
            ) from err
        if response.status_code not in ok:
            detail = self.redact(response.text[:500])
            raise BootstrapError(f"{method} {path} -> HTTP {response.status_code}: {detail}")
        body: Any = response.json() if response.content else None
        return response.status_code, body

    def paginate(
        self,
        path: str,
        *,
        token: str | None = None,
        api_key: str | None = None,
        params: Mapping[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        next_path: str | None = path
        query: Mapping[str, Any] | None = params
        for _ in range(50):
            if next_path is None:
                break
            body = self.request("GET", next_path, token=token, api_key=api_key, params=query)
            query = None
            items.extend(_as_items(body))
            next_url = body.get("next") if isinstance(body, dict) else None
            next_path = str(next_url) if next_url else None
        return items

    def redact(self, text: str) -> str:
        redacted = text
        for secret in self._secrets:
            if secret:
                redacted = redacted.replace(secret, "***")
        return redacted


def main(argv: Sequence[str] | None = None) -> int:
    """Generate infra secrets, or bootstrap Flagsmith and merge ``demo/.env``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--api-url",
        default=os.environ.get("FLAGSMITH_LOCAL_API_URL", "http://localhost:8000/api/v1"),
        help="Flagsmith Admin API base (default: http://localhost:8000/api/v1)",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=Path("demo/.env"),
        help="env file to read and update (default: demo/.env)",
    )
    parser.add_argument(
        "--ensure-secrets-only",
        action="store_true",
        help="write missing infra secrets and admin defaults, then exit",
    )
    args = parser.parse_args(argv)
    structlog.configure(
        wrapper_class=structlog.make_filtering_bound_logger(logging.WARNING),
        logger_factory=structlog.PrintLoggerFactory(sys.stderr),
    )
    try:
        if args.ensure_secrets_only:
            _ensure_secrets(args.env_file)
            return 0
        steps = bootstrap(normalise_api_url(args.api_url), args.env_file)
    except (BootstrapError, BootstrapConflict, ValueError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    print(render_summary(steps))
    return 0


def _ensure_secrets(path: Path) -> None:
    values = fill_infra_secrets(_read_env(path), lambda: secrets.token_hex(32))
    email, password = resolve_admin_login(values, os.environ)
    _write_env(
        path,
        merge_env(
            values,
            {"FLAGSMITH_ADMIN_EMAIL": email, "FLAGSMITH_ADMIN_PASSWORD": password},
        ),
    )


def bootstrap(api_url: str, path: Path) -> tuple[StepResult, ...]:
    """Talk to Flagsmith and merge results into ``path``. Returns the summary steps."""
    values = fill_infra_secrets(_read_env(path), lambda: secrets.token_hex(32))
    email, password = resolve_admin_login(values, os.environ)
    webhook_secret = choose_webhook_secret(
        values.get("MLFLOW_FLAGSMITH_WEBHOOK_SECRET"), secrets.token_hex(32)
    )
    values = merge_env(
        values,
        {
            "FLAGSMITH_ADMIN_EMAIL": email,
            "FLAGSMITH_ADMIN_PASSWORD": password,
            "MLFLOW_FLAGSMITH_WEBHOOK_SECRET": webhook_secret,
        },
    )
    _write_env(path, values)

    http = FlagsmithHttp(api_url, secret_values=[password, webhook_secret])
    steps: list[StepResult] = []
    try:
        token, user_status = _login(http, email, password)
        http._secrets.append(token)
        steps.append(StepResult("admin user", user_status, email))

        org, org_status = _ensure_named(http, token, "organisations/", ORG_NAME, {"name": ORG_NAME})
        steps.append(StepResult("organisation", org_status, ORG_NAME))

        master_key, key_status = _ensure_master_key(http, token, org.id, values)
        http._secrets.append(master_key)
        values = _persist(
            path,
            values,
            {
                "MLFLOW_FLAGSMITH_ADMIN_API_KEY": master_key,
                "MLFLOW_FLAGSMITH_ADMIN_USER_TOKEN": token,
                "FLAGSMITH_LOCAL_ADMIN_TOKEN": token,
            },
        )
        steps.append(StepResult("master api key", key_status, MASTER_KEY_NAME))

        project, project_status = _ensure_project(http, token, org.id)
        steps.append(StepResult("project", project_status, PROJECT_NAME))
        environment, env_status = _ensure_environment(http, token, project.id)
        steps.append(StepResult("environment", env_status, ENVIRONMENT_NAME))
        client_key = str(environment["api_key"])
        environment_id = int(environment["id"])
        server_key, server_status = _ensure_server_key(http, token, client_key)
        http._secrets.extend([client_key, server_key])
        values = _persist(
            path,
            values,
            {
                "MLFLOW_FLAGSMITH_ENVIRONMENT_KEY": client_key,
                "MLFLOW_FLAGSMITH_FLAGSMITH_ENVIRONMENT_KEY": server_key,
                "MLFLOW_FLAGSMITH_PROJECT_ID": str(project.id),
            },
        )
        steps.append(StepResult("server-side environment key", server_status, SERVER_KEY_NAME))

        admin = FlagsmithAdminClient(
            api_url,
            AdminCredential("api-key", SecretStr(master_key)),
            timeout_seconds=_TIMEOUT,
        )
        try:
            steps.extend(
                _ensure_flags_and_hooks(
                    http,
                    token,
                    admin,
                    project_id=project.id,
                    client_key=client_key,
                    environment_id=environment_id,
                    webhook_secret=webhook_secret,
                )
            )
        finally:
            admin.close()

        _persist(
            path,
            values,
            bootstrap_assignments(
                api_url=api_url,
                server_key=server_key,
                client_key=client_key,
                admin_token=token,
                admin_api_key=master_key,
                project_id=project.id,
                webhook_secret=webhook_secret,
                admin_email=email,
                admin_password=password,
            ),
        )
    finally:
        http.close()
    return tuple(steps)


def _ensure_flags_and_hooks(
    http: FlagsmithHttp,
    token: str,
    admin: FlagsmithAdminClient,
    *,
    project_id: int,
    client_key: str,
    environment_id: int,
    webhook_secret: str,
) -> tuple[StepResult, ...]:
    flag_step, option_ids = _ensure_routing_flag(admin, project_id, client_key)
    segment_step = _ensure_segment(
        http,
        token,
        admin,
        project_id=project_id,
        client_key=client_key,
        environment_id=environment_id,
        option_ids=option_ids,
    )
    return (
        flag_step,
        segment_step,
        _ensure_config_flag(http, token, project_id, client_key),
        _ensure_warehouse(admin, client_key),
        _ensure_webhook(admin, client_key, webhook_secret),
    )


def _login(http: FlagsmithHttp, email: str, password: str) -> tuple[str, str]:
    status, body = http.request_status(
        "POST",
        "auth/users/",
        json={
            "email": email,
            "password": password,
            "first_name": "Demo",
            "last_name": "Admin",
            "superuser": True,
        },
    )
    if status == 400 and not _email_taken(body):
        raise BootstrapError(f"could not create admin user: {http.redact(_brief(body))}")
    if status not in (201, 400):
        raise BootstrapError(f"unexpected signup status {status}")
    logged = http.request("POST", "auth/login/", json={"email": email, "password": password})
    if not isinstance(logged, dict) or not logged.get("key"):
        raise BootstrapError("login succeeded but returned no token")
    return str(logged["key"]), "created" if status == 201 else "reused"


def _email_taken(body: Any) -> bool:
    text = _brief(body).lower()
    return "already exists" in text or ("email" in text and "log in" in text)


def _ensure_named(
    http: FlagsmithHttp,
    token: str,
    collection: str,
    name: str,
    payload: Mapping[str, Any],
) -> tuple[NamedId, str]:
    items = [
        NamedId(int(item["id"]), str(item["name"]))
        for item in http.paginate(collection, token=token)
        if item.get("name") is not None and item.get("id") is not None
    ]
    found = choose_named(items, name)
    if found is not None:
        return found, named_status(found)
    created = http.request("POST", collection, token=token, json=payload)
    return NamedId(int(created["id"]), str(created.get("name", name))), "created"


def _ensure_master_key(
    http: FlagsmithHttp, token: str, org_id: int, values: Mapping[str, str]
) -> tuple[str, str]:
    stored = values.get("MLFLOW_FLAGSMITH_ADMIN_API_KEY", "").strip()
    if stored and _master_key_works(http, stored):
        return stored, "reused"
    created = http.request(
        "POST",
        f"organisations/{org_id}/master-api-keys/",
        token=token,
        json={"name": MASTER_KEY_NAME, "is_admin": True},
    )
    key = created.get("key") if isinstance(created, dict) else None
    if not key:
        raise BootstrapError("master api key response did not include key")
    return str(key), "created"


def _master_key_works(http: FlagsmithHttp, key: str) -> bool:
    try:
        http.request("GET", "organisations/", api_key=key)
    except BootstrapError:
        return False
    return True


def _ensure_project(http: FlagsmithHttp, token: str, org_id: int) -> tuple[NamedId, str]:
    items = [
        NamedId(int(item["id"]), str(item["name"]))
        for item in http.paginate("projects/", token=token)
        if int(item.get("organisation") or 0) == org_id
    ]
    found = choose_named(items, PROJECT_NAME)
    if found is not None:
        return found, "reused"
    try:
        created = http.request(
            "POST",
            "projects/",
            token=token,
            json={"name": PROJECT_NAME, "organisation": org_id},
        )
    except BootstrapError as err:
        raise BootstrapError(
            f"{err}. The free plan allows one project per organisation; "
            f"reuse project {PROJECT_NAME!r} or remove the other one."
        ) from err
    return NamedId(int(created["id"]), str(created.get("name", PROJECT_NAME))), "created"


def _ensure_environment(
    http: FlagsmithHttp, token: str, project_id: int
) -> tuple[dict[str, Any], str]:
    items = http.paginate(f"projects/{project_id}/environments/", token=token)
    named = [item for item in items if item.get("name") == ENVIRONMENT_NAME and item.get("api_key")]
    if named:
        return min(named, key=lambda item: int(item["id"])), "reused"
    created = http.request(
        "POST",
        "environments/",
        token=token,
        json={"name": ENVIRONMENT_NAME, "project": project_id},
    )
    if not isinstance(created, dict) or not created.get("api_key"):
        raise BootstrapError("environment response did not include api_key")
    return created, "created"


def _ensure_server_key(http: FlagsmithHttp, token: str, client_key: str) -> tuple[str, str]:
    raw = http.paginate(f"environments/{client_key}/api-keys/", token=token)
    views = [
        ServerKeyView(int(item["id"]), str(item.get("name") or ""), str(item.get("key") or ""))
        for item in raw
        if item.get("id") is not None
    ]
    found = choose_server_key(views, SERVER_KEY_NAME)
    if found is not None:
        return found.key, "reused"
    created = http.request(
        "POST",
        f"environments/{client_key}/api-keys/",
        token=token,
        json={"name": SERVER_KEY_NAME},
    )
    key = created.get("key") if isinstance(created, dict) else None
    if not key:
        raise BootstrapError("server-side environment key response did not include key")
    return str(key), "created"


def _ensure_routing_flag(
    admin: FlagsmithAdminClient, project_id: int, client_key: str
) -> tuple[StepResult, dict[str, int]]:
    feature = admin.find_feature(project_id, ROUTING_FLAG)
    state = None if feature is None else admin.get_environment_state(client_key, feature.id)
    decision = require_feature_shape(
        exists=feature is not None,
        feature_type=None if feature is None else feature.type,
        control_value=None if state is None else state.control_value,
        expected_type="MULTIVARIATE",
        expected_control=CONTROL_ALIAS,
    )
    if decision == "create":
        feature = admin.create_feature(project_id, ROUTING_FLAG, CONTROL_ALIAS)
    if feature is None:
        raise BootstrapError(f"feature {ROUTING_FLAG!r} was not created")
    actions = plan_variants(
        tuple(VariantOption(option.id, option.key, option.value) for option in feature.options),
        VARIANT_ALIASES,
    )
    for action in actions:
        if action.action == "create":
            admin.create_option(project_id, feature.id, action.alias, action.alias)
        elif action.action == "repair" and action.option_id is not None:
            current = next(option for option in feature.options if option.id == action.option_id)
            admin.update_option(project_id, feature.id, current, action.alias, action.alias)
    feature = admin.find_feature(project_id, ROUTING_FLAG)
    state = None if feature is None else admin.get_environment_state(client_key, feature.id)
    if feature is None or state is None:
        raise BootstrapError(f"feature {ROUTING_FLAG!r} has no environment state")
    option_ids = {str(option.key): option.id for option in feature.options if option.key}
    percentages = {option_ids[alias]: 0.0 for alias in VARIANT_ALIASES if alias in option_ids}
    needs_enable = (not state.enabled) or any(item.percentage != 0.0 for item in state.allocations)
    if needs_enable:
        admin.update_environment_state(client_key, state, enabled=True, percentages=percentages)
    status: str = "created" if decision == "create" else variant_summary(actions)
    if decision == "reuse" and needs_enable and status == "reused":
        status = "updated"
    step = StepResult(
        "flag sentiment_model",
        status,  # type: ignore[arg-type]
        f"control {CONTROL_ALIAS}, variants {', '.join(VARIANT_ALIASES)}",
    )
    return step, option_ids


def _ensure_segment(
    http: FlagsmithHttp,
    token: str,
    admin: FlagsmithAdminClient,
    *,
    project_id: int,
    client_key: str,
    environment_id: int,
    option_ids: Mapping[str, int],
) -> StepResult:
    segments = http.paginate(f"projects/{project_id}/segments/", token=token)
    named = [
        NamedId(int(item["id"]), str(item["name"]))
        for item in segments
        if item.get("name") is not None and item.get("id") is not None
    ]
    found = choose_named(named, SEGMENT_NAME)
    if found is None:
        created = http.request(
            "POST",
            f"projects/{project_id}/segments/",
            token=token,
            json={
                "name": SEGMENT_NAME,
                "description": "Identities whose source trait is social",
                "rules": trait_equals_rules(SEGMENT_TRAIT, SEGMENT_TRAIT_VALUE),
            },
        )
        segment_id = int(created["id"])
        segment_status = "created"
    else:
        segment_id = found.id
        segment_status = "reused"
    override_status = _ensure_segment_override(
        http, token, admin, client_key, environment_id, segment_id, option_ids
    )
    status = "created" if segment_status == "created" else override_status
    return StepResult(
        "segment social_users",
        status,  # type: ignore[arg-type]
        f"trait {SEGMENT_TRAIT} == {SEGMENT_TRAIT_VALUE} serves social",
    )


def _ensure_segment_override(
    http: FlagsmithHttp,
    token: str,
    admin: FlagsmithAdminClient,
    client_key: str,
    environment_id: int,
    segment_id: int,
    option_ids: Mapping[str, int],
) -> str:
    feature = admin.find_feature(_project_of(admin, client_key, option_ids), ROUTING_FLAG)
    if feature is None:
        raise BootstrapError(f"feature {ROUTING_FLAG!r} disappeared before the segment override")
    del feature
    links = http.paginate(
        "features/feature-segments/",
        token=token,
        params={"environment": environment_id, "feature": _feature_id(admin, client_key)},
    )
    link = next((item for item in links if int(item.get("segment") or 0) == segment_id), None)
    state = _segment_state(http, token, environment_id, _feature_id(admin, client_key), link)
    allocations = segment_override_allocations(option_ids)
    social_id = option_ids["social"]
    if state is not None and override_is_current(
        enabled=bool(state.get("enabled")),
        control_value=_scalar(state.get("feature_state_value")),
        percentages=_percentages(state),
        social_option_id=social_id,
        value="social",
    ):
        return "reused"
    if state is None:
        feature_id = _feature_id(admin, client_key)
        http.request(
            "POST",
            f"environments/{client_key}/features/{feature_id}/create-segment-override/",
            token=token,
            json={
                "enabled": True,
                "feature_state_value": {"type": "unicode", "string_value": "social"},
                "feature_segment": {"segment": segment_id},
                "multivariate_feature_state_values": [
                    {"multivariate_feature_option": option_id, "percentage_allocation": pct}
                    for option_id, pct in allocations.items()
                ],
            },
        )
        return "created"
    # Segment overrides are not addressable at
    # ``/environments/{key}/featurestates/{id}/`` (Flagsmith 2.295.2 returns 404).
    # ``PUT /features/featurestates/{id}/`` accepts them when the value is the
    # typed object, not a bare string, and ``environment`` is the numeric id.
    segment_link = int(link["id"]) if link is not None else state.get("feature_segment")
    http.request(
        "PUT",
        f"features/featurestates/{int(state['id'])}/",
        token=token,
        json={
            "feature": _feature_id(admin, client_key),
            "environment": environment_id,
            "enabled": True,
            "feature_state_value": {"type": "unicode", "string_value": "social"},
            "feature_segment": segment_link,
            "multivariate_feature_state_values": _mv_payload(state, allocations),
        },
    )
    return "updated"


def _project_of(admin: FlagsmithAdminClient, client_key: str, option_ids: Mapping[str, int]) -> int:
    """Recover the project id from the environment the admin client can already read."""
    del option_ids
    environment = admin.get_environment(client_key)
    return environment.project_id


def _feature_id(admin: FlagsmithAdminClient, client_key: str) -> int:
    project_id = admin.get_environment(client_key).project_id
    feature = admin.find_feature(project_id, ROUTING_FLAG)
    if feature is None:
        raise BootstrapError(f"feature {ROUTING_FLAG!r} was not found")
    return feature.id


def _segment_state(
    http: FlagsmithHttp,
    token: str,
    environment_id: int,
    feature_id: int,
    link: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    """The environment feature-state list omits segment overrides; this one includes them."""
    if link is None:
        return None
    link_id = int(link["id"])
    states = http.paginate(
        "features/featurestates/",
        token=token,
        params={"environment": environment_id, "feature": feature_id},
    )
    for item in states:
        if _link_id(item.get("feature_segment")) == link_id:
            return item
    return None


def _ensure_config_flag(
    http: FlagsmithHttp, token: str, project_id: int, client_key: str
) -> StepResult:
    features = http.paginate(
        f"projects/{project_id}/features/", token=token, params={"search": CONFIG_FLAG}
    )
    feature = next((item for item in features if item.get("name") == CONFIG_FLAG), None)
    if feature is None:
        feature = http.request(
            "POST",
            f"projects/{project_id}/features/",
            token=token,
            json={"name": CONFIG_FLAG, "type": "STANDARD", "initial_value": CONFIG_VALUE},
        )
        status = "created"
    else:
        require_feature_shape(
            exists=True,
            feature_type=str(feature.get("type")),
            control_value=None,
            expected_type="STANDARD",
            expected_control=None,
        )
        status = "reused"
    feature_id = int(feature["id"])
    states = http.paginate(
        f"environments/{client_key}/featurestates/",
        token=token,
        params={"feature": feature_id},
    )
    state = next((item for item in states if _link_id(item.get("feature_segment")) is None), None)
    if state is None:
        raise BootstrapError(f"feature {CONFIG_FLAG!r} has no environment state")
    current = _scalar(state.get("feature_state_value"))
    if (not state.get("enabled")) or current != CONFIG_VALUE:
        http.request(
            "PUT",
            f"environments/{client_key}/featurestates/{int(state['id'])}/",
            token=token,
            json={
                "feature": feature_id,
                "enabled": True,
                "feature_state_value": CONFIG_VALUE,
                "multivariate_feature_state_values": [],
            },
        )
        if status == "reused":
            status = "updated"
    return StepResult("flag confidence_threshold", status, f"remote config {CONFIG_VALUE}")  # type: ignore[arg-type]


def _ensure_warehouse(admin: FlagsmithAdminClient, client_key: str) -> StepResult:
    assessment = read_assessment(admin, client_key)
    status, detail = warehouse_status(assessment.state.value)
    plan = plan_warehouse(assessment)
    if plan.is_blocked:
        raise BootstrapError("; ".join(plan.blockers))
    if plan.changes:
        result = WarehouseExecutor(admin, client_key, assessment.connection).apply(plan)
        if not result.ok:
            raise BootstrapError(result.error or "warehouse ensure failed")
    return StepResult("warehouse", status, detail)


def _ensure_webhook(admin: FlagsmithAdminClient, client_key: str, secret: str) -> StepResult:
    existing = admin.list_environment_webhooks(client_key)
    plan = plan_register(existing, url=WEBHOOK_URL, secret=secret)
    action = None
    if plan.changes:
        change = plan.changes[0]
        action = getattr(change, "action", "update")
        result = WebhookRegistrar(admin, client_key, secret).apply(plan)
        if not result.ok:
            raise BootstrapError(result.error or "webhook register failed")
    return StepResult("audit webhook", classify_webhook(action), WEBHOOK_URL)


def _read_env(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    return parse_env_file(path.read_text(encoding="utf-8"))


def _write_env(path: Path, values: Mapping[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_env_file(values), encoding="utf-8")


def _persist(path: Path, values: Mapping[str, str], updates: Mapping[str, str]) -> dict[str, str]:
    merged = merge_env(values, updates)
    _write_env(path, merged)
    return merged


def _as_items(body: Any) -> list[dict[str, Any]]:
    if isinstance(body, list):
        return [item for item in body if isinstance(item, dict)]
    if isinstance(body, dict) and isinstance(body.get("results"), list):
        return [item for item in body["results"] if isinstance(item, dict)]
    if isinstance(body, dict) and "id" in body:
        return [body]
    raise BootstrapError("list response was not a list or a paginated object")


def _brief(body: Any) -> str:
    if isinstance(body, dict):
        return str(body)[:400]
    return str(body)[:400]


def _link_id(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, dict) and value.get("id") is not None:
        return int(value["id"])
    return None


def _scalar(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, dict):
        inner = value.get("string_value", value.get("value"))
        return None if inner is None else str(inner)
    return str(value)


def _percentages(state: Mapping[str, Any]) -> dict[int, float]:
    percentages: dict[int, float] = {}
    for item in state.get("multivariate_feature_state_values") or []:
        if isinstance(item, dict) and item.get("multivariate_feature_option") is not None:
            percentages[int(item["multivariate_feature_option"])] = float(
                item.get("percentage_allocation") or 0
            )
    return percentages


def _mv_payload(state: Mapping[str, Any], allocations: Mapping[int, float]) -> list[dict[str, Any]]:
    rows = []
    seen: set[int] = set()
    for item in state.get("multivariate_feature_state_values") or []:
        if not isinstance(item, dict):
            continue
        option_id = int(item["multivariate_feature_option"])
        seen.add(option_id)
        row: dict[str, Any] = {
            "multivariate_feature_option": option_id,
            "percentage_allocation": allocations.get(
                option_id, float(item.get("percentage_allocation") or 0)
            ),
        }
        if item.get("id") is not None:
            row["id"] = int(item["id"])
        rows.append(row)
    for option_id, pct in allocations.items():
        if option_id not in seen:
            rows.append({"multivariate_feature_option": option_id, "percentage_allocation": pct})
    return rows


if __name__ == "__main__":
    raise SystemExit(main())
