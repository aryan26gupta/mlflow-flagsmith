"""Unit tests for the demo bootstrap's pure decisions."""

# Fixture values stand in for secrets; they are not credentials.
# ruff: noqa: S105, S106

from __future__ import annotations

import pytest
from demo.bootstrap_logic import (
    CONFIG_VALUE,
    CONTROL_ALIAS,
    DEFAULT_ADMIN_EMAIL,
    ENV_KEY_ORDER,
    INFRA_SECRET_KEYS,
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
    environment_routing_action,
    events_url_for_admin_api,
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
    segment_override_action,
    segment_override_allocations,
    trait_equals_rules,
    variant_summary,
    warehouse_status,
)


def test_env_file_round_trip_keeps_extras_and_quotes() -> None:
    text = "\n".join(
        [
            "# comment",
            "export DJANGO_SECRET_KEY=abc",
            "FLAGSMITH_ADMIN_PASSWORD=local-demo-password",
            'CUSTOM="value with spaces"',
            "EMPTY=",
            "",
        ]
    )
    parsed = parse_env_file(text)
    assert parsed["DJANGO_SECRET_KEY"] == "abc"
    assert parsed["CUSTOM"] == "value with spaces"
    assert parsed["EMPTY"] == ""
    again = parse_env_file(render_env_file(parsed))
    assert again == parsed
    rendered = render_env_file(parsed)
    assert rendered.index("DJANGO_SECRET_KEY") < rendered.index("CUSTOM")


def test_fill_infra_secrets_does_not_rotate_existing_values() -> None:
    existing = {"DJANGO_SECRET_KEY": "keep", "OTHER": "stay"}
    calls = {"n": 0}

    def token() -> str:
        calls["n"] += 1
        return f"gen-{calls['n']}"

    filled = fill_infra_secrets(existing, token)
    assert filled["DJANGO_SECRET_KEY"] == "keep"
    assert filled["OTHER"] == "stay"
    assert calls["n"] == len(INFRA_SECRET_KEYS) - 1
    assert set(INFRA_SECRET_KEYS).issubset(filled)
    again = fill_infra_secrets(filled, lambda: "unused")
    assert again == filled


def test_merge_env_updates_without_dropping_keys() -> None:
    merged = merge_env({"A": "1", "B": "2"}, {"B": "3", "C": "4"})
    assert merged == {"A": "1", "B": "3", "C": "4"}


def test_resolve_admin_login_prefers_environment_then_file_then_default() -> None:
    assert resolve_admin_login({}, {}) == (DEFAULT_ADMIN_EMAIL, "local-demo-password")
    assert (
        resolve_admin_login({"FLAGSMITH_ADMIN_EMAIL": "file@demo.test"}, {})[0] == "file@demo.test"
    )
    assert (
        resolve_admin_login(
            {"FLAGSMITH_ADMIN_EMAIL": "file@demo.test"},
            {"FLAGSMITH_ADMIN_EMAIL": "env@demo.test"},
        )[0]
        == "env@demo.test"
    )


def test_choose_named_uses_the_lowest_id() -> None:
    items = (NamedId(4, "demo"), NamedId(2, "demo"), NamedId(9, "other"))
    chosen = choose_named(items, "demo")
    assert chosen is not None and chosen.id == 2
    assert choose_named(items, "missing") is None
    assert named_status(chosen) == "reused"
    assert named_status(None) == "created"


def test_feature_shape_refuses_conversion_and_control_changes() -> None:
    assert (
        require_feature_shape(
            exists=False,
            feature_type=None,
            control_value=None,
            expected_type="MULTIVARIATE",
            expected_control=CONTROL_ALIAS,
        )
        == "create"
    )
    assert (
        require_feature_shape(
            exists=True,
            feature_type="MULTIVARIATE",
            control_value=CONTROL_ALIAS,
            expected_type="MULTIVARIATE",
            expected_control=CONTROL_ALIAS,
        )
        == "reuse"
    )
    with pytest.raises(BootstrapConflict, match="refusing to convert"):
        require_feature_shape(
            exists=True,
            feature_type="STANDARD",
            control_value=CONTROL_ALIAS,
            expected_type="MULTIVARIATE",
            expected_control=CONTROL_ALIAS,
        )
    with pytest.raises(BootstrapConflict, match="control value"):
        require_feature_shape(
            exists=True,
            feature_type="MULTIVARIATE",
            control_value="other",
            expected_type="MULTIVARIATE",
            expected_control=CONTROL_ALIAS,
        )


def test_plan_variants_creates_repairs_and_reuses() -> None:
    actions = plan_variants(
        (
            VariantOption(1, "challenger", "challenger"),
            VariantOption(2, "social", "old"),
        ),
        ("challenger", "social"),
    )
    assert [(item.alias, item.action, item.option_id) for item in actions] == [
        ("challenger", "reuse", 1),
        ("social", "repair", 2),
    ]
    assert variant_summary(actions) == "updated"
    created = plan_variants((), ("challenger", "social"))
    assert variant_summary(created) == "created"
    assert (
        variant_summary(
            plan_variants((VariantOption(1, "challenger", "challenger"),), ("challenger",))
        )
        == "reused"
    )


def test_server_key_and_webhook_secret_prefer_what_is_already_stored() -> None:
    keys = (
        ServerKeyView(3, "other", "ser.other"),
        ServerKeyView(8, "router", "ser.router"),
        ServerKeyView(1, "router", "ser.older"),
    )
    chosen = choose_server_key(keys, "router")
    assert chosen is not None and chosen.key == "ser.older"
    assert choose_server_key((ServerKeyView(1, "blank", ""),), "router") is None
    assert choose_webhook_secret("  stored  ", "generated") == "stored"
    assert choose_webhook_secret("", "generated") == "generated"
    assert choose_webhook_secret(None, "generated") == "generated"
    with pytest.raises(ValueError, match="blank"):
        choose_webhook_secret(None, "  ")
    assert classify_webhook(None) == "reused"
    assert classify_webhook("create") == "created"
    assert classify_webhook("update") == "updated"


def test_warehouse_segment_and_api_urls() -> None:
    assert warehouse_status("ok")[0] == "reused"
    assert warehouse_status("missing")[0] == "created"
    assert warehouse_status("wrong_type")[0] == "updated"
    rules = trait_equals_rules("source", "social")
    assert rules == [
        {
            "type": "ALL",
            "conditions": [{"operator": "EQUAL", "property": "source", "value": "social"}],
        }
    ]
    allocations = segment_override_allocations({"challenger": 2, "social": 3})
    assert allocations == {2: 0.0, 3: 100.0}
    assert override_is_current(
        enabled=True,
        control_value="social",
        percentages=allocations,
        social_option_id=3,
        value="social",
    )
    assert not override_is_current(
        enabled=False,
        control_value="social",
        percentages=allocations,
        social_option_id=3,
        value="social",
    )
    assert environment_routing_action(just_created=True) == "create_defaults"
    assert environment_routing_action(just_created=False) == "leave"
    assert segment_override_action(state_exists=False) == "create"
    assert segment_override_action(state_exists=True) == "leave"
    with pytest.raises(BootstrapConflict, match="social"):
        segment_override_allocations({"challenger": 2})
    assert normalise_api_url("http://localhost:8000/api/v1/") == "http://localhost:8000/api/v1"
    assert events_url_for_admin_api("http://localhost:8000/api/v1") == "http://localhost:8000/api/"
    host = WEBHOOK_URL.split("/")[2].split(":")[0]
    assert "." in host
    assert WEBHOOK_URL.endswith("/webhooks/flagsmith")
    with pytest.raises(ValueError, match="/api/v1"):
        normalise_api_url("http://localhost:8000")


def test_bootstrap_assignments_cover_integration_and_router_names() -> None:
    assigned = bootstrap_assignments(
        api_url="http://localhost:8000/api/v1",
        server_key="ser.demo",
        client_key="client",
        admin_token="token",
        admin_api_key="master",
        project_id=7,
        webhook_secret="whsec",
        admin_email="admin@mlflow-flagsmith.demo",
        admin_password="local-demo-password",
    )
    assert assigned["MLFLOW_FLAGSMITH_FLAGSMITH_ENVIRONMENT_KEY"] == "ser.demo"
    assert assigned["MLFLOW_FLAGSMITH_ENVIRONMENT_KEY"] == "client"
    assert assigned["FLAGSMITH_LOCAL_ADMIN_TOKEN"] == "token"
    assert assigned["MLFLOW_FLAGSMITH_ADMIN_USER_TOKEN"] == "token"
    assert assigned["MLFLOW_FLAGSMITH_EVENTS_API_URL"] == "http://localhost:8000/api/"
    assert assigned["MLFLOW_FLAGSMITH_PROJECT_ID"] == "7"
    assert assigned["MLFLOW_FLAGSMITH_WEBHOOK_SECRET"] == "whsec"
    assert assigned["MLFLOW_FLAGSMITH_FLAG_KEY"] == "sentiment_model"
    assert assigned["MLFLOW_FLAGSMITH_MODEL_NAME"] == "sentiment-classifier"
    for key in assigned:
        assert key in ENV_KEY_ORDER
    summary = render_summary(
        (
            StepResult("audit webhook", "reused", WEBHOOK_URL),
            StepResult("flag confidence_threshold", "created", CONFIG_VALUE),
        )
    )
    assert "reused" in summary and "created" in summary
    assert "whsec" not in summary
    assert "ser.demo" not in summary
