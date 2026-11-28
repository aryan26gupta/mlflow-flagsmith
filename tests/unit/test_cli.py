from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import pytest
from starlette.testclient import TestClient

from mlflow_flagsmith.adapters.flagsmith_admin import AuthScheme
from mlflow_flagsmith.admin_models import ServerInfo
from mlflow_flagsmith.cli import CliDeps, build_parser, main, settings_from_args
from mlflow_flagsmith.config import AdminSettings
from mlflow_flagsmith.errors import FlagsmithAdminError, RegistryReadError
from tests.fake_admin import DB_CONFIG, FakeAdmin, FakeRegistryReader

ENV = "env-key"
REGISTRY = {"champion": "1", "challenger": "2", "social": "3"}
SECRET = "master.cli-secret-value"  # noqa: S105  (fake test credential)

BASE = ["--environment-key", ENV, "--project-id", "1", "--model-name", "m", "--flag-key", "flag"]


class Harness:
    def __init__(self, admin: FakeAdmin | None = None, registry: Any = None) -> None:
        self.admin = admin or FakeAdmin()
        self.schemes: list[str] = []
        self.reader = FakeRegistryReader(REGISTRY if registry is None else registry)

        def admin_factory(settings: AdminSettings, scheme: AuthScheme) -> FakeAdmin:
            self.schemes.append(scheme)
            return self.admin

        self.deps = CliDeps(admin=admin_factory, reader=lambda settings: self.reader)

    def run(self, *argv: str) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        code = main(list(argv), deps=self.deps, stdout=out, stderr=err)
        return code, out.getvalue(), err.getvalue()


@pytest.fixture(autouse=True)
def env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MLFLOW_FLAGSMITH_ADMIN_API_URL", "http://localhost:8000/api/v1/")
    monkeypatch.setenv("MLFLOW_FLAGSMITH_ADMIN_API_KEY", SECRET)
    for name in ("ENVIRONMENT_KEY", "PROJECT_ID", "MODEL_NAME", "FLAG_KEY", "ALIASES"):
        monkeypatch.delenv(f"MLFLOW_FLAGSMITH_{name}", raising=False)


def test_no_command_prints_version_and_usage() -> None:
    out = io.StringIO()
    assert main([], stdout=out) == 0
    assert "mlflow-flagsmith" in out.getvalue() and "usage" in out.getvalue().lower()


@pytest.mark.parametrize(
    "argv", [["sync", "--help"], ["experiment", "create", "--help"], ["--help"]]
)
def test_help_exits_zero(argv: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(argv)
    assert exc.value.code == 0
    assert "usage" in capsys.readouterr().out.lower()


@pytest.mark.parametrize(
    "argv",
    [
        ["sync", "--bogus"],
        ["experiment"],
        ["experiment", "create"],  # --metric-event required
        ["experiment", "complete", "--decision", "nope"],
        ["warehouse"],
        ["sync", "--auth", "cookie"],
        ["sync", "--project-id", "abc"],
    ],
)
def test_usage_errors_exit_one_not_two(argv: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(argv)
    assert exc.value.code == 1
    assert "error" in capsys.readouterr().err


def test_every_documented_command_parses() -> None:
    parser = build_parser()
    for argv in (
        ["sync", "--apply", "--weights", "a=1", "--prune", "--enable"],
        ["experiment", "create", "--metric-event", "e", "--apply"],
        ["experiment", "start", "--experiment-id", "3"],
        ["experiment", "complete", "--decision", "variant", "--variant", "x"],
        ["experiment", "status", "--output", "json"],
        ["warehouse", "ensure", "--overwrite"],
        ["doctor", "-v"],
        ["webhook", "register", "--url", "https://example.com/hook"],
    ):
        parser.parse_args(argv)


def test_flags_override_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MLFLOW_FLAGSMITH_ENVIRONMENT_KEY", "from-env")
    monkeypatch.setenv("MLFLOW_FLAGSMITH_MODEL_NAME", "env-model")
    args = build_parser().parse_args(["sync", "--environment-key", "from-cli", "--timeout", "3"])
    settings = settings_from_args(args)
    assert settings.environment_key == "from-cli"
    assert settings.model_name == "env-model"
    assert settings.admin_timeout_seconds == 3


# -- sync -------------------------------------------------------------------------


def test_sync_dry_run_prints_plan_and_exits_3_without_mutating() -> None:
    h = Harness()
    code, out, _ = h.run("sync", *BASE, "--weights", "challenger=20,social=10")
    assert code == 3
    assert "create MULTIVARIATE feature 'flag'" in out
    assert "registry aliases: challenger=v2" in out
    assert "Dry run" in out
    assert h.admin.features == {}
    assert not any(c.startswith(("create_", "update_", "delete_")) for c in h.admin.calls)
    assert h.admin.calls[-1] == "close"
    assert h.schemes == ["api-key"]


def test_sync_apply_then_rerun_is_clean() -> None:
    h = Harness()
    code, out, _ = h.run(
        "sync", *BASE, "--weights", "challenger=20,social=10", "--enable", "--apply"
    )
    assert code == 0 and "Applied 5 change(s)" in out
    assert h.admin.allocations_by_key("flag") == {"challenger": 20, "social": 10}
    code, out, _ = h.run("sync", *BASE, "--weights", "challenger=20,social=10", "--enable")
    assert code == 0 and "No changes" in out


def test_sync_json_output() -> None:
    h = Harness()
    code, out, _ = h.run("sync", *BASE, "--output", "json")
    document = json.loads(out)
    assert code == 3 and document["exit_code"] == 3 and document["mode"] == "dry-run"
    assert [c["kind"] for c in document["plan"]["changes"]] == [
        "create_feature",
        "create_option",
        "create_option",
    ]
    code, out, _ = h.run("sync", *BASE, "--output", "json", "--apply")
    document = json.loads(out)
    assert code == 0 and document["mode"] == "apply" and document["result"]["failed"] is None


def test_sync_blocked_by_running_experiment_exits_2_and_changes_nothing() -> None:
    admin = FakeAdmin()
    feature = admin.seed_feature(options=(("challenger", "challenger", 0), ("social", "social", 0)))
    admin.seed_experiment(feature, "running")
    h = Harness(admin)
    before = admin.allocations_by_key("flag")
    code, out, _ = h.run("sync", *BASE, "--weights", "challenger=30", "--apply")
    assert code == 2
    assert "BLOCKED: experiment" in out and "running" in out and "Nothing was changed" in out
    assert admin.allocations_by_key("flag") == before
    assert "update_environment_state" not in admin.calls


def test_sync_partial_failure_exits_1_and_reports() -> None:
    admin = FakeAdmin()
    admin.fail_on["create_option"] = FlagsmithAdminError("boom", status_code=500)
    code, out, _ = Harness(admin).run("sync", *BASE, "--apply")
    assert code == 1 and "FAILED: boom" in out and "applied 1 of 3" in out


def test_sync_prune_flow() -> None:
    admin = FakeAdmin()
    admin.seed_feature(
        options=(("challenger", "challenger", 0), ("social", "social", 0), ("old", "old", 0))
    )
    h = Harness(admin)
    code, out, _ = h.run("sync", *BASE)
    assert code == 0 and "--prune" in out  # drift only
    code, out, _ = h.run("sync", *BASE, "--prune")
    assert code == 3 and "delete option" in out
    assert h.run("sync", *BASE, "--prune", "--apply")[0] == 0
    assert {o.key for o in admin.feature_by_name("flag").options} == {"challenger", "social"}


@pytest.mark.parametrize(
    ("argv", "fragment"),
    [
        (["--weights", "challenger=abc"], "not a number"),
        (["--weights", "challenger=60,social=60"], "> 100"),
        (["--weights", "ghost=5"], "not being synced"),
    ],
)
def test_sync_input_errors_exit_1(argv: list[str], fragment: str) -> None:
    code, _, err = Harness().run("sync", *BASE, *argv)
    assert code == 1 and fragment in err


def test_sync_registry_errors_exit_1() -> None:
    code, _, err = Harness(registry={"challenger": "2"}).run("sync", *BASE)
    assert code == 1 and "default alias 'champion'" in err
    code, _, err = Harness(registry=RegistryReadError("registry down")).run("sync", *BASE)
    assert code == 1 and "registry down" in err


def test_sync_requires_project_and_model() -> None:
    code, _, err = Harness().run("sync", "--environment-key", ENV)
    assert code == 1 and "PROJECT_ID" in err
    code, _, err = Harness().run("sync", "--environment-key", ENV, "--project-id", "1")
    assert code == 1 and "MODEL_NAME" in err


def test_invalid_settings_never_echo_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MLFLOW_FLAGSMITH_ADMIN_API_URL", "not-a-url")
    code, out, err = Harness().run("doctor", *BASE)
    assert code == 1 and "admin_api_url" in err
    assert SECRET not in out + err


def test_missing_credentials_reports_field_names_only(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MLFLOW_FLAGSMITH_ADMIN_API_KEY")
    code, _, err = Harness().run("doctor", *BASE)
    assert code == 1 and "admin_api_key" in err


def test_auth_token_flag_selects_scheme() -> None:
    h = Harness()
    h.run("sync", *BASE, "--auth", "token")
    assert h.schemes == ["token"]


def test_token_scheme_without_token_is_an_error() -> None:
    from mlflow_flagsmith.cli import main as real_main

    err = io.StringIO()
    code = real_main(["doctor", *BASE, "--auth", "token"], stdout=io.StringIO(), stderr=err)
    assert code == 1 and "ADMIN_USER_TOKEN" in err.getvalue()


# -- warehouse --------------------------------------------------------------------


def test_warehouse_ensure_dry_run_then_apply_from_wrong_type() -> None:
    admin = FakeAdmin()
    admin.seed_warehouse(warehouse_type="flagsmith", config=None, status="pending_connection")
    h = Harness(admin)
    code, out, _ = h.run("warehouse", "ensure", *BASE)
    assert code == 3 and "PATCH warehouse connection" in out and "silently dropped" in out
    assert admin.warehouses[ENV][0].warehouse_type == "flagsmith"
    code, out, _ = h.run("warehouse", "ensure", *BASE, "--apply")
    assert code == 0 and "Applied 2 change(s)" in out
    connection = admin.warehouses[ENV][0]
    assert (connection.warehouse_type, connection.config, connection.status) == (
        "postgres",
        DB_CONFIG,
        "connected",
    )
    assert h.run("warehouse", "ensure", *BASE)[0] == 0


def test_warehouse_ensure_missing_creates() -> None:
    h = Harness()
    assert h.run("warehouse", "ensure", *BASE, "--apply")[0] == 0
    assert h.admin.warehouses[ENV][0].status == "connected"


def test_warehouse_ensure_overwrite_guard() -> None:
    admin = FakeAdmin()
    admin.seed_warehouse(warehouse_type="snowflake", config={"account_identifier": "a"})
    h = Harness(admin)
    code, out, _ = h.run("warehouse", "ensure", *BASE, "--apply")
    assert code == 2 and "--overwrite" in out
    assert admin.warehouses[ENV][0].warehouse_type == "snowflake"
    assert h.run("warehouse", "ensure", *BASE, "--apply", "--overwrite")[0] == 0


def test_warehouse_ensure_json() -> None:
    code, out, _ = Harness().run("warehouse", "ensure", *BASE, "--output", "json")
    assert code == 3 and json.loads(out)["command"] == "warehouse ensure"


# -- doctor -----------------------------------------------------------------------


def test_doctor_exit_codes_and_output() -> None:
    admin = FakeAdmin()
    admin.seed_warehouse()
    admin.seed_feature(options=(("challenger", "challenger", 20), ("social", "social", 10)))
    h = Harness(admin)
    code, out, _ = h.run("doctor", *BASE, "--events-api-url", "http://localhost:8000/api/")
    assert code == 0 and "[PASS] warehouse" in out
    code, out, _ = h.run("doctor", *BASE, "--events-api-url", "http://localhost:8000/api/v1/")
    assert code == 0 and "[WARN] events url" in out
    admin.warehouses[ENV].clear()
    code, out, _ = h.run("doctor", *BASE, "--output", "json")
    assert code == 1 and json.loads(out)["ok"] is False


# -- experiment -------------------------------------------------------------------


def ready() -> Harness:
    admin = FakeAdmin()
    admin.seed_warehouse()
    admin.seed_feature(options=(("challenger", "challenger", 0), ("social", "social", 0)))
    return Harness(admin)


def test_experiment_lifecycle_dry_run_vs_apply() -> None:
    h = ready()
    create = [
        "experiment",
        "create",
        *BASE,
        "--metric-event",
        "thumbs_up",
        "--weights",
        "challenger=50",
    ]
    code, out, _ = h.run(*create)
    assert code == 3 and "create metric 'thumbs_up (mean)'" in out and "create experiment" in out
    assert h.admin.experiments[ENV] == []
    assert h.run(*create, "--apply")[0] == 0
    (experiment,) = h.admin.experiments[ENV]
    assert experiment.status == "created" and experiment.name == "flag-experiment"

    code, out, _ = h.run("experiment", "start", *BASE)
    assert code == 3 and "created -> running" in out
    assert h.admin.experiments[ENV][0].status == "created"
    assert h.run("experiment", "start", *BASE, "--apply")[0] == 0
    assert h.admin.experiments[ENV][0].status == "running"

    code, out, _ = h.run("experiment", "status", *BASE)
    assert code == 0 and "running" in out and "not computed yet" in out
    code, out, _ = h.run("experiment", "status", *BASE, "--output", "json")
    assert json.loads(out)["results"] is None

    code, out, _ = h.run(
        "experiment", "complete", *BASE, "--decision", "variant", "--variant", "challenger"
    )
    assert code == 3 and "serve 'challenger' to everyone" in out
    assert (
        h.run(
            "experiment",
            "complete",
            *BASE,
            "--decision",
            "variant",
            "--variant",
            "challenger",
            "--apply",
        )[0]
        == 0
    )
    assert h.admin.experiments[ENV][0].status == "completed"


def test_experiment_create_reports_blockers_and_input_errors() -> None:
    h = ready()
    h.admin.warehouses[ENV].clear()
    code, out, _ = h.run(
        "experiment", "create", *BASE, "--metric-event", "e", "--weights", "challenger=5", "--apply"
    )
    assert code == 2 and "warehouse is not ready" in out
    assert h.admin.experiments[ENV] == []
    code, _, err = h.run("experiment", "create", *BASE, "--metric-event", "e")
    assert code == 1 and "all variant weights are 0%" in err


def test_experiment_complete_input_error() -> None:
    h = ready()
    h.admin.seed_experiment(h.admin.feature_by_name("flag"), "running")
    code, _, err = h.run("experiment", "complete", *BASE, "--decision", "variant")
    assert code == 1 and "requires --variant" in err


def test_experiment_custom_names() -> None:
    h = ready()
    code, _, _ = h.run(
        "experiment",
        "create",
        *BASE,
        "--metric-event",
        "purchase",
        "--aggregation",
        "sum",
        "--direction",
        "up",
        "--name",
        "my-exp",
        "--metric-name",
        "revenue",
        "--weights",
        "challenger=10,social=10",
        "--rollout-percentage",
        "50",
        "--apply",
    )
    assert code == 0
    assert h.admin.experiments[ENV][0].name == "my-exp"
    assert h.admin.metrics[ENV][0].name == "revenue"
    assert h.admin.last_new_experiment.rollout_percentage == 50


# -- experimentation capability guard -----------------------------------------------


def test_experiment_create_blocked_when_experimentation_disabled() -> None:
    admin = FakeAdmin()
    admin.seed_warehouse()
    admin.seed_feature(options=(("challenger", "challenger", 20), ("social", "social", 10)))
    admin.server_info = ServerInfo("2.295.2", False, False)
    h = Harness(admin)
    for extra in ([], ["--apply"]):
        code, out, _ = h.run("experiment", "create", *BASE, "--metric-event", "e", *extra)
        assert code == 2 and "Experimentation is disabled" in out
    assert admin.experiments[ENV] == []


def test_warehouse_ensure_blocked_when_experimentation_disabled_but_noop_when_correct() -> None:
    admin = FakeAdmin()
    admin.server_info = ServerInfo("2.295.2", False, False)
    h = Harness(admin)
    code, out, _ = h.run("warehouse", "ensure", *BASE, "--apply")
    assert code == 2 and "Experimentation is disabled" in out
    assert admin.warehouses[ENV] == []
    admin.seed_warehouse()
    assert h.run("warehouse", "ensure", *BASE)[0] == 0  # nothing to do, nothing blocked


def test_capability_guard_ignores_unreachable_version_endpoint() -> None:
    admin = FakeAdmin()
    admin.fail_on["get_server_info"] = FlagsmithAdminError("404")
    h = Harness(admin)
    assert h.run("warehouse", "ensure", *BASE, "--apply")[0] == 0


def test_serve_help_exits_zero(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["serve", "--help"])
    assert exc.value.code == 0
    assert "one worker" in capsys.readouterr().out


def test_serve_missing_router_settings_exits_one_without_echoing_values() -> None:
    code, _out, err = Harness().run("serve")
    assert code == 1
    assert "flagsmith_environment_key" in err
    assert "master.cli-secret-value" not in err


def test_serve_runs_uvicorn_once(monkeypatch: pytest.MonkeyPatch) -> None:
    for key, value in {
        "FLAGSMITH_ENVIRONMENT_KEY": "ser.test",
        "MODEL_NAME": "sentiment-classifier",
        "FLAG_KEY": "sentiment-routing",
        "ALIASES": "champion,challenger",
        "SHUTDOWN_TIMEOUT_SECONDS": "4",
    }.items():
        monkeypatch.setenv(f"MLFLOW_FLAGSMITH_{key}", value)
    captured: dict[str, Any] = {}

    def fake_run(app: Any, **kwargs: Any) -> None:
        captured["app"] = app
        captured["kwargs"] = kwargs

    monkeypatch.setattr("uvicorn.run", fake_run)
    code, _out, err = Harness().run(
        "serve", "--host", "127.0.0.1", "--port", "9001", "--log-level", "warning"
    )
    assert code == 0, err
    assert captured["kwargs"]["host"] == "127.0.0.1"
    assert captured["kwargs"]["port"] == 9001
    assert captured["kwargs"]["workers"] == 1
    assert captured["kwargs"]["log_level"] == "warning"
    assert captured["kwargs"]["access_log"] is False
    # budget 4s plus the flush floor uvicorn must wait out
    assert captured["kwargs"]["timeout_graceful_shutdown"] == 5.0
    assert captured["app"].title == "mlflow-flagsmith"


WEBHOOK_SECRET = "whsec-cli-test"  # noqa: S105  (fake test credential)


def _serve_env(monkeypatch: pytest.MonkeyPatch, **extra: str) -> None:
    for key, value in {
        "FLAGSMITH_ENVIRONMENT_KEY": "ser.test",
        "MODEL_NAME": "sentiment-classifier",
        "FLAG_KEY": "sentiment-routing",
        "ALIASES": "champion,challenger",
        **extra,
    }.items():
        monkeypatch.setenv(f"MLFLOW_FLAGSMITH_{key}", value)


def _serve_app(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> tuple[int, Any, list[dict[str, Any]]]:
    """Run ``serve`` with uvicorn stubbed; return the app and the JSON log lines."""
    captured: dict[str, Any] = {}
    monkeypatch.setattr("uvicorn.run", lambda app, **kwargs: captured.setdefault("app", app))
    code, _out, err = Harness().run("serve")
    assert code == 0, err
    # MLflow's sqlite migrations also write plain-text lines to stderr.
    lines = capsys.readouterr().err.splitlines()
    logs = [json.loads(line) for line in lines if line.startswith("{")]
    return code, captured["app"], logs


def _webhook_status(app: Any, path: str) -> int:
    # No ``with``: the lifespan (and a Flagsmith client) is not started.
    return TestClient(app, raise_server_exceptions=False).post(path, content=b"{}").status_code


def test_serve_without_webhook_settings_mounts_no_webhook(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _serve_env(monkeypatch)
    _code, app, logs = _serve_app(monkeypatch, capsys)
    assert _webhook_status(app, "/webhooks/flagsmith") == 404
    assert not any(entry["event"].startswith("serve.webhook") for entry in logs)


def test_serve_mounts_webhook_and_closes_the_admin_client(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    _serve_env(
        monkeypatch,
        MLFLOW_TRACKING_URI=f"sqlite:///{tmp_path / 'mlflow.db'}",
        WEBHOOK_SECRET=WEBHOOK_SECRET,
        WEBHOOK_PATH="/hooks/fs",
        ENVIRONMENT_KEY="client-env-key",
    )
    closed: list[bool] = []
    monkeypatch.setattr(
        "mlflow_flagsmith.adapters.flagsmith_admin.FlagsmithAdminClient.close",
        lambda self: closed.append(True),
    )
    _code, app, logs = _serve_app(monkeypatch, capsys)
    assert _webhook_status(app, "/hooks/fs") == 401
    assert closed == [True]
    events = [entry["event"] for entry in logs]
    assert "serve.webhook_mounted" in events
    assert "serve.webhook_without_experiment_lookup" not in events
    assert WEBHOOK_SECRET not in json.dumps(logs)


def test_serve_unsigned_webhook_without_admin_settings_warns(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    monkeypatch.delenv("MLFLOW_FLAGSMITH_ADMIN_API_URL")
    monkeypatch.delenv("MLFLOW_FLAGSMITH_ADMIN_API_KEY")
    _serve_env(
        monkeypatch,
        ALLOW_UNSIGNED="true",
        MLFLOW_TRACKING_URI=f"sqlite:///{tmp_path / 'mlflow.db'}",
    )
    _code, app, logs = _serve_app(monkeypatch, capsys)
    assert _webhook_status(app, "/webhooks/flagsmith") == 400
    assert any(
        entry["event"] == "serve.webhook_without_experiment_lookup"
        and entry["level"] == "warning"
        and "equal-timestamp" in entry["reason"]
        for entry in logs
    )


def test_serve_partial_admin_settings_exit_one_without_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("MLFLOW_FLAGSMITH_ADMIN_API_KEY")
    _serve_env(monkeypatch, WEBHOOK_SECRET=WEBHOOK_SECRET)
    ran: list[Any] = []
    monkeypatch.setattr("uvicorn.run", lambda app, **kwargs: ran.append(app))
    code, _out, err = Harness().run("serve")
    assert code == 1
    assert ran == []
    assert "admin_api_key" in err
    assert WEBHOOK_SECRET not in err
