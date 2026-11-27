"""Read-only health checks for a Flagsmith + MLflow setup (``mlflow-flagsmith doctor``).

Nothing here mutates anything. The warehouse verdict comes from ``warehouse.py`` so
``doctor``, ``warehouse ensure`` and any bootstrap script agree on what "correct" means.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import TypeVar

from mlflow_flagsmith.admin_models import MULTIVARIATE, Feature, FeatureEnvState
from mlflow_flagsmith.capabilities import (
    Level,
    assess_experimentation,
    assess_version,
)
from mlflow_flagsmith.config import AdminSettings
from mlflow_flagsmith.errors import (
    AliasNotFoundError,
    FlagsmithAdminError,
    FlagsmithAuthError,
    FlagsmithNotFoundError,
    MlflowFlagsmithError,
)
from mlflow_flagsmith.ports import FlagsmithAdminPort, RegistryAliasReader
from mlflow_flagsmith.sync import alias_of_value, load_desired_aliases
from mlflow_flagsmith.warehouse import (
    WarehouseAssessment,
    assess_events_url,
    assess_warehouse,
)

_EPSILON = 1e-9
T = TypeVar("T")


class CheckStatus(str, Enum):
    PASS = "pass"  # noqa: S105  (a check status, not a password)
    WARN = "warn"
    FAIL = "fail"
    SKIP = "skip"


@dataclass(frozen=True)
class CheckResult:
    """One line of the doctor checklist."""

    name: str
    status: CheckStatus
    message: str


@dataclass(frozen=True)
class DoctorReport:
    """The full checklist."""

    checks: tuple[CheckResult, ...]

    @property
    def failed(self) -> bool:
        return any(c.status is CheckStatus.FAIL for c in self.checks)

    @property
    def exit_code(self) -> int:
        """``1`` if any check failed, else ``0`` (warnings do not fail)."""
        return 1 if self.failed else 0

    def render(self) -> str:
        lines = ["mlflow-flagsmith doctor"]
        for check in self.checks:
            lines.append(f"  [{check.status.value.upper():4}] {check.name}: {check.message}")
        counts = {s: sum(1 for c in self.checks if c.status is s) for s in CheckStatus}
        lines.append(
            "  "
            + ", ".join(f"{counts[s]} {s.value}" for s in CheckStatus)
            + (" -> FAILED" if self.failed else " -> ok")
        )
        return "\n".join(lines)

    def to_json(self) -> str:
        return json.dumps(
            {
                "command": "doctor",
                "ok": not self.failed,
                "exit_code": self.exit_code,
                "checks": [
                    {"name": c.name, "status": c.status.value, "message": c.message}
                    for c in self.checks
                ],
            },
            indent=2,
            sort_keys=True,
        )


def _pass(name: str, message: str) -> CheckResult:
    return CheckResult(name, CheckStatus.PASS, message)


def _warn(name: str, message: str) -> CheckResult:
    return CheckResult(name, CheckStatus.WARN, message)


def _fail(name: str, message: str) -> CheckResult:
    return CheckResult(name, CheckStatus.FAIL, message)


def _skip(name: str, message: str) -> CheckResult:
    return CheckResult(name, CheckStatus.SKIP, message)


def run_doctor(
    admin: FlagsmithAdminPort,
    reader: RegistryAliasReader,
    settings: AdminSettings,
) -> DoctorReport:
    """Run every check and return the checklist; never raises for expected failures."""
    results: list[CheckResult] = []
    env_key = settings.environment_key
    auth_ok, environment_result = _check_environment(admin, settings, results)
    results.extend(_server_checks(admin))  # /version/ is public: runs even if auth failed
    if not auth_ok:
        for name in _DEPENDENT_CHECKS:
            results.append(_skip(name, "skipped: admin authentication failed"))
        return DoctorReport(tuple(results))
    results.append(environment_result)

    assessment = _guarded(
        results, "warehouse", lambda: assess_warehouse(admin.list_warehouses(env_key))
    )
    if assessment is not None:
        results.append(_warehouse_result(assessment))
        results.append(_events_url_result(assessment, settings.events_api_url))
    else:
        results.append(_skip("events url", "skipped: warehouse could not be read"))

    registry = _read_registry(reader, settings, results)
    _feature_checks(admin, settings, registry, results)
    return DoctorReport(tuple(results))


_LEVEL_STATUS = {
    Level.OK: CheckStatus.PASS,
    Level.WARN: CheckStatus.WARN,
    Level.FAIL: CheckStatus.FAIL,
}


def _server_checks(admin: FlagsmithAdminPort) -> list[CheckResult]:
    """Capability (FAIL if off) and version (WARN only). ``/version/`` is unauthenticated."""
    try:
        info = admin.get_server_info()
    except FlagsmithAdminError as err:
        note = f"could not read <host>/version/ ({err}); expected on SaaS"
        return [
            _warn("server capability", note),
            _warn("server version", note),
        ]
    capability = assess_experimentation(info)
    version = assess_version(info.version)
    return [
        CheckResult("server capability", _LEVEL_STATUS[capability.level], capability.message),
        CheckResult("server version", _LEVEL_STATUS[version.level], version.message),
    ]


_DEPENDENT_CHECKS = (
    "environment",
    "warehouse",
    "events url",
    "registry aliases",
    "feature",
    "control value",
    "option keys",
    "variants vs registry",
    "allocations",
    "flag enabled",
)


def _guarded(results: list[CheckResult], name: str, call: Callable[[], T]) -> T | None:
    try:
        return call()
    except MlflowFlagsmithError as err:
        results.append(_fail(name, f"{type(err).__name__}: {err}"))
        return None


def _check_environment(
    admin: FlagsmithAdminPort, settings: AdminSettings, results: list[CheckResult]
) -> tuple[bool, CheckResult]:
    """Return ``(auth_ok, environment_check)``; appends the auth check to ``results``."""
    try:
        environment = admin.get_environment(settings.environment_key)
    except FlagsmithAuthError as err:
        results.append(_fail("admin auth", f"credential rejected (HTTP {err.status_code})"))
        return False, _skip("environment", "")
    except FlagsmithNotFoundError:
        results.append(_pass("admin auth", "credential accepted"))
        return True, _fail("environment", "environment key not found (is it the client key?)")
    except FlagsmithAdminError as err:
        results.append(_fail("admin auth", f"admin API unreachable or failing: {err}"))
        return False, _skip("environment", "")
    results.append(_pass("admin auth", "credential accepted"))
    if settings.project_id is not None and environment.project_id != settings.project_id:
        return True, _fail(
            "environment",
            f"{environment.name!r} belongs to project {environment.project_id}, "
            f"not the configured project {settings.project_id}",
        )
    return True, _pass("environment", f"{environment.name!r} in project {environment.project_id}")


def _warehouse_result(assessment: WarehouseAssessment) -> CheckResult:
    if assessment.problem is None:
        return _pass("warehouse", "Flagsmith database mode (postgres) and connected")
    return _fail("warehouse", f"{assessment.problem}; run `warehouse ensure --apply`")


def _events_url_result(assessment: WarehouseAssessment, url: str | None) -> CheckResult:
    verdict = assess_events_url(assessment, url)
    if verdict.ok is None:
        return _skip("events url", verdict.message)
    if verdict.ok:
        return _pass("events url", verdict.message)
    return _warn("events url", verdict.message)


def _read_registry(
    reader: RegistryAliasReader, settings: AdminSettings, results: list[CheckResult]
) -> dict[str, str] | None:
    if settings.model_name is None:
        results.append(_skip("registry aliases", "MLFLOW_FLAGSMITH_MODEL_NAME is not set"))
        return None
    try:
        aliases = load_desired_aliases(
            reader, settings.model_name, settings.default_alias, settings.aliases
        )
    except AliasNotFoundError as err:
        results.append(_fail("registry aliases", str(err)))
        return None
    except MlflowFlagsmithError as err:
        results.append(_fail("registry aliases", f"{type(err).__name__}: {err}"))
        return None
    results.append(
        _pass("registry aliases", ", ".join(f"{a}=v{v}" for a, v in sorted(aliases.items())))
    )
    return aliases


def _feature_checks(
    admin: FlagsmithAdminPort,
    settings: AdminSettings,
    registry: dict[str, str] | None,
    results: list[CheckResult],
) -> None:
    if settings.flag_key is None or settings.project_id is None:
        results.append(_skip("feature", "MLFLOW_FLAGSMITH_FLAG_KEY / PROJECT_ID not set"))
        return
    project_id, flag_key = settings.project_id, settings.flag_key
    try:
        feature = admin.find_feature(project_id, flag_key)
    except MlflowFlagsmithError as err:
        results.append(_fail("feature", f"{type(err).__name__}: {err}"))
        return
    if feature is None:
        results.append(_fail("feature", f"{flag_key!r} does not exist; run `sync --apply`"))
        return
    if feature.type != MULTIVARIATE:
        results.append(_fail("feature", f"{feature.name!r} is {feature.type}, not {MULTIVARIATE}"))
        return
    results.append(_pass("feature", f"{feature.name!r} exists and is {MULTIVARIATE}"))
    try:
        state = admin.get_environment_state(settings.environment_key, feature.id)
    except MlflowFlagsmithError as err:
        results.append(_fail("control value", f"{type(err).__name__}: {err}"))
        state = None
    else:
        if state is None:
            results.append(_fail("control value", "feature has no state in this environment"))
        else:
            results.append(_control_result(settings, feature, state))
    results.append(_keys_result(feature))
    results.append(_variants_result(feature, registry, settings.default_alias))
    if state is not None:
        results.append(_allocations_result(state))
        results.append(_enabled_result(state))


def _control_result(
    settings: AdminSettings, feature: Feature, state: FeatureEnvState
) -> CheckResult:
    if state.control_value != settings.default_alias:
        return _fail(
            "control value",
            f"control value is {state.control_value!r}, expected the default alias "
            f"{settings.default_alias!r}",
        )
    if feature.initial_value != settings.default_alias:
        return _warn(
            "control value",
            f"environment control value is correct but initial_value is "
            f"{feature.initial_value!r} (only seeds new environments)",
        )
    return _pass("control value", f"control value is {settings.default_alias!r}")


def _keys_result(feature: Feature) -> CheckResult:
    keyless = [o.id for o in feature.options if o.key is None]
    if keyless:
        return _fail(
            "option keys",
            f"options {keyless} have no key, so their exposures are silently dropped; "
            "run `sync --apply`",
        )
    return _pass("option keys", f"all {len(feature.options)} option(s) have a key")


def _variants_result(
    feature: Feature, registry: dict[str, str] | None, default_alias: str
) -> CheckResult:
    if registry is None:
        return _skip("variants vs registry", "skipped: registry aliases unavailable")
    wanted = {a for a in registry if a != default_alias}
    present = {o.key: o for o in feature.options if o.key is not None}
    missing = sorted(wanted - set(present))
    extra = sorted(set(present) - wanted)
    bad_value = sorted(
        key
        for key, option in present.items()
        if key in wanted and alias_of_value(option.value) != key
    )
    if missing or bad_value:
        parts = []
        if missing:
            parts.append(f"registry aliases without an option: {missing}")
        if bad_value:
            parts.append(f"options whose value does not route to their key: {bad_value}")
        return _fail("variants vs registry", "; ".join(parts) + "; run `sync --apply`")
    if extra:
        return _warn(
            "variants vs registry",
            f"options not in the registry: {extra} (`sync --apply --prune` removes them)",
        )
    return _pass("variants vs registry", f"option keys match registry aliases {sorted(wanted)}")


def _allocations_result(state: FeatureEnvState) -> CheckResult:
    total = sum(a.percentage for a in state.allocations)
    if total > 100 + _EPSILON:
        return _fail("allocations", f"variant allocations sum to {total:g}% (> 100)")
    return _pass("allocations", f"variants {total:g}%, control {100 - total:g}%")


def _enabled_result(state: FeatureEnvState) -> CheckResult:
    if state.enabled:
        return _pass("flag enabled", "enabled in this environment")
    return _warn(
        "flag enabled", "disabled: the router serves the default alias to everyone (kill switch)"
    )
