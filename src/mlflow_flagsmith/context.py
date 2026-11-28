"""MLflow ``RunContextProvider`` that tags runs with the routing flag configuration.

Registered as the ``flagsmith`` entry point in the ``mlflow.run_context_provider`` group.
``in_context`` is true only when ``MLFLOW_FLAGSMITH_FLAG_KEY`` and
``MLFLOW_FLAGSMITH_MODEL_NAME`` are configured. ``tags`` never raises and never includes
secrets. The live split is fetched only when ``MLFLOW_FLAGSMITH_CONTEXT_FETCH_SPLIT`` is
set, with a short per-request timeout.
"""

from __future__ import annotations

import structlog

from mlflow_flagsmith.adapters.flagsmith_admin import FlagsmithAdminClient, credential_from_settings
from mlflow_flagsmith.audit import (
    TAG_ALIASES,
    TAG_DEFAULT_ALIAS,
    TAG_ENABLED,
    TAG_ENVIRONMENT_NAME,
    TAG_FLAG_KEY,
    TAG_MODEL_NAME,
    TAG_SPLIT,
    AliasAllocation,
    split_json,
    split_percentages,
)
from mlflow_flagsmith.config import AdminSettings, AuditSettings

_log = structlog.get_logger(__name__)


class FlagsmithRunContextProvider:
    """Tags an MLflow run with the Flagsmith routing configuration.

    Satisfies ``mlflow.tracking.context.abstract_context.RunContextProvider``
    (``in_context`` and ``tags``) without subclassing it. Subclassing would import
    MLflow while MLflow is still importing this entry point.

    MLflow constructs the class with no arguments and calls ``in_context`` then, only
    when that is true, ``tags``. Both swallow every error.
    """

    def in_context(self) -> bool:
        """True when a flag key and a registered model name are configured."""
        try:
            settings = AuditSettings()
        except Exception as err:
            _log.debug("context.settings_unavailable", error_type=type(err).__name__)
            return False
        return bool(settings.flag_key.strip() and settings.model_name.strip())

    def tags(self) -> dict[str, str]:
        """Static configuration tags, plus the live split when that fetch is enabled."""
        try:
            return _tags()
        except Exception as err:
            _log.debug("context.tags_failed", error_type=type(err).__name__)
            return {}


def _tags() -> dict[str, str]:
    try:
        audit = AuditSettings()
    except Exception as err:
        _log.debug("context.settings_unavailable", error_type=type(err).__name__)
        return {}
    tags = _static_tags(audit)
    if not audit.context_fetch_split:
        return tags
    try:
        tags.update(_fetch_split(audit))
    except Exception as err:
        _log.debug("context.split_unavailable", error_type=type(err).__name__)
    return tags


def _static_tags(audit: AuditSettings) -> dict[str, str]:
    tags = {
        TAG_FLAG_KEY: audit.flag_key,
        TAG_MODEL_NAME: audit.model_name,
        TAG_DEFAULT_ALIAS: audit.default_alias,
    }
    if audit.aliases:
        tags[TAG_ALIASES] = ",".join(audit.aliases)
    environment = audit.known_environment_name()
    if environment:
        tags[TAG_ENVIRONMENT_NAME] = environment
    return tags


def _fetch_split(audit: AuditSettings) -> dict[str, str]:
    admin_settings = AdminSettings()
    project_id = admin_settings.project_id
    if project_id is None:
        _log.debug("context.split_skipped", reason="project_id")
        return {}
    flag_key = admin_settings.flag_key or audit.flag_key
    client = _make_client(admin_settings, audit.context_fetch_timeout_seconds)
    try:
        environment = client.get_environment(admin_settings.environment_key)
        feature = client.find_feature(project_id, flag_key)
        if feature is None:
            _log.debug("context.split_skipped", reason="feature")
            return {TAG_ENVIRONMENT_NAME: environment.name}
        state = client.get_environment_state(admin_settings.environment_key, feature.id)
    finally:
        client.close()
    found: dict[str, str] = {TAG_ENVIRONMENT_NAME: environment.name}
    if state is None:
        return found
    by_id = {
        option.id: option.value or option.key or f"option:{option.id}" for option in feature.options
    }
    variants: dict[str, float] = {}
    for allocation in state.allocations:
        name = by_id.get(allocation.option_id, f"option:{allocation.option_id}")
        variants[name] = variants.get(name, 0.0) + allocation.percentage
    percentages = split_percentages(
        control_value=state.control_value,
        variant_percentages=variants,
        default_alias=audit.default_alias,
    )
    control = state.control_value or audit.default_alias
    allocations = tuple(
        AliasAllocation(alias, percentage, alias == control)
        for alias, percentage in sorted(percentages.items())
    )
    found[TAG_SPLIT] = split_json(allocations)
    found[TAG_ENABLED] = "true" if state.enabled else "false"
    return found


def _make_client(settings: AdminSettings, timeout_seconds: float) -> FlagsmithAdminClient:
    return FlagsmithAdminClient(
        settings.admin_api_url,
        credential_from_settings(settings, "api-key"),
        timeout_seconds=timeout_seconds,
    )
