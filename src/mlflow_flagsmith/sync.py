"""Sync Model Registry aliases to a Flagsmith multivariate flag.

* ``parse_weights`` / ``plan_sync`` are pure: desired state + current state in, ``Plan`` out.
* ``read_current_state`` and ``apply_sync_plan`` do the I/O through the admin port.

Contract with the router (``routing.py``): the flag's control value is the default alias;
every other alias is a multivariate option whose ``key`` and string value both equal the
alias. The Flagsmith engine reports the control bucket as ``"control"`` and any other
bucket by option key, and an option without a key yields no variant, so its exposures are
silently dropped. Every option therefore needs a key.

Design decisions (also in the README):

* ``--weights`` sets per-environment allocations for the aliases it names; aliases it
  omits **keep their current allocation** (new options start at 0). The final plan shows
  every allocation. Control receives the remainder; the final sum must be ``<= 100``.
* A feature that exists but is not MULTIVARIATE, or whose environment control value is not
  the default alias, is a **blocker**, never silently mutated: changing the control value
  changes what every un-bucketed identity is served, and the feature type cannot be
  changed safely once other environments or experiments reference it. A stale
  ``initial_value`` alone is reported as drift (it only seeds new environments).
* Any experiment that is not ``completed`` (created, running or paused) on the feature
  blocks changes: option changes are feature-wide, so an experiment in *any* environment
  blocks them; allocation/enabled changes are per-environment, so only an experiment in
  the target environment blocks those. Paused experiments are resumable and keep their
  rollout override and cohort, so changing weights would re-bucket users on resume. The
  server itself does not lock the flag (verified on 2.295.2), so this check is the guard.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import ClassVar

import structlog

from mlflow_flagsmith.admin_models import (
    MULTIVARIATE,
    STRING_OPTION_TYPE,
    Feature,
    FeatureEnvState,
    MvOption,
)
from mlflow_flagsmith.config import AdminSettings
from mlflow_flagsmith.errors import (
    AliasNotFoundError,
    FlagsmithAdminError,
    InvalidFlagValueError,
    InvalidSyncInputError,
)
from mlflow_flagsmith.planning import (
    ApplyResult,
    Change,
    DriftItem,
    Plan,
    Severity,
    execute_plan,
)
from mlflow_flagsmith.ports import FlagsmithAdminPort, RegistryAliasReader
from mlflow_flagsmith.routing import parse_flag_value

CONTROL_KEY = "control"
"""Reserved by Flagsmith: the engine reports the control bucket under this variant key."""

_KEY_PATTERN = re.compile(r"^[-a-zA-Z0-9_]+$")
_EPSILON = 1e-9
_INACTIVE_STATUS = "completed"


# -- inputs -----------------------------------------------------------------------


@dataclass(frozen=True)
class DesiredState:
    """What the registry (and the operator's flags) say Flagsmith should look like.

    ``aliases`` maps every synced alias, including the default, to its model version
    (the version is only used for display).
    """

    feature_name: str
    default_alias: str
    aliases: Mapping[str, str]
    weights: Mapping[str, float] = field(default_factory=dict)
    prune: bool = False
    enable: bool = False


@dataclass(frozen=True)
class ExperimentRef:
    """A non-completed experiment on the feature, in some environment."""

    id: int
    name: str
    status: str
    environment_key: str
    environment_name: str


@dataclass(frozen=True)
class CurrentState:
    """What Flagsmith looks like now."""

    target_environment_key: str
    feature: Feature | None
    env_state: FeatureEnvState | None
    experiments: tuple[ExperimentRef, ...] = ()


# -- changes ----------------------------------------------------------------------


@dataclass(frozen=True)
class CreateFeature(Change):
    kind: ClassVar[str] = "create_feature"
    name: str
    initial_value: str

    def describe(self) -> str:
        return (
            f"create MULTIVARIATE feature {self.name!r} with control value {self.initial_value!r}"
        )


@dataclass(frozen=True)
class CreateOption(Change):
    kind: ClassVar[str] = "create_option"
    alias: str

    def describe(self) -> str:
        return f"create option key={self.alias!r} value={self.alias!r} (0% allocation)"


@dataclass(frozen=True)
class UpdateOption(Change):
    kind: ClassVar[str] = "update_option"
    option_id: int
    alias: str
    current_key: str | None
    current_value: str | None
    set_key: bool
    set_value: bool

    def describe(self) -> str:
        parts = []
        if self.set_key:
            parts.append(f"key {self.current_key!r} -> {self.alias!r}")
        if self.set_value:
            parts.append(f"value {self.current_value!r} -> {self.alias!r}")
        return f"update option {self.option_id} ({self.alias}): " + ", ".join(parts)


@dataclass(frozen=True)
class DeleteOption(Change):
    kind: ClassVar[str] = "delete_option"
    option_id: int
    label: str

    def describe(self) -> str:
        return f"delete option {self.option_id} ({self.label}) [--prune]"


@dataclass(frozen=True)
class SetAllocations(Change):
    kind: ClassVar[str] = "set_allocations"
    percentages: Mapping[str, float]
    previous: Mapping[str, float]
    control: float

    def describe(self) -> str:
        shown = ", ".join(
            f"{alias}={_fmt(pct)}%"
            + (
                ""
                if abs(pct - self.previous.get(alias, 0.0)) < _EPSILON
                else f" (was {_fmt(self.previous.get(alias, 0.0))}%)"
            )
            for alias, pct in sorted(self.percentages.items())
        )
        return f"set allocations: {shown}, control={_fmt(self.control)}% (remainder)"


@dataclass(frozen=True)
class SetEnabled(Change):
    kind: ClassVar[str] = "set_enabled"
    enabled: bool

    def describe(self) -> str:
        return f"{'enable' if self.enabled else 'disable'} the flag in this environment"


def _fmt(value: float) -> str:
    return f"{value:g}"


# -- weights ----------------------------------------------------------------------


def parse_weights(text: str | None) -> dict[str, float]:
    """Parse ``challenger=20,social=10`` into ``{alias: percent}``.

    Raises:
        InvalidSyncInputError: on empty/duplicate aliases, non-numeric or non-finite
            values, or a value outside ``0..100``.
    """
    if text is None or not text.strip():
        return {}
    weights: dict[str, float] = {}
    for part in text.split(","):
        alias, sep, raw = part.partition("=")
        alias = alias.strip()
        if not sep or not alias:
            raise InvalidSyncInputError(f"invalid weight {part.strip()!r}: expected alias=percent")
        if alias in weights:
            raise InvalidSyncInputError(f"alias {alias!r} appears more than once in --weights")
        try:
            value = float(raw)
        except ValueError as err:
            raise InvalidSyncInputError(
                f"weight for {alias!r} is not a number: {raw.strip()!r}"
            ) from err
        if not math.isfinite(value) or not 0 <= value <= 100:
            raise InvalidSyncInputError(
                f"weight for {alias!r} must be between 0 and 100, got {raw.strip()}"
            )
        weights[alias] = value
    return weights


# -- planning ---------------------------------------------------------------------


def plan_sync(desired: DesiredState, current: CurrentState) -> Plan:
    """Compute the changes that make Flagsmith match ``desired`` (pure)."""
    managed = sorted(a for a in desired.aliases if a != desired.default_alias)
    blockers: list[str] = _alias_blockers(managed)
    feature = current.feature
    if feature is not None:
        structural = _structural_blockers(desired, feature, current.env_state)
        if structural:
            return Plan(blockers=(*blockers, *structural))
    _validate_weight_aliases(desired, managed)

    changes: list[Change] = []
    drift: list[DriftItem] = []
    options = feature.options if feature is not None else ()
    env_state = current.env_state

    if feature is None:
        changes.append(CreateFeature(desired.feature_name, desired.default_alias))
    elif feature.initial_value != desired.default_alias:
        drift.append(
            DriftItem(
                "initial_value_mismatch",
                f"feature initial_value is {feature.initial_value!r}, expected "
                f"{desired.default_alias!r} (only seeds new environments; not changed)",
            )
        )

    by_alias, extras = _match_options(options, managed)
    previous = _current_allocations(env_state, by_alias)
    for alias in managed:
        option = by_alias.get(alias)
        if option is None:
            changes.append(CreateOption(alias))
            continue
        update = _option_update(option, alias)
        if update is not None:
            changes.append(update)
            if option.key is None:
                drift.append(
                    DriftItem(
                        "missing_key",
                        f"option {option.id} ({alias}) has no key: its exposures would be "
                        "silently dropped (the plan sets the key)",
                        Severity.ERROR,
                    )
                )
    pruned_extra_ids: set[int] = set()
    for option in extras:
        label = option.key or option.value or f"id {option.id}"
        if desired.prune:
            changes.append(DeleteOption(option.id, label))
            pruned_extra_ids.add(option.id)
        else:
            drift.append(
                DriftItem(
                    "variant_not_in_registry",
                    f"option {option.id} ({label}) is in Flagsmith but not a registry alias "
                    "to sync (use --prune to delete it)",
                )
            )

    if desired.weights:
        allocation_change = _plan_allocations(
            desired, managed, previous, env_state, extras, pruned_extra_ids
        )
        if allocation_change is not None:
            changes.append(allocation_change)

    if env_state is None or not env_state.enabled:
        if desired.enable:
            changes.append(SetEnabled(True))
        else:
            drift.append(
                DriftItem(
                    "flag_disabled",
                    "the flag is disabled in this environment, so the router serves the "
                    "default alias to everyone (use --enable to turn it on)",
                    Severity.INFO,
                )
            )

    blockers.extend(_experiment_blockers(changes, current))
    return Plan(changes=tuple(changes), drift=tuple(drift), blockers=tuple(blockers))


def _alias_blockers(managed: list[str]) -> list[str]:
    blockers = []
    for alias in managed:
        if alias == CONTROL_KEY:
            blockers.append(f"alias {alias!r} is reserved by Flagsmith for the control bucket")
        elif not _KEY_PATTERN.match(alias):
            blockers.append(
                f"alias {alias!r} cannot be a Flagsmith variant key (letters, digits, "
                "'-' and '_' only); rename the alias"
            )
    return blockers


def _structural_blockers(
    desired: DesiredState, feature: Feature, env_state: FeatureEnvState | None
) -> list[str]:
    if feature.type != MULTIVARIATE:
        return [
            f"feature {feature.name!r} is {feature.type}, not {MULTIVARIATE}; "
            "refusing to convert it (recreate it as multivariate)"
        ]
    if env_state is None:
        return [f"feature {feature.name!r} has no state in this environment"]
    if env_state.control_value != desired.default_alias:
        return [
            f"control value of {feature.name!r} in this environment is "
            f"{env_state.control_value!r}, expected the default alias "
            f"{desired.default_alias!r}; refusing to change what the control bucket serves"
        ]
    return []


def _validate_weight_aliases(desired: DesiredState, managed: list[str]) -> None:
    if desired.default_alias in desired.weights:
        raise InvalidSyncInputError(
            f"cannot set a weight for the default alias {desired.default_alias!r}: "
            "control receives the remainder"
        )
    unknown = sorted(set(desired.weights) - set(managed))
    if unknown:
        raise InvalidSyncInputError(
            f"--weights names aliases that are not being synced: {unknown}; known: {managed}"
        )


def alias_of_value(value: str | None) -> str | None:
    """Return the alias an option value routes to, or ``None`` if it is not a valid route."""
    if value is None:
        return None
    try:
        return parse_flag_value(value).alias
    except InvalidFlagValueError:
        return None


def _match_options(
    options: tuple[MvOption, ...], managed: list[str]
) -> tuple[dict[str, MvOption], list[MvOption]]:
    by_alias: dict[str, MvOption] = {}
    extras: list[MvOption] = []
    for option in sorted(options, key=lambda o: o.id):
        alias = option.key if option.key is not None else alias_of_value(option.value)
        if alias in managed and alias not in by_alias:
            by_alias[alias] = option
        else:
            extras.append(option)
    return by_alias, extras


def _option_update(option: MvOption, alias: str) -> UpdateOption | None:
    set_key = option.key != alias
    set_value = option.option_type != STRING_OPTION_TYPE or alias_of_value(option.value) != alias
    if not (set_key or set_value):
        return None
    return UpdateOption(option.id, alias, option.key, option.value, set_key, set_value)


def _current_allocations(
    env_state: FeatureEnvState | None, by_alias: Mapping[str, MvOption]
) -> dict[str, float]:
    if env_state is None:
        return {}
    by_option = {
        allocation.option_id: allocation.percentage for allocation in env_state.allocations
    }
    return {alias: by_option.get(option.id, 0.0) for alias, option in by_alias.items()}


def _plan_allocations(
    desired: DesiredState,
    managed: list[str],
    previous: Mapping[str, float],
    env_state: FeatureEnvState | None,
    extras: list[MvOption],
    pruned_ids: set[int],
) -> SetAllocations | None:
    final = {alias: desired.weights.get(alias, previous.get(alias, 0.0)) for alias in managed}
    kept_extra = 0.0
    if env_state is not None:
        extra_ids = {o.id for o in extras} - pruned_ids
        kept_extra = sum(a.percentage for a in env_state.allocations if a.option_id in extra_ids)
    total = sum(final.values()) + kept_extra
    if total > 100 + _EPSILON:
        raise InvalidSyncInputError(
            f"allocations would sum to {_fmt(total)}% (> 100): {final}"
            + (f" plus {_fmt(kept_extra)}% on options not in the registry" if kept_extra else "")
            + "; aliases omitted from --weights keep their current allocation"
        )
    if all(abs(final[a] - previous.get(a, 0.0)) < _EPSILON for a in managed):
        return None
    return SetAllocations(
        percentages=final,
        previous={a: previous.get(a, 0.0) for a in managed},
        control=100 - total,
    )


_OPTION_CHANGES = (CreateFeature, CreateOption, UpdateOption, DeleteOption)
_ENV_CHANGES = (SetAllocations, SetEnabled)


def _experiment_blockers(changes: list[Change], current: CurrentState) -> list[str]:
    active = [e for e in current.experiments if e.status != _INACTIVE_STATUS]
    if not active or not changes:
        return []
    if any(isinstance(c, _OPTION_CHANGES) for c in changes):
        affected, why = active, "option changes are feature-wide"
    elif any(isinstance(c, _ENV_CHANGES) for c in changes):
        affected = [e for e in active if e.environment_key == current.target_environment_key]
        why = "allocation changes would re-bucket its users"
    else:
        return []
    return [
        f"experiment {e.id} ({e.name!r}) is {e.status} in environment {e.environment_name!r}; "
        f"{why}. Complete it first (mlflow-flagsmith experiment complete)"
        for e in affected
    ]


# -- I/O --------------------------------------------------------------------------


def load_desired_aliases(
    reader: RegistryAliasReader,
    model_name: str,
    default_alias: str,
    only: list[str] | None = None,
) -> dict[str, str]:
    """Read ``{alias: version}`` from the registry.

    ``only`` restricts the result to those aliases (each must exist).

    Raises:
        AliasNotFoundError: if the default alias, or a requested alias, is missing.
    """
    registry = dict(reader.read_aliases(model_name))
    if default_alias not in registry:
        raise AliasNotFoundError(
            f"default alias {default_alias!r} does not exist on model {model_name!r} "
            f"(aliases: {sorted(registry)}); set it with MlflowClient.set_registered_model_alias"
        )
    if only is None:
        return registry
    missing = [alias for alias in only if alias not in registry]
    if missing:
        raise AliasNotFoundError(
            f"aliases {missing} do not exist on model {model_name!r} (aliases: {sorted(registry)})"
        )
    return {alias: registry[alias] for alias in only}


def build_desired_state(
    settings: AdminSettings,
    reader: RegistryAliasReader,
    *,
    weights: Mapping[str, float],
    prune: bool,
    enable: bool,
) -> DesiredState:
    """Combine settings, the registry and CLI options into a ``DesiredState``."""
    model_name, flag_key = settings.model_and_flag()
    aliases = load_desired_aliases(reader, model_name, settings.default_alias, settings.aliases)
    return DesiredState(
        feature_name=flag_key,
        default_alias=settings.default_alias,
        aliases=aliases,
        weights=dict(weights),
        prune=prune,
        enable=enable,
    )


def active_experiments(
    admin: FlagsmithAdminPort, project_id: int, feature_id: int
) -> tuple[ExperimentRef, ...]:
    """Return non-completed experiments on ``feature_id`` across the project's environments."""
    refs: list[ExperimentRef] = []
    for environment in admin.list_environments(project_id):
        for experiment in admin.list_experiments(environment.api_key):
            if experiment.feature_id == feature_id and experiment.status != _INACTIVE_STATUS:
                refs.append(
                    ExperimentRef(
                        experiment.id,
                        experiment.name,
                        experiment.status,
                        environment.api_key,
                        environment.name,
                    )
                )
    return tuple(refs)


def read_current_state(
    admin: FlagsmithAdminPort, project_id: int, environment_key: str, feature_name: str
) -> CurrentState:
    """Fetch the feature, its environment state and any active experiments.

    Raises:
        FlagsmithAdminError: if the environment belongs to another project or an API
            call fails.
    """
    environment = admin.get_environment(environment_key)
    if environment.project_id != project_id:
        raise FlagsmithAdminError(
            f"environment {environment.name!r} belongs to project {environment.project_id}, "
            f"not the configured project {project_id}"
        )
    feature = admin.find_feature(project_id, feature_name)
    if feature is None:
        return CurrentState(environment_key, None, None)
    return CurrentState(
        environment_key,
        feature,
        admin.get_environment_state(environment_key, feature.id),
        active_experiments(admin, project_id, feature.id),
    )


class SyncExecutor:
    """Applies sync changes through the admin port, in the order the planner emitted them.

    The planner emits creations before updates before deletions before allocations, and
    allocations are written from a fresh read of the environment state because creating
    or deleting options changes its set of allocation rows.
    """

    def __init__(
        self,
        admin: FlagsmithAdminPort,
        *,
        project_id: int,
        environment_key: str,
        feature_name: str,
        logger: structlog.stdlib.BoundLogger | None = None,
    ) -> None:
        self._admin = admin
        self._project_id = project_id
        self._environment_key = environment_key
        self._feature_name = feature_name
        self._log = logger or structlog.get_logger(__name__)
        self._feature: Feature | None = None

    def apply(self, plan: Plan) -> ApplyResult:
        """Apply ``plan``; stops at the first failed change."""
        return execute_plan(plan, self._apply_change, self._log)

    def _feature_now(self) -> Feature:
        feature = self._admin.find_feature(self._project_id, self._feature_name)
        if feature is None:
            raise FlagsmithAdminError(f"feature {self._feature_name!r} does not exist")
        self._feature = feature
        return feature

    def _apply_change(self, change: Change) -> None:
        if isinstance(change, CreateFeature):
            self._feature = self._admin.create_feature(
                self._project_id, change.name, change.initial_value
            )
        elif isinstance(change, CreateOption):
            feature = self._feature or self._feature_now()
            self._admin.create_option(self._project_id, feature.id, change.alias, change.alias)
        elif isinstance(change, UpdateOption):
            self._update_option(change)
        elif isinstance(change, DeleteOption):
            feature = self._feature or self._feature_now()
            self._admin.delete_option(self._project_id, feature.id, change.option_id)
        elif isinstance(change, (SetAllocations, SetEnabled)):
            self._update_environment(change)
        else:
            raise FlagsmithAdminError(f"unknown change kind {change.kind!r}")

    def _update_option(self, change: UpdateOption) -> None:
        feature = self._feature or self._feature_now()
        option = next((o for o in feature.options if o.id == change.option_id), None)
        if option is None:
            raise FlagsmithAdminError(f"option {change.option_id} no longer exists")
        self._admin.update_option(self._project_id, feature.id, option, change.alias, change.alias)

    def _update_environment(self, change: SetAllocations | SetEnabled) -> None:
        feature = self._feature_now()
        state = self._admin.get_environment_state(self._environment_key, feature.id)
        if state is None:
            raise FlagsmithAdminError("no environment state to update")
        option_ids = {o.key: o.id for o in feature.options if o.key is not None}
        percentages: dict[int, float] = {}
        enabled = state.enabled
        if isinstance(change, SetAllocations):
            for alias, pct in change.percentages.items():
                if alias not in option_ids:
                    raise FlagsmithAdminError(f"option for alias {alias!r} does not exist")
                percentages[option_ids[alias]] = pct
        else:
            enabled = change.enabled
        self._admin.update_environment_state(
            self._environment_key, state, enabled=enabled, percentages=percentages
        )


def render_desired_summary(desired: DesiredState) -> str:
    """One-line summary of the registry side, for command output."""
    pairs = ", ".join(f"{alias}=v{version}" for alias, version in sorted(desired.aliases.items()))
    return f"registry aliases: {pairs} (default: {desired.default_alias})"
