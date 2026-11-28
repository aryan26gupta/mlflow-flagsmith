"""Typed views of Flagsmith Admin API resources (see ``docs/flagsmith-admin-api.md``).

These are what ``FlagsmithAdminPort`` returns, so planners and executors never touch raw
JSON. They carry only the fields Phase 3 reads.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

MULTIVARIATE = "MULTIVARIATE"

STRING_OPTION_TYPE = "unicode"
"""``type`` of a multivariate option holding a string value (the only one we write)."""


@dataclass(frozen=True)
class EnvironmentInfo:
    """A Flagsmith environment. ``api_key`` is the client-side key used in admin URLs."""

    id: int
    api_key: str
    name: str
    project_id: int


@dataclass(frozen=True)
class MvOption:
    """A multivariate option of a feature. ``key`` is ``None`` when it was never set."""

    id: int
    key: str | None
    value: str | None
    option_type: str
    default_percentage_allocation: float


@dataclass(frozen=True)
class Feature:
    """A feature with its multivariate options."""

    id: int
    name: str
    type: str
    initial_value: str | None
    options: tuple[MvOption, ...] = ()


@dataclass(frozen=True)
class Allocation:
    """One option's percentage in one environment (a ``multivariate_feature_state_value``)."""

    state_value_id: int
    option_id: int
    percentage: float


@dataclass(frozen=True)
class EnvironmentDefault:
    """Live environment-default state, read back when a webhook timestamp ties.

    ``variants`` are raw option values (not aliases) and their percentages. Callers parse
    values with the same ``alias_of_value`` path as webhook bodies.
    """

    enabled: bool
    control_value: str | None
    variants: tuple[tuple[str | None, float], ...]


@dataclass(frozen=True)
class FeatureEnvState:
    """A feature's environment-default state: control value, enabled flag, allocations."""

    id: int
    feature_id: int
    enabled: bool
    control_value: str | None
    allocations: tuple[Allocation, ...] = ()


@dataclass(frozen=True)
class WarehouseConnection:
    """A warehouse connection of an environment."""

    id: int
    warehouse_type: str
    status: str
    status_detail: str | None
    name: str
    config: Mapping[str, Any] | None


@dataclass(frozen=True)
class Metric:
    """An experiment metric: an aggregation of a warehouse event."""

    id: int
    name: str
    aggregation: str
    direction: str
    event: str | None


@dataclass(frozen=True)
class ExperimentMetricRef:
    """A metric attached to an experiment."""

    metric_id: int
    name: str
    expected_direction: str


@dataclass(frozen=True)
class Experiment:
    """An experiment on a feature in one environment."""

    id: int
    name: str
    feature_id: int
    feature_name: str
    status: str
    metrics: tuple[ExperimentMetricRef, ...] = ()
    rollout_decision: str | None = None
    started_at: str | None = None
    ended_at: str | None = None
    environment_key: str = ""


@dataclass(frozen=True)
class ExperimentCohort:
    """One experiment's cohort, as the admin API reports it.

    ``variants`` are raw option values (not aliases) and their share of the enrolled
    cohort. ``rollout_percentage`` is the share of identities enrolled at all. Both are
    empty once the rollout override has been deleted, which is what complete does.
    """

    experiment_id: int
    name: str
    feature_name: str
    status: str
    rollout_percentage: float | None
    control_value: str | None
    variants: tuple[tuple[str | None, float], ...]
    ended_at: str | None = None


@dataclass(frozen=True)
class MetricResultSummary:
    """Per-variant statistics of one metric as the server computed them."""

    metric_id: int
    variants: Mapping[str, Any] = field(default_factory=dict)
    inference: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ExperimentResults:
    """The server's cached results for an experiment (absent until first computed)."""

    as_of: str | None
    is_final: bool
    srm_p_value: float | None
    metrics: tuple[MetricResultSummary, ...] = ()


@dataclass(frozen=True)
class MetricAttachment:
    """A metric to attach to a new experiment, with the direction the experiment expects."""

    metric_id: int
    expected_direction: str


@dataclass(frozen=True)
class NewExperiment:
    """Everything the server needs to create an experiment.

    ``allocations`` maps multivariate option id to its percentage *within the enrolled
    cohort*; control gets the remainder. ``rollout_percentage`` is the share of identities
    enrolled in the experiment at all.
    """

    feature_id: int
    name: str
    hypothesis: str
    control_value: str
    rollout_percentage: float
    allocations: Mapping[int, float]
    metrics: tuple[MetricAttachment, ...] = ()


@dataclass(frozen=True)
class ServerInfo:
    """What ``GET <host>/version/`` reports. ``None`` means the server did not say."""

    version: str | None
    experimentation_enabled: bool | None
    is_saas: bool | None


@dataclass(frozen=True, repr=False)
class EnvironmentWebhook:
    """An environment webhook. ``secret`` is omitted from ``repr``."""

    id: int
    url: str
    enabled: bool
    secret: str

    def __repr__(self) -> str:
        return (
            f"EnvironmentWebhook(id={self.id}, url={self.url!r}, "
            f"enabled={self.enabled}, secret='***')"
        )
