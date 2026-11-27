"""Plan and apply Flagsmith Experimentation actions for the routing flag.

Server semantics this module relies on (Flagsmith 2.295.2; see
``docs/flagsmith-admin-api.md``):

* One non-completed experiment per feature per environment (a second ``create`` is a 409).
* Creating an experiment writes a *rollout override* that carries the experiment's own
  variant weights and enrolled percentage, and **resets the environment-default
  allocations of every variant to 0%** (everyone outside the cohort gets control).
* Status transitions: ``created -> running``; ``running <-> paused``; ``running|paused ->
  completed``. ``completed`` needs a rollout decision: ``control`` (serve control),
  ``variant`` (serve one option to everyone; the option id is required) or ``disable``
  (turn the flag off); the environment default is rewritten accordingly.
* The server does not lock the flag while an experiment runs; ``sync`` does that check.
* An option without a key has no variant, so its exposures are dropped; experiments
  therefore refuse to create or start unless every option has a key, and unless the
  warehouse is in a state that accepts SDK events.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import ClassVar

import structlog

from mlflow_flagsmith.admin_models import (
    MULTIVARIATE,
    Experiment,
    ExperimentResults,
    Feature,
    FeatureEnvState,
    Metric,
    MetricAttachment,
    NewExperiment,
)
from mlflow_flagsmith.config import AdminSettings
from mlflow_flagsmith.errors import FlagsmithAdminError, InvalidSyncInputError
from mlflow_flagsmith.planning import (
    ApplyResult,
    Change,
    DriftItem,
    Plan,
    Severity,
    execute_plan,
)
from mlflow_flagsmith.ports import FlagsmithAdminPort
from mlflow_flagsmith.warehouse import WarehouseAssessment, assess_warehouse

AGGREGATIONS = ("count", "sum", "mean", "occurrence")
DIRECTIONS = ("up", "down", "informational")
EXPECTED_DIRECTIONS = ("increase", "decrease", "not_increase", "not_decrease")
DECISIONS = ("control", "variant", "disable")
_EPSILON = 1e-9


@dataclass(frozen=True)
class ExperimentContext:
    """Everything the experiment planners need to know about the environment."""

    default_alias: str
    feature: Feature | None
    env_state: FeatureEnvState | None
    experiments: tuple[Experiment, ...]
    metrics: tuple[Metric, ...]
    warehouse: WarehouseAssessment

    def option_ids_by_key(self) -> dict[str, int]:
        if self.feature is None:
            return {}
        return {o.key: o.id for o in self.feature.options if o.key is not None}

    def active(self) -> tuple[Experiment, ...]:
        """Non-completed experiments on the feature in this environment."""
        if self.feature is None:
            return ()
        return tuple(
            e
            for e in self.experiments
            if e.feature_id == self.feature.id and e.status != "completed"
        )


def read_experiment_context(
    admin: FlagsmithAdminPort, settings: AdminSettings
) -> ExperimentContext:
    """Fetch the environment state needed to plan experiment commands.

    Raises:
        FlagsmithAdminError: on API failure or if the environment is in another project.
    """
    _, flag_key = settings.model_and_flag()
    project_id = settings.project()
    environment = admin.get_environment(settings.environment_key)
    if environment.project_id != project_id:
        raise FlagsmithAdminError(
            f"environment {environment.name!r} belongs to project {environment.project_id}, "
            f"not the configured project {project_id}"
        )
    feature = admin.find_feature(project_id, flag_key)
    env_state = (
        admin.get_environment_state(settings.environment_key, feature.id) if feature else None
    )
    return ExperimentContext(
        default_alias=settings.default_alias,
        feature=feature,
        env_state=env_state,
        experiments=admin.list_experiments(settings.environment_key),
        metrics=admin.list_metrics(settings.environment_key),
        warehouse=assess_warehouse(admin.list_warehouses(settings.environment_key)),
    )


def _feature_blockers(ctx: ExperimentContext) -> list[str]:
    feature = ctx.feature
    if feature is None:
        return ["the feature does not exist; run `mlflow-flagsmith sync --apply` first"]
    blockers: list[str] = []
    if feature.type != MULTIVARIATE:
        blockers.append(f"feature {feature.name!r} is {feature.type}, not {MULTIVARIATE}")
    if ctx.env_state is None:
        blockers.append(f"feature {feature.name!r} has no state in this environment")
    elif ctx.env_state.control_value != ctx.default_alias:
        blockers.append(
            f"control value is {ctx.env_state.control_value!r}, expected {ctx.default_alias!r}"
        )
    if not feature.options:
        blockers.append("the feature has no multivariate options to experiment on")
    keyless = [o.id for o in feature.options if o.key is None]
    if keyless:
        blockers.append(
            f"options {keyless} have no key, so their exposures would be silently dropped; "
            "run `mlflow-flagsmith sync --apply`"
        )
    return blockers


def _warehouse_blockers(ctx: ExperimentContext) -> list[str]:
    if ctx.warehouse.problem is None:
        return []
    return [
        f"warehouse is not ready ({ctx.warehouse.problem}); "
        "run `mlflow-flagsmith warehouse ensure --apply`"
    ]


# -- create -----------------------------------------------------------------------


@dataclass(frozen=True)
class CreateMetric(Change):
    kind: ClassVar[str] = "create_metric"
    name: str
    event: str
    aggregation: str
    direction: str

    def describe(self) -> str:
        return (
            f"create metric {self.name!r}: {self.aggregation} of event {self.event!r}, "
            f"direction {self.direction}"
        )


@dataclass(frozen=True)
class CreateExperiment(Change):
    kind: ClassVar[str] = "create_experiment"
    name: str
    hypothesis: str
    metric_name: str
    expected_direction: str
    rollout_percentage: float
    allocations: Mapping[str, float]
    control: float

    def describe(self) -> str:
        split = ", ".join(f"{a}={p:g}%" for a, p in sorted(self.allocations.items()))
        return (
            f"create experiment {self.name!r} (status created) on metric {self.metric_name!r}: "
            f"enroll {self.rollout_percentage:g}% of identities, split {split}, "
            f"control={self.control:g}%"
        )


@dataclass(frozen=True)
class StartExperiment(Change):
    kind: ClassVar[str] = "start_experiment"
    experiment_id: int
    name: str
    from_status: str

    def describe(self) -> str:
        return (
            f"start experiment {self.experiment_id} ({self.name!r}): {self.from_status} -> running"
        )


@dataclass(frozen=True)
class CompleteExperiment(Change):
    kind: ClassVar[str] = "complete_experiment"
    experiment_id: int
    name: str
    decision: str
    variant_alias: str | None
    variant_option_id: int | None

    def describe(self) -> str:
        outcome = {
            "control": "serve control (the default alias) to everyone",
            "variant": f"serve {self.variant_alias!r} to everyone",
            "disable": "disable the flag",
        }[self.decision]
        return f"complete experiment {self.experiment_id} ({self.name!r}): {outcome}"


def resolve_metric(
    ctx: ExperimentContext,
    *,
    name: str,
    event: str,
    aggregation: str,
    direction: str,
) -> tuple[Metric | None, str | None]:
    """Find a reusable metric, or report why none can be used.

    Returns ``(metric, conflict)``: ``metric`` is an existing metric to reuse; ``conflict``
    is set when a metric with this name exists but measures something else (we never
    mutate metrics).
    """
    for metric in ctx.metrics:
        if (metric.event, metric.aggregation, metric.direction) == (event, aggregation, direction):
            return metric, None
    for metric in ctx.metrics:
        if metric.name == name:
            return None, (
                f"a metric named {name!r} exists but measures {metric.aggregation} of "
                f"{metric.event!r} (direction {metric.direction}); pick another --metric-name"
            )
    return None, None


def resolve_allocations(ctx: ExperimentContext, weights: Mapping[str, float]) -> dict[str, float]:
    """Return ``{alias: percent}`` for the experiment cohort.

    Explicit ``weights`` win; omitted option keys take their current environment
    allocation (as in ``sync``). The server resets those allocations when the experiment is
    created, so this is the only chance to carry them over.

    Raises:
        InvalidSyncInputError: for unknown aliases, a sum above 100, or an all-zero split.
    """
    options = ctx.option_ids_by_key()
    unknown = sorted(set(weights) - set(options))
    if unknown:
        raise InvalidSyncInputError(
            f"--weights names options that do not exist: {unknown}; options: {sorted(options)}"
        )
    current: dict[str, float] = {}
    if ctx.env_state is not None:
        by_option = {a.option_id: a.percentage for a in ctx.env_state.allocations}
        current = {key: by_option.get(option_id, 0.0) for key, option_id in options.items()}
    final = {key: weights.get(key, current.get(key, 0.0)) for key in options}
    total = sum(final.values())
    if total > 100 + _EPSILON:
        raise InvalidSyncInputError(f"experiment weights sum to {total:g}% (> 100): {final}")
    if total < _EPSILON:
        raise InvalidSyncInputError(
            "all variant weights are 0%, so the experiment would only ever serve control; "
            "pass --weights (e.g. challenger=50)"
        )
    return final


@dataclass(frozen=True)
class CreateRequest:
    """Operator input for ``experiment create``."""

    name: str
    hypothesis: str
    metric_name: str
    event: str
    aggregation: str
    direction: str
    expected_direction: str
    rollout_percentage: float
    weights: Mapping[str, float]


def plan_create(ctx: ExperimentContext, request: CreateRequest) -> Plan:
    """Plan ``experiment create`` (pure).

    Raises:
        InvalidSyncInputError: for invalid weights or rollout percentage.
    """
    if not 0 < request.rollout_percentage <= 100:
        raise InvalidSyncInputError("--rollout-percentage must be above 0 and at most 100")
    blockers = [*_feature_blockers(ctx), *_warehouse_blockers(ctx)]
    for experiment in ctx.active():
        blockers.append(
            f"experiment {experiment.id} ({experiment.name!r}) is already {experiment.status} "
            "for this feature; only one active experiment per flag is allowed"
        )
    metric, conflict = resolve_metric(
        ctx,
        name=request.metric_name,
        event=request.event,
        aggregation=request.aggregation,
        direction=request.direction,
    )
    if conflict:
        blockers.append(conflict)
    if ctx.feature is None or not ctx.feature.options:
        return Plan(blockers=tuple(blockers))
    allocations = resolve_allocations(ctx, request.weights)
    changes: list[Change] = []
    if metric is None and conflict is None:
        changes.append(
            CreateMetric(request.metric_name, request.event, request.aggregation, request.direction)
        )
    changes.append(
        CreateExperiment(
            name=request.name,
            hypothesis=request.hypothesis,
            metric_name=metric.name if metric else request.metric_name,
            expected_direction=request.expected_direction,
            rollout_percentage=request.rollout_percentage,
            allocations=allocations,
            control=100 - sum(allocations.values()),
        )
    )
    notes = (
        "side effect (server): creating the experiment sets every variant's environment-default "
        "allocation to 0%; identities outside the enrolled cohort get control",
    )
    drift: tuple[DriftItem, ...] = ()
    if metric is not None:
        drift = (
            DriftItem("metric_reused", f"reusing existing metric {metric.name!r}", Severity.INFO),
        )
    return Plan(changes=tuple(changes), drift=drift, blockers=tuple(blockers), notes=notes)


# -- start / complete -------------------------------------------------------------


def find_experiment(ctx: ExperimentContext, experiment_id: int | None) -> Experiment | None:
    """Return the experiment ``experiment_id``, or the feature's active one, or ``None``."""
    if experiment_id is not None:
        return next((e for e in ctx.experiments if e.id == experiment_id), None)
    active = ctx.active()
    return active[0] if active else None


def plan_start(ctx: ExperimentContext, experiment_id: int | None) -> Plan:
    """Plan ``experiment start`` (pure)."""
    experiment = find_experiment(ctx, experiment_id)
    if experiment is None:
        return Plan(blockers=("no active experiment found; run `experiment create` first",))
    if experiment.status == "running":
        return Plan(notes=(f"experiment {experiment.id} is already running",))
    if experiment.status == "completed":
        return Plan(blockers=(f"experiment {experiment.id} is completed and cannot be restarted",))
    blockers = [*_feature_blockers(ctx), *_warehouse_blockers(ctx)]
    change = StartExperiment(experiment.id, experiment.name, experiment.status)
    return Plan(changes=(change,), blockers=tuple(blockers))


def plan_complete(
    ctx: ExperimentContext,
    experiment_id: int | None,
    decision: str,
    variant_alias: str | None,
) -> Plan:
    """Plan ``experiment complete`` (pure).

    Raises:
        InvalidSyncInputError: if ``decision`` and ``variant_alias`` do not go together.
    """
    if decision not in DECISIONS:
        raise InvalidSyncInputError(f"--decision must be one of {', '.join(DECISIONS)}")
    if decision == "variant" and not variant_alias:
        raise InvalidSyncInputError("--decision variant requires --variant ALIAS")
    if decision != "variant" and variant_alias:
        raise InvalidSyncInputError("--variant is only valid with --decision variant")
    experiment = find_experiment(ctx, experiment_id)
    if experiment is None:
        return Plan(blockers=("no active experiment found",))
    if experiment.status == "completed":
        return Plan(notes=(f"experiment {experiment.id} is already completed",))
    if experiment.status == "created":
        return Plan(
            blockers=(
                f"experiment {experiment.id} was never started; the server only completes "
                "running or paused experiments",
            )
        )
    option_id: int | None = None
    if decision == "variant":
        options = ctx.option_ids_by_key()
        if variant_alias not in options:
            raise InvalidSyncInputError(
                f"--variant {variant_alias!r} is not an option of the feature; "
                f"options: {sorted(options)}"
            )
        option_id = options[str(variant_alias)]
    change = CompleteExperiment(experiment.id, experiment.name, decision, variant_alias, option_id)
    return Plan(changes=(change,))


# -- status -----------------------------------------------------------------------


@dataclass(frozen=True)
class StatusReport:
    """Result of ``experiment status``."""

    experiment: Experiment | None
    results: ExperimentResults | None
    warehouse_problem: str | None

    def to_dict(self) -> dict[str, object]:
        experiment = self.experiment
        results = self.results
        return {
            "experiment": None
            if experiment is None
            else {
                "id": experiment.id,
                "name": experiment.name,
                "status": experiment.status,
                "feature": experiment.feature_name,
                "started_at": experiment.started_at,
                "ended_at": experiment.ended_at,
                "rollout_decision": experiment.rollout_decision,
                "metrics": [m.name for m in experiment.metrics],
            },
            "results": None
            if results is None
            else {
                "as_of": results.as_of,
                "is_final": results.is_final,
                "srm_p_value": results.srm_p_value,
                "metrics": [
                    {"metric_id": m.metric_id, "variants": m.variants, "inference": m.inference}
                    for m in results.metrics
                ],
            },
            "warehouse_problem": self.warehouse_problem,
        }

    def render(self) -> str:
        experiment = self.experiment
        if experiment is None:
            return "No experiment found for this feature."
        lines = [
            f"Experiment {experiment.id} ({experiment.name!r}): {experiment.status}",
            f"  feature: {experiment.feature_name}",
            f"  started: {experiment.started_at or '-'}   ended: {experiment.ended_at or '-'}",
        ]
        if experiment.rollout_decision:
            lines.append(f"  rollout decision: {experiment.rollout_decision}")
        if experiment.metrics:
            lines.append("  metrics: " + ", ".join(m.name for m in experiment.metrics))
        if self.warehouse_problem:
            lines.append(f"  ! warehouse: {self.warehouse_problem}")
        results = self.results
        if results is None:
            lines.append(
                "  results: not computed yet (the server computes them after exposures arrive)"
            )
            return "\n".join(lines)
        final = " (final)" if results.is_final else ""
        lines.append(f"  results as of {results.as_of}{final}")
        if results.srm_p_value is not None:
            lines.append(f"    sample-ratio-mismatch p-value: {results.srm_p_value:.4f}")
        for metric in results.metrics:
            variants = ", ".join(sorted(metric.variants)) or "-"
            lines.append(f"    metric {metric.metric_id}: variants [{variants}]")
        return "\n".join(lines)


def build_status(
    admin: FlagsmithAdminPort,
    ctx: ExperimentContext,
    environment_key: str,
    experiment_id: int | None,
) -> StatusReport:
    """Find the experiment (active one preferred, else the latest) and fetch its results."""
    experiment = find_experiment(ctx, experiment_id)
    if experiment is None and experiment_id is None and ctx.feature is not None:
        finished = [e for e in ctx.experiments if e.feature_id == ctx.feature.id]
        experiment = max(finished, key=lambda e: e.id, default=None)
    results = admin.get_experiment_results(environment_key, experiment.id) if experiment else None
    return StatusReport(experiment, results, ctx.warehouse.problem)


# -- execution --------------------------------------------------------------------


class ExperimentExecutor:
    """Applies experiment changes through the admin port."""

    def __init__(
        self,
        admin: FlagsmithAdminPort,
        ctx: ExperimentContext,
        environment_key: str,
        logger: structlog.stdlib.BoundLogger | None = None,
    ) -> None:
        self._admin = admin
        self._ctx = ctx
        self._environment_key = environment_key
        self._log = logger or structlog.get_logger(__name__)
        self._metric: Metric | None = None
        self.experiment: Experiment | None = None

    def apply(self, plan: Plan) -> ApplyResult:
        """Apply ``plan``; stops at the first failed change."""
        return execute_plan(plan, self._apply_change, self._log)

    def _apply_change(self, change: Change) -> None:
        env = self._environment_key
        if isinstance(change, CreateMetric):
            self._metric = self._admin.create_metric(
                env, change.name, change.event, change.aggregation, change.direction
            )
        elif isinstance(change, CreateExperiment):
            self.experiment = self._create_experiment(change)
        elif isinstance(change, StartExperiment):
            self.experiment = self._admin.start_experiment(env, change.experiment_id)
        elif isinstance(change, CompleteExperiment):
            self.experiment = self._admin.complete_experiment(
                env, change.experiment_id, change.decision, change.variant_option_id
            )
        else:
            raise FlagsmithAdminError(f"unknown change kind {change.kind!r}")

    def _create_experiment(self, change: CreateExperiment) -> Experiment:
        feature = self._ctx.feature
        if feature is None:
            raise FlagsmithAdminError("the feature does not exist")
        metric = self._metric or next(
            (m for m in self._ctx.metrics if m.name == change.metric_name), None
        )
        if metric is None:
            raise FlagsmithAdminError(f"metric {change.metric_name!r} is not available")
        option_ids = self._ctx.option_ids_by_key()
        spec = NewExperiment(
            feature_id=feature.id,
            name=change.name,
            hypothesis=change.hypothesis,
            control_value=self._ctx.default_alias,
            rollout_percentage=change.rollout_percentage,
            allocations={option_ids[alias]: pct for alias, pct in change.allocations.items()},
            metrics=(MetricAttachment(metric.id, change.expected_direction),),
        )
        return self._admin.create_experiment(self._environment_key, spec)
