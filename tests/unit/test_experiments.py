from __future__ import annotations

import pytest

from mlflow_flagsmith.admin_models import (
    ExperimentMetricRef,
    ExperimentResults,
    MetricResultSummary,
)
from mlflow_flagsmith.config import AdminSettings
from mlflow_flagsmith.errors import (
    ConfigurationError,
    FlagsmithAdminError,
    InvalidSyncInputError,
)
from mlflow_flagsmith.experiments import (
    CompleteExperiment,
    CreateExperiment,
    CreateMetric,
    CreateRequest,
    ExperimentExecutor,
    StartExperiment,
    build_status,
    plan_complete,
    plan_create,
    plan_start,
    read_experiment_context,
    resolve_allocations,
    resolve_metric,
)
from tests.fake_admin import FakeAdmin

ENV = "env-key"


def settings(**overrides: object) -> AdminSettings:
    base: dict[str, object] = {
        "admin_api_url": "http://x/api/v1",
        "admin_api_key": "k",
        "environment_key": ENV,
        "project_id": 1,
        "model_name": "m",
        "flag_key": "flag",
    }
    return AdminSettings(**{**base, **overrides})  # type: ignore[arg-type]


def request(**overrides: object) -> CreateRequest:
    base: dict[str, object] = {
        "name": "exp",
        "hypothesis": "h",
        "metric_name": "thumbs_up (mean)",
        "event": "thumbs_up",
        "aggregation": "mean",
        "direction": "up",
        "expected_direction": "increase",
        "rollout_percentage": 100.0,
        "weights": {"challenger": 50.0},
    }
    return CreateRequest(**{**base, **overrides})  # type: ignore[arg-type]


def ready_admin(**feature_kwargs: object) -> FakeAdmin:
    admin = FakeAdmin()
    admin.seed_warehouse()
    kwargs: dict[str, object] = {
        "options": (("challenger", "challenger", 0), ("social", "social", 0))
    }
    admin.seed_feature(**{**kwargs, **feature_kwargs})  # type: ignore[arg-type]
    return admin


def ctx_of(admin: FakeAdmin):  # type: ignore[no-untyped-def]
    return read_experiment_context(admin, settings())


def test_plan_create_creates_metric_and_experiment() -> None:
    plan = plan_create(ctx_of(ready_admin()), request())
    assert [type(c) for c in plan.changes] == [CreateMetric, CreateExperiment]
    experiment = plan.changes[1]
    assert isinstance(experiment, CreateExperiment)
    assert dict(experiment.allocations) == {"challenger": 50.0, "social": 0.0}
    assert experiment.control == 50.0
    assert not plan.is_blocked
    assert "0%" in plan.notes[0]


def test_plan_create_reuses_matching_metric() -> None:
    admin = ready_admin()
    admin.create_metric(ENV, "other name", "thumbs_up", "mean", "up")
    plan = plan_create(ctx_of(admin), request())
    assert [type(c) for c in plan.changes] == [CreateExperiment]
    assert plan.drift[0].code == "metric_reused"


def test_plan_create_blocks_on_conflicting_metric_name() -> None:
    admin = ready_admin()
    admin.create_metric(ENV, "thumbs_up (mean)", "other_event", "sum", "up")
    plan = plan_create(ctx_of(admin), request())
    assert plan.is_blocked and "pick another --metric-name" in plan.blockers[0]
    assert not any(isinstance(c, CreateMetric) for c in plan.changes)


def test_plan_create_defaults_weights_to_current_allocations() -> None:
    admin = ready_admin(options=(("challenger", "challenger", 20), ("social", "social", 10)))
    plan = plan_create(ctx_of(admin), request(weights={}))
    assert dict(plan.changes[-1].allocations) == {"challenger": 20.0, "social": 10.0}  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    ("weights", "message"),
    [
        ({}, "all variant weights are 0%"),
        ({"ghost": 10.0}, "do not exist"),
        ({"challenger": 70.0, "social": 40.0}, "> 100"),
    ],
)
def test_plan_create_weight_errors(weights: dict[str, float], message: str) -> None:
    with pytest.raises(InvalidSyncInputError, match=message):
        plan_create(ctx_of(ready_admin()), request(weights=weights))


@pytest.mark.parametrize("pct", [0, -5, 100.5])
def test_plan_create_rejects_bad_rollout_percentage(pct: float) -> None:
    with pytest.raises(InvalidSyncInputError, match="rollout-percentage"):
        plan_create(ctx_of(ready_admin()), request(rollout_percentage=pct))


@pytest.mark.parametrize(
    ("mutate", "fragment"),
    [
        (lambda a: a.warehouses[ENV].clear(), "warehouse is not ready"),
        (lambda a: a.features.clear(), "feature does not exist"),
    ],
)
def test_plan_create_blockers(mutate, fragment: str) -> None:  # type: ignore[no-untyped-def]
    admin = ready_admin()
    mutate(admin)
    plan = plan_create(ctx_of(admin), request())
    assert any(fragment in b for b in plan.blockers)


@pytest.mark.parametrize(
    ("feature_kwargs", "fragment"),
    [
        ({"options": (("challenger", "challenger", 0), (None, "social", 0))}, "no key"),
        ({"options": ()}, "no multivariate options"),
        ({"control": "other"}, "control value"),
        ({"feature_type": "STANDARD"}, "not MULTIVARIATE"),
    ],
)
def test_plan_create_feature_blockers(feature_kwargs: dict[str, object], fragment: str) -> None:
    plan = plan_create(ctx_of(ready_admin(**feature_kwargs)), request())
    assert any(fragment in b for b in plan.blockers)


def test_plan_create_blocks_when_experiment_active() -> None:
    admin = ready_admin()
    admin.seed_experiment(admin.feature_by_name("flag"), "paused")
    plan = plan_create(ctx_of(admin), request())
    assert any("only one active experiment" in b for b in plan.blockers)
    # a completed one does not block
    admin2 = ready_admin()
    admin2.seed_experiment(admin2.feature_by_name("flag"), "completed")
    assert not plan_create(ctx_of(admin2), request()).is_blocked


def test_plan_create_blocks_on_unready_warehouse_status() -> None:
    admin = ready_admin()
    admin.warehouses[ENV].clear()
    admin.seed_warehouse(warehouse_type="flagsmith", config=None, status="pending_connection")
    plan = plan_create(ctx_of(admin), request())
    assert any("silently dropped" in b for b in plan.blockers)


def test_apply_create_start_complete_flow() -> None:
    admin = ready_admin()
    ctx = ctx_of(admin)
    executor = ExperimentExecutor(admin, ctx, ENV)
    assert executor.apply(plan_create(ctx, request())).ok
    spec = admin.last_new_experiment
    keys = {o.key: o.id for o in admin.feature_by_name("flag").options}
    assert dict(spec.allocations) == {keys["challenger"]: 50.0, keys["social"]: 0.0}
    assert spec.control_value == "champion" and spec.rollout_percentage == 100.0
    assert executor.experiment is not None and executor.experiment.status == "created"

    ctx = ctx_of(admin)
    start = plan_start(ctx, None)
    assert [type(c) for c in start.changes] == [StartExperiment]
    assert ExperimentExecutor(admin, ctx, ENV).apply(start).ok
    assert plan_start(ctx_of(admin), None).is_empty  # already running

    ctx = ctx_of(admin)
    complete = plan_complete(ctx, None, "variant", "challenger")
    assert ExperimentExecutor(admin, ctx, ENV).apply(complete).ok
    assert admin.last_decision == ("variant", keys["challenger"])
    assert executor.experiment is not None
    done = plan_complete(ctx_of(admin), executor.experiment.id, "control", None)
    assert done.is_empty  # already completed


def test_apply_create_reuses_existing_metric_without_creating() -> None:
    admin = ready_admin()
    metric = admin.create_metric(ENV, "m", "thumbs_up", "mean", "up")
    ctx = ctx_of(admin)
    assert ExperimentExecutor(admin, ctx, ENV).apply(plan_create(ctx, request())).ok
    assert admin.calls.count("create_metric") == 1  # only the seeding call
    assert admin.last_new_experiment.metrics[0].metric_id == metric.id


def test_plan_start_cases() -> None:
    admin = ready_admin()
    assert plan_start(ctx_of(admin), None).blockers == (
        "no active experiment found; run `experiment create` first",
    )
    feature = admin.feature_by_name("flag")
    done = admin.seed_experiment(feature, "completed")
    assert "completed" in plan_start(ctx_of(admin), done.id).blockers[0]
    paused = admin.seed_experiment(feature, "paused", name="p")
    plan = plan_start(ctx_of(admin), paused.id)
    assert plan.changes == (StartExperiment(paused.id, "p", "paused"),)
    admin.warehouses[ENV].clear()
    assert any("warehouse" in b for b in plan_start(ctx_of(admin), paused.id).blockers)


@pytest.mark.parametrize(
    ("status", "decision", "variant", "kind"),
    [
        ("running", "control", None, "change"),
        ("paused", "disable", None, "change"),
        ("running", "variant", "social", "change"),
        ("created", "control", None, "blocked"),
        ("completed", "control", None, "note"),
    ],
)
def test_plan_complete_by_status(
    status: str, decision: str, variant: str | None, kind: str
) -> None:
    admin = ready_admin()
    experiment = admin.seed_experiment(admin.feature_by_name("flag"), status)
    plan = plan_complete(ctx_of(admin), experiment.id, decision, variant)
    if kind == "change":
        assert isinstance(plan.changes[0], CompleteExperiment)
        assert plan.changes[0].decision == decision
    elif kind == "blocked":
        assert plan.is_blocked and "never started" in plan.blockers[0]
    else:
        assert plan.is_empty and "already completed" in plan.notes[0]


@pytest.mark.parametrize(
    ("decision", "variant", "message"),
    [
        ("variant", None, "requires --variant"),
        ("control", "social", "only valid with"),
        ("nonsense", None, "must be one of"),
        ("variant", "ghost", "not an option"),
    ],
)
def test_plan_complete_input_errors(decision: str, variant: str | None, message: str) -> None:
    admin = ready_admin()
    admin.seed_experiment(admin.feature_by_name("flag"), "running")
    with pytest.raises(InvalidSyncInputError, match=message):
        plan_complete(ctx_of(admin), None, decision, variant)


def test_plan_complete_without_experiment() -> None:
    assert plan_complete(ctx_of(ready_admin()), None, "control", None).is_blocked


def test_describe_texts() -> None:
    assert "serve control" in CompleteExperiment(1, "e", "control", None, None).describe()
    assert "'social'" in CompleteExperiment(1, "e", "variant", "social", 3).describe()
    assert "disable the flag" in CompleteExperiment(1, "e", "disable", None, None).describe()


def test_resolve_metric_prefers_definition_match() -> None:
    admin = ready_admin()
    admin.create_metric(ENV, "a", "e", "sum", "up")
    ctx = ctx_of(admin)
    assert (
        resolve_metric(ctx, name="zzz", event="e", aggregation="sum", direction="up")[0] is not None
    )
    assert resolve_metric(ctx, name="zzz", event="e", aggregation="mean", direction="up") == (
        None,
        None,
    )


def test_resolve_allocations_without_env_state() -> None:
    admin = ready_admin()
    ctx = ctx_of(admin)
    from dataclasses import replace

    with pytest.raises(InvalidSyncInputError, match="all variant weights"):
        resolve_allocations(replace(ctx, env_state=None), {})


def test_status_with_and_without_results() -> None:
    admin = ready_admin()
    feature = admin.feature_by_name("flag")
    assert "No experiment found" in build_status(admin, ctx_of(admin), ENV, None).render()
    experiment = admin.seed_experiment(feature, "running")
    report = build_status(admin, ctx_of(admin), ENV, None)
    assert report.results is None
    assert "not computed yet" in report.render()
    assert report.to_dict()["results"] is None
    admin.results[(ENV, experiment.id)] = ExperimentResults(
        "2026-01-01", False, 0.31234, (MetricResultSummary(1, {"control": {}, "challenger": {}}),)
    )
    text = build_status(admin, ctx_of(admin), ENV, experiment.id).render()
    assert "p-value: 0.3123" in text and "[challenger, control]" in text
    as_dict = build_status(admin, ctx_of(admin), ENV, None).to_dict()
    assert as_dict["results"]["srm_p_value"] == 0.31234  # type: ignore[index]


def test_status_falls_back_to_latest_completed_and_unknown_id() -> None:
    admin = ready_admin()
    feature = admin.feature_by_name("flag")
    old = admin.seed_experiment(feature, "completed", name="old")
    new = admin.seed_experiment(feature, "completed", name="new")
    report = build_status(admin, ctx_of(admin), ENV, None)
    assert report.experiment is not None and report.experiment.id == max(old.id, new.id)
    assert build_status(admin, ctx_of(admin), ENV, 99999).experiment is None


def test_status_render_details() -> None:
    admin = ready_admin()
    feature = admin.feature_by_name("flag")
    experiment = admin.seed_experiment(feature, "completed")
    import dataclasses

    admin.experiments[ENV][0] = dataclasses.replace(
        experiment,
        rollout_decision="control",
        started_at="s",
        ended_at="e",
        metrics=(ExperimentMetricRef(1, "m1", "increase"),),
    )
    admin.warehouses[ENV].clear()
    admin.results[(ENV, experiment.id)] = ExperimentResults("t", True, None, ())
    text = build_status(admin, ctx_of(admin), ENV, None).render()
    assert "rollout decision: control" in text and "metrics: m1" in text
    assert "(final)" in text and "warehouse" in text


def test_context_errors() -> None:
    with pytest.raises(FlagsmithAdminError, match="belongs to project 9"):
        read_experiment_context(FakeAdmin(project_id=9), settings())
    with pytest.raises(ConfigurationError, match="MODEL_NAME"):
        read_experiment_context(FakeAdmin(), settings(model_name=None))


def test_executor_failures() -> None:
    admin = ready_admin()
    ctx = ctx_of(admin)
    plan = plan_create(ctx, request())
    admin.fail_on["create_experiment"] = FlagsmithAdminError("409", status_code=409)
    result = ExperimentExecutor(admin, ctx, ENV).apply(plan)
    assert not result.ok and [c.kind for c in result.applied] == ["create_metric"]

    from mlflow_flagsmith.planning import Change, Plan

    class Mystery(Change):
        pass

    assert "unknown change kind" in str(
        ExperimentExecutor(admin, ctx, ENV).apply(Plan(changes=(Mystery(),))).error
    )
    from dataclasses import replace

    no_feature = ExperimentExecutor(admin, replace(ctx, feature=None), ENV)
    assert "does not exist" in str(no_feature.apply(Plan(changes=(plan.changes[1],))).error)
    missing_metric = ExperimentExecutor(admin, replace(ctx, metrics=()), ENV)
    assert "not available" in str(missing_metric.apply(Plan(changes=(plan.changes[1],))).error)
