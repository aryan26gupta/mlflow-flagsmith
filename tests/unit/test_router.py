from __future__ import annotations

import logging
import threading
import time
from typing import Any

import pytest
import structlog
from structlog.testing import capture_logs

from mlflow_flagsmith.errors import (
    AliasNotFoundError,
    ConfigurationError,
    InvalidIdentityError,
    ModelLoadError,
    PredictionError,
    RouterNotReadyError,
)
from mlflow_flagsmith.identity import identity_hash
from mlflow_flagsmith.ports import FlagDecision
from mlflow_flagsmith.router import FlagRoutedModel
from mlflow_flagsmith.routing import FallbackReason, RouteSource
from tests.fakes import FakeEvaluator, FakeExposureRecorder, FakeRegistry

QUIET = structlog.make_filtering_bound_logger(logging.CRITICAL)(None, [], {})
FlagDecisionNoVariant = FlagDecision(True, "challenger", None, True, 7)
ALIASES = ["champion", "challenger", "social"]
VERSIONS = {"champion": "1", "challenger": "2", "social": "3"}


def make_router(
    evaluator: FakeEvaluator | None = None,
    registry: FakeRegistry | None = None,
    *,
    refresh: bool = True,
    logger: Any = QUIET,
    recorder: FakeExposureRecorder | None = None,
) -> tuple[FlagRoutedModel, FakeEvaluator, FakeRegistry]:
    evaluator = evaluator or FakeEvaluator({"champion": 70, "challenger": 20, "social": 10})
    registry = registry or FakeRegistry(VERSIONS)
    router = FlagRoutedModel(
        evaluator,
        registry,
        model_name="sentiment-classifier",
        flag_key="routing",
        default_alias="champion",
        aliases=ALIASES,
        exposure_recorder=recorder,
        logger=logger,
    )
    if refresh:
        router.refresh()
    return router, evaluator, registry


def test_default_alias_must_be_listed() -> None:
    with pytest.raises(ConfigurationError):
        FlagRoutedModel(
            FakeEvaluator(),
            FakeRegistry(VERSIONS),
            model_name="m",
            flag_key="f",
            default_alias="missing",
            aliases=ALIASES,
        )


def test_not_ready_before_refresh() -> None:
    router, _, _ = make_router(refresh=False)
    assert router.ready is False
    with pytest.raises(RouterNotReadyError):
        router.predict("user-1", [1])


def test_ready_after_refresh() -> None:
    router, _, _ = make_router()
    assert router.ready is True


def test_failed_first_refresh_stays_not_ready() -> None:
    registry = FakeRegistry(VERSIONS)
    registry.remove("champion")
    router, _, _ = make_router(registry=registry, refresh=False)
    with pytest.raises(AliasNotFoundError):
        router.refresh()
    assert router.ready is False


def test_predict_returns_routing_details() -> None:
    router, evaluator, _ = make_router(FakeEvaluator({"challenger": 100}))
    result = router.predict("user-1", [1, 2], traits={"plan": "pro"})
    assert result.alias == "challenger"
    assert result.model_version == "2"
    assert result.prediction == {"version": "2", "data": [1, 2]}
    assert result.route.alias == "challenger"
    assert result.source is RouteSource.FLAG
    assert result.fallback_reason is None
    assert result.in_experiment is True
    assert result.latency_ms >= 0
    assert evaluator.calls == [("routing", "user-1", {"plan": "pro"})]


def test_identifier_is_stripped_before_evaluation() -> None:
    router, evaluator, _ = make_router()
    router.predict("  user-1  ", None)
    assert evaluator.calls[0][1] == "user-1"


def test_router_adds_no_randomness_of_its_own() -> None:
    """With a deterministic evaluator, the router must return the same alias every time.

    This does NOT test Flagsmith's bucketing (the fake evaluator does its own hashing);
    stickiness and split ratios of the real engine are covered in
    ``test_router_flag_engine.py``.
    """
    router, _, _ = make_router()
    aliases = {router.predict("sticky-user", None).alias for _ in range(1000)}
    assert len(aliases) == 1


def test_kill_switch_routes_to_default() -> None:
    router, _, _ = make_router(FakeEvaluator({"challenger": 100}, enabled=False))
    result = router.predict("user-1", None)
    assert (result.alias, result.source, result.fallback_reason) == (
        "champion",
        RouteSource.FLAG_DISABLED,
        None,
    )


def test_evaluation_error_falls_back() -> None:
    router, _, _ = make_router(FakeEvaluator(error=RuntimeError("flagsmith down")))
    result = router.predict("user-1", None)
    assert result.alias == "champion"
    assert result.source is RouteSource.FALLBACK
    assert result.fallback_reason is FallbackReason.EVALUATION_ERROR
    assert result.in_experiment is False


@pytest.mark.parametrize(
    ("value", "reason", "alias"),
    [
        ("nonexistent", FallbackReason.UNKNOWN_ALIAS, "champion"),
        ('{"alias": "gone"}', FallbackReason.UNKNOWN_ALIAS, "champion"),
        ("", FallbackReason.INVALID_FLAG_VALUE, "champion"),
        ("{broken", FallbackReason.INVALID_FLAG_VALUE, "champion"),
        ({"alias": 5}, FallbackReason.INVALID_FLAG_VALUE, "champion"),
        (42, FallbackReason.INVALID_FLAG_VALUE, "champion"),
    ],
)
def test_bad_values_fall_back(value: object, reason: FallbackReason, alias: str) -> None:
    router, _, _ = make_router(FakeEvaluator({"challenger": 100}, value_override=value))
    result = router.predict("user-1", None)
    assert result.alias == alias
    assert result.source is RouteSource.FALLBACK
    assert result.fallback_reason is reason
    assert result.route.alias == "champion"


def test_json_value_carries_route_options() -> None:
    value = '{"alias": "social", "min_confidence": 0.8, "params": {"k": 1}}'
    router, _, _ = make_router(FakeEvaluator(value_override=value))
    result = router.predict("user-1", None)
    assert result.alias == "social"
    assert result.route.min_confidence == 0.8
    assert result.route.params == {"k": 1}


@pytest.mark.parametrize(
    "identifier",
    ["", "   ", "\n\t", "x" * 1001, None, 5],
)
def test_invalid_identity(identifier: Any) -> None:
    router, evaluator, _ = make_router()
    with pytest.raises(InvalidIdentityError):
        router.predict(identifier, None)
    assert evaluator.calls == []


def test_identifier_at_max_length_is_accepted() -> None:
    router, _, _ = make_router()
    assert router.predict("x" * 1000, None).alias


def test_alias_move_visible_only_after_refresh() -> None:
    router, _, registry = make_router(FakeEvaluator({"champion": 100}))
    assert router.predict("u", None).model_version == "1"
    registry.move("champion", "9")
    assert router.predict("u", None).model_version == "1"
    router.refresh()
    assert router.predict("u", None).model_version == "9"


def test_refresh_reuses_loaded_versions_and_evicts_unreferenced() -> None:
    router, _, registry = make_router()
    assert sorted(registry.loaded) == ["1", "2", "3"]
    router.refresh()
    assert sorted(registry.loaded) == ["1", "2", "3"]
    registry.move("challenger", "4")
    router.refresh()
    assert registry.loaded.count("4") == 1
    assert set(router._read_snapshot().predictors) == {"1", "3", "4"}  # type: ignore[union-attr]  # ready


def test_shared_version_loaded_once() -> None:
    registry = FakeRegistry({"champion": "1", "challenger": "1", "social": "1"})
    _, _, registry = make_router(registry=registry)
    assert registry.loaded == ["1"]


@pytest.mark.parametrize("failure", ["resolve", "load"])
def test_default_alias_failure_keeps_previous_snapshot(failure: str) -> None:
    router, _, registry = make_router(FakeEvaluator({"champion": 100}))
    if failure == "resolve":
        registry.remove("champion")
    else:
        registry.move("champion", "bad")
        registry.load_failures.add("bad")
    expected = AliasNotFoundError if failure == "resolve" else ModelLoadError
    with pytest.raises(expected):
        router.refresh()
    assert router.ready is True
    assert router.predict("u", None).model_version == "1"


def test_never_loaded_alias_failure_is_dropped() -> None:
    router, _, registry = make_router(
        FakeEvaluator({"challenger": 100}), refresh=False, logger=None
    )
    registry.load_failures.add("2")
    with capture_logs() as logs:
        router.refresh()
    failures = [entry for entry in logs if entry["event"] == "alias_refresh_failed"]
    assert [entry["stale"] for entry in failures] == [False]
    result = router.predict("u", None)
    assert result.alias == "champion"
    assert result.fallback_reason is FallbackReason.UNKNOWN_ALIAS


@pytest.mark.parametrize("failure", ["resolve", "load"])
def test_previously_loaded_alias_stays_stale_on_failure(failure: str) -> None:
    router, _, registry = make_router(FakeEvaluator({"challenger": 100}), logger=None)
    if failure == "resolve":
        registry.remove("challenger")
    else:
        registry.move("challenger", "9")
        registry.load_failures.add("9")
    with capture_logs() as logs:
        router.refresh()
    failures = [entry for entry in logs if entry["event"] == "alias_refresh_failed"]
    assert [entry["stale"] for entry in failures] == [True]
    result = router.predict("u", None)
    assert (result.alias, result.model_version, result.source) == (
        "challenger",
        "2",
        RouteSource.FLAG,
    )
    registry.load_failures.clear()
    registry.move("challenger", "5")
    router.refresh()
    assert router.predict("u", None).model_version == "5"


def test_non_default_failure_on_first_refresh_still_ready() -> None:
    registry = FakeRegistry({"champion": "1"})
    router, _, _ = make_router(registry=registry)
    assert router.ready is True


def test_raw_identifier_and_traits_never_logged() -> None:
    raw_identifier = "alice@example.com"
    router, _, _ = make_router(FakeEvaluator({"challenger": 100}), logger=None)
    with capture_logs() as logs:
        router.predict(raw_identifier, "secret-input", traits={"email": "trait-secret"})
    failing, _, _ = make_router(FakeEvaluator(error=RuntimeError("boom")), logger=None)
    with capture_logs() as error_logs:
        failing.predict(raw_identifier, "secret-input", traits={"email": "trait-secret"})
    rendered = repr(logs + error_logs)
    for secret in (raw_identifier, "secret-input", "trait-secret"):
        assert secret not in rendered
    assert identity_hash(raw_identifier) in rendered
    assert len(identity_hash(raw_identifier)) == 12


def test_concurrent_predict_during_refresh() -> None:
    """Predictions and refreshes provably overlap, and every prediction is coherent.

    The refresher swaps in a new version, then waits until some predictor has observed it
    before moving on. So every refresh completes while predictors are running, and several
    distinct champion versions are served, which a no-overlap run cannot do.
    """
    refreshes_needed = 8
    deadline = time.monotonic() + 20
    router, _, registry = make_router(FakeEvaluator({"champion": 50, "challenger": 50}))
    done = threading.Event()
    errors: list[BaseException] = []
    seen_lock = threading.Lock()
    champion_versions_seen: set[str] = set()
    pairs: set[tuple[str, str]] = set()
    refreshes_while_predicting = 0
    running_workers = 0

    def predictor(worker: int) -> None:
        nonlocal running_workers
        with seen_lock:
            running_workers += 1
        try:
            i = 0
            while not done.is_set() and time.monotonic() < deadline:
                result = router.predict(f"w{worker}-{i}", None)
                assert result.prediction["version"] == result.model_version
                with seen_lock:
                    pairs.add((result.alias, result.model_version))
                    if result.alias == "champion":
                        champion_versions_seen.add(result.model_version)
                i += 1
        except BaseException as err:  # surfaced to the main thread
            errors.append(err)
        finally:
            with seen_lock:
                running_workers -= 1

    def observed(version: str) -> bool:
        with seen_lock:
            return version in champion_versions_seen

    def refresher() -> None:
        nonlocal refreshes_while_predicting
        try:
            for n in range(10, 10 + refreshes_needed):
                registry.move("champion", str(n))
                registry.move("challenger", str(n + 1000))
                router.refresh()
                with seen_lock:
                    if running_workers > 0:
                        refreshes_while_predicting += 1
                while not observed(str(n)) and time.monotonic() < deadline:
                    time.sleep(0.001)
        except BaseException as err:  # surfaced to the main thread
            errors.append(err)
        finally:
            done.set()

    workers = [threading.Thread(target=predictor, args=(w,)) for w in range(4)]
    refresh_thread = threading.Thread(target=refresher)
    for thread in workers:
        thread.start()
    refresh_thread.start()
    for thread in [*workers, refresh_thread]:
        thread.join(timeout=30)

    assert not any(t.is_alive() for t in [*workers, refresh_thread])
    assert errors == []
    assert refreshes_while_predicting >= refreshes_needed >= 5
    assert len(champion_versions_seen) > 1
    assert {str(n) for n in range(10, 10 + refreshes_needed)} <= champion_versions_seen
    valid = {("champion", "1"), ("challenger", "2")}
    valid |= {("champion", str(n)) for n in range(10, 10 + refreshes_needed)}
    valid |= {("challenger", str(n + 1000)) for n in range(10, 10 + refreshes_needed)}
    assert pairs <= valid


def test_model_failure_is_wrapped_with_context() -> None:
    router, _, _ = make_router(FakeEvaluator({"challenger": 100}))
    with pytest.raises(PredictionError) as excinfo:
        router.predict("u", "explode")
    assert (excinfo.value.alias, excinfo.value.model_version) == ("challenger", "2")
    assert isinstance(excinfo.value.__cause__, RuntimeError)


def test_routed_prediction_log_is_debug_level() -> None:
    router, _, _ = make_router(logger=None)
    with capture_logs() as logs:
        router.predict("u", None)
    assert [e["log_level"] for e in logs if e["event"] == "routed_prediction"] == ["debug"]


@pytest.mark.parametrize(
    ("evaluator_kwargs", "expected_exposure"),
    [
        ({}, True),
        ({"in_experiment": False}, False),
        ({"experiment_id": None}, False),
        ({"enabled": False}, False),
        ({"value_override": "nonexistent"}, False),
        ({"value_override": "{broken"}, False),
        ({"error": RuntimeError("down")}, False),
    ],
)
def test_exposure_only_for_flag_served_routes(
    evaluator_kwargs: dict[str, Any], expected_exposure: bool
) -> None:
    recorder = FakeExposureRecorder()
    evaluator = FakeEvaluator({"challenger": 100}, **evaluator_kwargs)
    router, _, _ = make_router(evaluator, recorder=recorder)
    result = router.predict("user-1", None, traits={"plan": "pro"})
    assert result.exposure_recorded is expected_exposure
    expected_calls = [("routing", "user-1", "challenger", 7, {"plan": "pro"})]
    assert recorder.calls == (expected_calls if expected_exposure else [])


def test_control_bucket_records_exposure_with_control_variant() -> None:
    recorder = FakeExposureRecorder()
    evaluator = FakeEvaluator({"champion": 100})
    router, _, _ = make_router(evaluator, recorder=recorder)
    result = router.predict("user-1", None)
    assert evaluator.evaluate("routing", "user-1", None).variant_key == "control"
    assert (result.alias, result.source) == (
        "champion",
        RouteSource.FLAG,
    )
    assert result.exposure_recorded is True
    assert recorder.calls == [("routing", "user-1", "control", 7, None)]


def test_exposure_uses_variant_key_when_json_alias_differs() -> None:
    recorder = FakeExposureRecorder()
    evaluator = FakeEvaluator(
        {"challenger": 100},
        value_override='{"alias": "social", "min_confidence": 0.5}',
        variant_override="variant-b",
    )
    router, _, _ = make_router(evaluator, recorder=recorder)
    result = router.predict("user-1", None)
    assert result.alias == "social"
    assert recorder.calls == [("routing", "user-1", "variant-b", 7, None)]


def test_variant_missing_records_nothing() -> None:
    recorder = FakeExposureRecorder()
    evaluator = FakeEvaluator({"challenger": 100})
    evaluator.evaluate = lambda *_: FlagDecisionNoVariant  # type: ignore[method-assign,assignment]  # test stub
    router, _, _ = make_router(evaluator, recorder=recorder)
    assert router.predict("u", None).exposure_recorded is False
    assert recorder.calls == []


def test_fallback_in_experiment_records_nothing() -> None:
    recorder = FakeExposureRecorder()
    evaluator = FakeEvaluator({"challenger": 100}, value_override="gone", in_experiment=True)
    router, _, _ = make_router(evaluator, recorder=recorder)
    result = router.predict("u", None)
    assert result.source is RouteSource.FALLBACK
    assert result.in_experiment is True
    assert recorder.calls == []


def test_no_recorder_means_no_exposure() -> None:
    router, _, _ = make_router(FakeEvaluator({"challenger": 100}))
    assert router.predict("u", None).exposure_recorded is False


def test_recorder_failure_does_not_break_prediction() -> None:
    recorder = FakeExposureRecorder(error=RuntimeError("events down"))
    router, _, _ = make_router(FakeEvaluator({"challenger": 100}), recorder=recorder, logger=None)
    with capture_logs() as logs:
        result = router.predict("user@example.com", None)
    assert result.alias == "challenger"
    assert result.exposure_recorded is False
    warning = next(e for e in logs if e["event"] == "exposure_recording_failed")
    assert warning["log_level"] == "warning"
    assert warning["identity_hash"] == identity_hash("user@example.com")
    assert "user@example.com" not in repr(logs)


def test_prediction_failure_records_nothing() -> None:
    recorder = FakeExposureRecorder()
    router, _, _ = make_router(FakeEvaluator({"challenger": 100}), recorder=recorder)
    with pytest.raises(PredictionError):
        router.predict("u", "explode")
    assert recorder.calls == []
