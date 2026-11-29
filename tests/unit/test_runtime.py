from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from typing import Any
from unittest.mock import create_autospec

import pytest
import structlog
from flagsmith import Flagsmith
from structlog.testing import capture_logs

from mlflow_flagsmith import runtime as runtime_module
from mlflow_flagsmith.adapters.flag_usage import FlagUsageReporter
from mlflow_flagsmith.adapters.flagsmith import FlagsmithExposureRecorder
from mlflow_flagsmith.config import RouterSettings
from mlflow_flagsmith.conversions import ConversionStats, ConversionTracker
from mlflow_flagsmith.errors import RuntimeLifecycleError, RuntimeStartupError
from mlflow_flagsmith.router import FlagRoutedModel
from mlflow_flagsmith.runtime import RouterRuntime, RuntimeStats
from tests.fakes import FakeClient, FakeClock, FakeConversionRecorder, FakeRegistry, FakeRouter

QUIET = structlog.make_filtering_bound_logger(logging.CRITICAL)(None, [], {})
FAST = 0.01


def make_runtime(
    router: FakeRouter | None = None,
    *,
    client: FakeClient | None = None,
    recorder: FakeConversionRecorder | None = None,
    interval: float = 60,
    events_enabled: bool = True,
    logger: Any = QUIET,
    with_client: bool = True,
    clock: Callable[[], float] | None = None,
) -> tuple[RouterRuntime, FakeRouter, FakeClient, FakeConversionRecorder]:
    router = router or FakeRouter()
    client = client or FakeClient()
    recorder = recorder or FakeConversionRecorder()
    tracker = ConversionTracker(recorder if events_enabled else None, logger=logger)
    runtime = RouterRuntime(
        router,
        tracker,
        client=client if with_client else None,
        refresh_interval_seconds=interval,
        shutdown_timeout_seconds=5,
        events_enabled=events_enabled,
        logger=logger,
        **({"clock": clock} if clock else {}),
    )
    return runtime, router, client, recorder


@pytest.mark.parametrize(("interval", "timeout"), [(0, 1), (-1, 1), (1, 0), (1, -5)])
def test_constructor_rejects_non_positive_durations(interval: float, timeout: float) -> None:
    with pytest.raises(ValueError, match="must be > 0"):
        RouterRuntime(
            FakeRouter(),
            ConversionTracker(None),
            client=None,
            refresh_interval_seconds=interval,
            shutdown_timeout_seconds=timeout,
        )


def test_start_refreshes_synchronously_and_becomes_ready() -> None:
    runtime, router, _, _ = make_runtime()
    assert runtime.ready is False
    runtime.start()
    try:
        assert router.refresh_calls == 1
        assert runtime.ready is True
        assert runtime.stats == RuntimeStats(ConversionStats(), refresh_successes=1)
    finally:
        runtime.close()
    assert runtime.ready is False


def test_refresher_thread_is_a_daemon() -> None:
    runtime, _, _, _ = make_runtime()
    with runtime:
        [thread] = [t for t in threading.enumerate() if t.name == "mlflow-flagsmith-refresher"]
        assert thread.daemon is True


def test_background_refresh_runs_repeatedly() -> None:
    runtime, router, _, _ = make_runtime(interval=FAST)
    reached = router.expect_refreshes(4)
    with runtime:
        assert reached.wait(timeout=2)
        assert runtime.stats.refresh_successes >= 4
    calls_at_close = router.refresh_calls
    time.sleep(10 * FAST)
    assert router.refresh_calls == calls_at_close  # the refresher is gone once close returns


def test_refresh_exceptions_do_not_kill_the_loop() -> None:
    router = FakeRouter(fail_calls={2, 3})
    runtime, _, _, _ = make_runtime(router, interval=FAST, logger=structlog.get_logger())
    reached = router.expect_refreshes(5)
    with capture_logs() as logs, runtime:
        assert reached.wait(timeout=2)
        assert runtime.ready
    assert runtime.stats.refresh_failures >= 2
    failures = [e for e in logs if e["event"] == "background_refresh_failed"]
    assert len(failures) >= 2
    assert all(e["error_type"] == "RuntimeError" for e in failures)


def test_failed_first_refresh_raises_and_leaves_runtime_unstarted() -> None:
    router = FakeRouter(fail_calls={1})
    runtime, _, client, _ = make_runtime(router)
    with pytest.raises(RuntimeStartupError, match="initial model refresh failed"):
        runtime.start()
    assert runtime.ready is False
    assert not [t for t in threading.enumerate() if t.name == "mlflow-flagsmith-refresher"]
    runtime.start()  # retryable
    runtime.close()
    assert len(client.close_calls) == 1


def test_context_manager_closes_client_when_start_fails() -> None:
    runtime, _, client, _ = make_runtime(FakeRouter(fail_calls={1}))
    with pytest.raises(RuntimeStartupError), runtime:
        pytest.fail("body must not run")
    assert len(client.close_calls) == 1


def test_context_manager_closes_on_body_error() -> None:
    runtime, _, client, _ = make_runtime()
    with pytest.raises(KeyError), runtime as active:
        assert active is runtime
        assert runtime.ready
        raise KeyError("boom")
    assert len(client.close_calls) == 1
    assert runtime.ready is False


def test_start_twice_and_start_after_close_raise() -> None:
    runtime, router, _, _ = make_runtime()
    runtime.start()
    with pytest.raises(RuntimeLifecycleError, match="already started"):
        runtime.start()
    runtime.close()
    with pytest.raises(RuntimeLifecycleError, match="closed"):
        runtime.start()
    assert router.refresh_calls == 1


def test_close_ordering_is_tracker_then_refresher_then_client() -> None:
    log: list[str] = []
    observed: dict[str, Any] = {}
    holder: dict[str, RouterRuntime] = {}

    def on_close() -> None:
        runtime = holder["runtime"]
        observed["conversion_accepted_at_client_close"] = runtime.track_conversion("u", "e")
        observed["refresher_alive"] = any(
            t.name == "mlflow-flagsmith-refresher" for t in threading.enumerate()
        )

    client = FakeClient(log, on_close=on_close)
    runtime, _, _, recorder = make_runtime(FakeRouter(log), client=client, interval=FAST)
    holder["runtime"] = runtime
    runtime.start()
    runtime.close()
    assert observed == {"conversion_accepted_at_client_close": False, "refresher_alive": False}
    assert recorder.calls == []
    assert log[-1] == "client_close"
    assert log.count("client_close") == 1


@pytest.mark.parametrize(("timeout", "expected"), [(None, 5), (1.5, 1.5)])
def test_close_uses_default_and_explicit_budget(timeout: float | None, expected: float) -> None:
    runtime, _, client, _ = make_runtime(clock=FakeClock(0.0))  # no time passes
    runtime.start()
    runtime.close(timeout=timeout)
    runtime.close(timeout=99)  # already closed: ignored
    assert client.close_calls == [expected]


def test_close_is_idempotent_and_works_without_start() -> None:
    runtime, _, client, _ = make_runtime()
    runtime.close()
    runtime.close()
    assert len(client.close_calls) == 1


def test_concurrent_close_closes_once_and_waits_for_completion() -> None:
    """Every concurrent closer must block until the one doing the work has finished."""
    entered, gate, finished = threading.Event(), threading.Event(), threading.Event()

    def on_close() -> None:
        entered.set()
        gate.wait(timeout=5)
        finished.set()

    client = FakeClient(on_close=on_close)
    runtime, _, _, _ = make_runtime(client=client, interval=FAST)
    runtime.start()
    count = 8
    about_to_close = threading.Barrier(count + 1)  # closers plus this thread
    returned: list[bool] = []  # finished.is_set() at the moment each close() returned
    returned_lock = threading.Lock()

    def closer() -> None:
        about_to_close.wait(timeout=5)
        runtime.close()
        with returned_lock:
            returned.append(finished.is_set())

    pool = [threading.Thread(target=closer, name=f"closer-{i}") for i in range(count)]
    for thread in pool:
        thread.start()
    about_to_close.wait(timeout=5)
    assert entered.wait(timeout=5)  # one closer is inside client.close(), parked on the gate
    time.sleep(0.2)  # give the other closers ample time to (wrongly) return early
    with returned_lock:
        assert returned == [], "a closer returned before shutdown had finished"
    gate.set()
    for thread in pool:
        thread.join(timeout=5)
    assert returned == [True] * count
    assert len(client.close_calls) == 1


def test_tracking_after_close_returns_false() -> None:
    runtime, _, _, recorder = make_runtime()
    with runtime:
        assert runtime.track_conversion("u", "purchase", 1, {"k": "v"}) is True
    assert runtime.track_conversion("u", "purchase") is False
    assert recorder.calls == [("purchase", "u", 1, {"k": "v"})]
    assert runtime.stats.conversions == ConversionStats(accepted=1, dropped=1)


def test_predict_delegates_to_router() -> None:
    runtime, router, _, _ = make_runtime()
    with runtime:
        assert runtime.predict("u", "text", {"plan": "pro"}) == "prediction"
    assert router.predictions == [("u", "text", {"plan": "pro"})]


def test_refresher_join_timeout_logs_warning_and_still_closes_client() -> None:
    release = threading.Event()
    router = FakeRouter(block=release)
    runtime, _, client, _ = make_runtime(router, interval=FAST, logger=structlog.get_logger())
    runtime.start()
    assert router.entered.wait(timeout=2)
    try:
        with capture_logs() as logs:
            runtime.close(timeout=0.05)
        assert [e["event"] for e in logs if e["log_level"] == "warning"] == [
            "refresher_did_not_stop"
        ]
        assert client.close_calls == [runtime_module._MIN_FLUSH_SECONDS]
    finally:
        release.set()


@pytest.mark.parametrize(
    ("elapsed_in_join", "expected_flush_budget"),
    [
        (0.0, 1.0),  # join was instant: the flush gets the whole budget
        (0.4, 0.6),  # the flush gets exactly what the join left over
        (0.9, runtime_module._MIN_FLUSH_SECONDS),  # leftover 0.1 < floor
        (50.0, runtime_module._MIN_FLUSH_SECONDS),  # budget long gone: floor, never negative
    ],
)
def test_close_shares_one_budget_between_join_and_flush(
    elapsed_in_join: float, expected_flush_budget: float
) -> None:
    """The clock is scripted (read 1: deadline, read 2: after the join), so no real waiting."""
    clock = FakeClock(0.0, elapsed_in_join)
    release = threading.Event()
    router = FakeRouter(block=release)
    runtime, _, client, _ = make_runtime(router, interval=FAST, clock=clock)
    runtime.start()
    assert router.entered.wait(timeout=2)
    # Unblock the refresher only once close() is running (it reads the clock first).
    unblocker = threading.Thread(
        target=lambda: (clock.first_read.wait(timeout=5), release.set()), name="unblocker"
    )
    unblocker.start()
    runtime.close(timeout=1.0)
    unblocker.join(timeout=5)
    assert client.close_calls == [pytest.approx(expected_flush_budget)]


def test_client_close_failure_is_logged_not_raised() -> None:
    client = FakeClient(error=RuntimeError("flush failed"))
    runtime, _, _, _ = make_runtime(client=client, logger=structlog.get_logger())
    runtime.start()
    with capture_logs() as logs:
        runtime.close()
    assert [e["event"] for e in logs if e["log_level"] == "error"] == ["client_close_failed"]
    runtime.close()
    assert len(client.close_calls) == 1


def test_runtime_without_client() -> None:
    runtime, _, _, _ = make_runtime(with_client=False)
    with runtime:
        assert runtime.ready


def test_events_disabled_warns_once_and_tracking_returns_false() -> None:
    runtime, _, _, recorder = make_runtime(events_enabled=False, logger=structlog.get_logger())
    with capture_logs() as logs, runtime:
        assert runtime.track_conversion("u", "e") is False
        assert runtime.track_conversion("u", "e") is False
    warnings = [e for e in logs if e["log_level"] == "warning"]
    assert [e["event"] for e in warnings] == ["conversion_tracking_disabled"]
    assert recorder.calls == []
    assert runtime.stats.conversions.dropped == 2


def _settings(**overrides: Any) -> RouterSettings:
    values: dict[str, Any] = {
        "flagsmith_environment_key": "ser.key",
        "model_name": "m",
        "flag_key": "f",
        "aliases": ["champion", "challenger"],
        "alias_refresh_interval_seconds": 7,
        "shutdown_timeout_seconds": 3,
    }
    values.update(overrides)
    return RouterSettings.model_validate(values)


@pytest.fixture
def wired(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    client = create_autospec(Flagsmith, instance=True)
    seen: dict[str, Any] = {"client": client}

    def build_client(settings: RouterSettings) -> Any:
        seen["client_settings"] = settings
        return client

    def build_registry(settings: RouterSettings) -> FakeRegistry:
        seen["registry_settings"] = settings
        return FakeRegistry({"champion": "1", "challenger": "2"})

    monkeypatch.setattr(runtime_module, "build_flagsmith_client", build_client)
    monkeypatch.setattr(runtime_module, "_build_registry", build_registry)
    return seen


def _assert_closed_within_budget(client: Any, budget: float) -> None:
    client.close.assert_called_once()
    assert client.close.call_args.kwargs["timeout_seconds"] == pytest.approx(budget, abs=0.5)


def test_from_settings_wires_collaborators_with_events(wired: dict[str, Any]) -> None:
    settings = _settings()
    runtime = RouterRuntime.from_settings(settings, logger=QUIET)
    client = wired["client"]
    assert wired["client_settings"] is settings
    assert wired["registry_settings"] is settings
    assert runtime._interval == 7
    assert runtime._shutdown_timeout == 3
    assert isinstance(runtime._router, FlagRoutedModel)
    assert isinstance(runtime._router._exposure_recorder, FlagsmithExposureRecorder)
    with runtime:
        assert runtime.ready
        assert runtime.track_conversion("user-1", "purchase", 1, {"k": "v"}) is True
    client.track_event.assert_called_once_with(
        event="purchase", identifier="user-1", value=1, metadata={"k": "v"}
    )
    _assert_closed_within_budget(client, 3)


def test_from_settings_without_events_has_no_recorders(wired: dict[str, Any]) -> None:
    runtime = RouterRuntime.from_settings(_settings(enable_events=False), logger=QUIET)
    assert runtime._router._exposure_recorder is None
    with runtime:
        assert runtime.track_conversion("user-1", "purchase") is False
    wired["client"].track_event.assert_not_called()
    _assert_closed_within_budget(wired["client"], 3)


def test_from_settings_wires_usage_reporter_only_when_analytics_enabled(
    wired: dict[str, Any],
) -> None:
    assert RouterRuntime.from_settings(_settings(), logger=QUIET)._usage_reporter is None
    runtime = RouterRuntime.from_settings(_settings(enable_analytics=True), logger=QUIET)
    reporter = runtime._usage_reporter
    assert isinstance(reporter, FlagUsageReporter)
    assert runtime._router._evaluator._usage_recorder is reporter
    with runtime:
        assert reporter._thread is not None and reporter._thread.is_alive()
    assert not reporter._thread.is_alive()
    assert reporter._closed is True


class FakeUsageReporter:
    def __init__(self, call_log: list[str], *, error: Exception | None = None) -> None:
        self.call_log = call_log
        self.error = error
        self.close_calls: list[float] = []

    def start(self) -> None:
        self.call_log.append("usage_start")

    def close(self, timeout_seconds: float) -> None:
        self.close_calls.append(timeout_seconds)
        self.call_log.append("usage_close")
        if self.error is not None:
            raise self.error


def _runtime_with_usage(
    reporter: FakeUsageReporter, client: FakeClient, router: FakeRouter | None = None
) -> RouterRuntime:
    return RouterRuntime(
        router or FakeRouter(),
        ConversionTracker(None),
        client=client,
        refresh_interval_seconds=60,
        shutdown_timeout_seconds=5,
        usage_reporter=reporter,
        logger=QUIET,
    )


def test_usage_reporter_starts_after_refresh_and_closes_before_client() -> None:
    call_log: list[str] = []
    reporter = FakeUsageReporter(call_log)
    with _runtime_with_usage(reporter, FakeClient(call_log)):
        assert call_log == ["usage_start"]
    assert call_log == ["usage_start", "usage_close", "client_close"]
    assert reporter.close_calls[0] == pytest.approx(5, abs=0.5)


def test_usage_reporter_not_started_when_first_refresh_fails() -> None:
    call_log: list[str] = []
    runtime = _runtime_with_usage(
        FakeUsageReporter(call_log),
        FakeClient(call_log),
        FakeRouter(fail_calls={1}),
    )
    with pytest.raises(RuntimeStartupError):
        runtime.start()
    runtime.close()
    assert call_log == ["usage_close", "client_close"]


def test_failing_usage_reporter_close_still_closes_client() -> None:
    call_log: list[str] = []
    reporter = FakeUsageReporter(call_log, error=RuntimeError("boom"))
    with capture_logs() as logs:
        runtime = RouterRuntime(
            FakeRouter(),
            ConversionTracker(None),
            client=FakeClient(call_log),
            refresh_interval_seconds=60,
            usage_reporter=reporter,
            logger=structlog.get_logger(),
        )
        runtime.close()
    assert call_log == ["usage_close", "client_close"]
    assert any(log["event"] == "usage_reporter_close_failed" for log in logs)


def test_from_settings_closes_client_if_construction_fails(
    wired: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    def explode(settings: RouterSettings) -> None:
        raise RuntimeError("registry unavailable")

    monkeypatch.setattr(runtime_module, "_build_registry", explode)
    with pytest.raises(RuntimeError, match="registry unavailable"):
        RouterRuntime.from_settings(_settings())
    wired["client"].close.assert_called_once_with(timeout_seconds=3)


@pytest.mark.parametrize("uri", [None, "http://mlflow.example:5000"])
def test_build_registry_tracking_uri(monkeypatch: pytest.MonkeyPatch, uri: str | None) -> None:
    set_uri: list[str] = []
    clients: list[str | None] = []
    monkeypatch.setattr(runtime_module.mlflow, "set_tracking_uri", set_uri.append)

    class StubClient:
        def __init__(self, tracking_uri: str | None = None) -> None:
            clients.append(tracking_uri)

    monkeypatch.setattr(runtime_module, "MlflowClient", StubClient)
    monkeypatch.setattr(runtime_module, "MlflowModelRegistry", lambda client=None: client)
    result = runtime_module._build_registry(_settings(mlflow_tracking_uri=uri))
    if uri is None:
        assert result is None
        assert set_uri == [] and clients == []
    else:
        assert isinstance(result, StubClient)
        assert set_uri == [uri] and clients == [uri]
