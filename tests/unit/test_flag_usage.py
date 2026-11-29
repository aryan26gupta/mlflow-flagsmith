from __future__ import annotations

import logging
import threading
from typing import Any

import pytest
import requests
import structlog
from flagsmith.flagsmith import DEFAULT_API_URL
from structlog.testing import capture_logs

from mlflow_flagsmith.adapters.flag_usage import FlagUsageReporter, build_flag_usage_reporter
from mlflow_flagsmith.config import RouterSettings

QUIET = structlog.make_filtering_bound_logger(logging.CRITICAL)(None, [], {})


class FakeResponse:
    def __init__(self, status_code: int) -> None:
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} error")


class FakeSession:
    """Records posts; ``outcomes`` scripts each response (an int status or an exception)."""

    def __init__(self, *outcomes: int | Exception) -> None:
        self.outcomes = list(outcomes)
        self.posts: list[dict[str, Any]] = []
        self.closed = False
        self.posted = threading.Event()

    def post(self, url: str, *, json: Any, headers: Any, timeout: float) -> FakeResponse:
        self.posts.append({"url": url, "json": json, "headers": headers, "timeout": timeout})
        self.posted.set()
        outcome = self.outcomes.pop(0) if self.outcomes else 200
        if isinstance(outcome, Exception):
            raise outcome
        return FakeResponse(outcome)

    def close(self) -> None:
        self.closed = True


def make_reporter(
    session: FakeSession, *, interval: float = 60, logger: Any = QUIET
) -> FlagUsageReporter:
    return FlagUsageReporter(
        "ser.key",
        "http://flags.example/api/v1/",
        flush_interval_seconds=interval,
        request_timeout_seconds=2,
        session=session,
        logger=logger,
    )


@pytest.mark.parametrize("api_url", ["http://flags.example/api/v1/", "http://flags.example/api/v1"])
def test_endpoint_is_the_analytics_path_under_the_api_url(api_url: str) -> None:
    reporter = FlagUsageReporter("ser.key", api_url, session=FakeSession())
    assert reporter.endpoint == "http://flags.example/api/v1/analytics/flags/"


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"flush_interval_seconds": 0}, "flush_interval_seconds"),
        ({"request_timeout_seconds": -1}, "request_timeout_seconds"),
    ],
)
def test_rejects_non_positive_durations(kwargs: dict[str, float], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        FlagUsageReporter("ser.key", "http://x/api/v1/", session=FakeSession(), **kwargs)


def test_flush_posts_aggregated_counts_and_resets() -> None:
    session = FakeSession()
    reporter = make_reporter(session)
    for key in ["routing", "routing", "other"]:
        reporter.record(key)
    assert reporter.flush() is True
    assert session.posts == [
        {
            "url": "http://flags.example/api/v1/analytics/flags/",
            "json": {"routing": 2, "other": 1},
            "headers": {"X-Environment-Key": "ser.key"},
            "timeout": 2,
        }
    ]
    assert reporter.flush() is True
    assert len(session.posts) == 1


def test_flush_without_counts_sends_nothing() -> None:
    session = FakeSession()
    assert make_reporter(session).flush() is True
    assert session.posts == []


@pytest.mark.parametrize("failure", [500, requests.ConnectionError("down")])
def test_failed_flush_keeps_counts_for_the_next_attempt(failure: int | Exception) -> None:
    session = FakeSession(failure)
    with capture_logs() as logs:
        reporter = make_reporter(session, logger=structlog.get_logger())
        reporter.record("routing")
        assert reporter.flush() is False
    assert logs[0]["event"] == "flag_usage_flush_failed"
    assert logs[0]["evaluations"] == 1
    reporter.record("routing")
    assert reporter.flush() is True
    assert session.posts[-1]["json"] == {"routing": 2}


def test_concurrent_records_are_all_counted() -> None:
    session = FakeSession()
    reporter = make_reporter(session)
    threads = [
        threading.Thread(target=lambda: [reporter.record("routing") for _ in range(500)])
        for _ in range(8)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    reporter.flush()
    assert session.posts[0]["json"] == {"routing": 4000}


def test_background_thread_flushes_on_its_interval() -> None:
    session = FakeSession()
    reporter = make_reporter(session, interval=0.01)
    reporter.start()
    try:
        reporter.record("routing")
        assert session.posted.wait(2)
    finally:
        reporter.close(timeout_seconds=1)
    assert session.posts[0]["json"] == {"routing": 1}


def test_close_sends_the_remainder_and_is_idempotent() -> None:
    session = FakeSession()
    reporter = make_reporter(session)
    reporter.start()
    reporter.record("routing")
    reporter.close(timeout_seconds=1)
    reporter.close(timeout_seconds=1)
    assert [post["json"] for post in session.posts] == [{"routing": 1}]
    assert session.posts[0]["timeout"] == 1
    assert session.closed is True
    assert not any(t.name == "mlflow-flagsmith-flag-usage" for t in threading.enumerate())


def test_records_after_close_are_dropped_and_start_is_a_no_op() -> None:
    session = FakeSession()
    reporter = make_reporter(session)
    reporter.close(timeout_seconds=1)
    reporter.start()
    reporter.record("routing")
    assert reporter.flush() is True
    assert session.posts == []
    assert reporter._thread is None


def test_close_survives_a_failing_session_close() -> None:
    session = FakeSession()

    def explode() -> None:
        raise RuntimeError("boom")

    session.close = explode  # type: ignore[method-assign]
    with capture_logs() as logs:
        make_reporter(session, logger=structlog.get_logger()).close(timeout_seconds=1)
    assert logs[0]["event"] == "flag_usage_session_close_failed"


@pytest.mark.parametrize(
    ("api_url", "expected"),
    [
        (None, DEFAULT_API_URL + "analytics/flags/"),
        ("http://flagsmith:8000/api/v1/", "http://flagsmith:8000/api/v1/analytics/flags/"),
    ],
)
def test_build_uses_the_client_api_and_key(api_url: str | None, expected: str) -> None:
    settings = RouterSettings.model_validate(
        {
            "flagsmith_environment_key": "ser.key",
            "flagsmith_api_url": api_url,
            "model_name": "m",
            "flag_key": "f",
            "aliases": ["champion"],
            "analytics_flush_interval_seconds": 4,
        }
    )
    reporter = build_flag_usage_reporter(settings)
    try:
        assert reporter.endpoint == expected
        assert reporter._headers == {"X-Environment-Key": "ser.key"}
        assert reporter._interval == 4
    finally:
        reporter.close(timeout_seconds=1)
