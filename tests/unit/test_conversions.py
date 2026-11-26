from __future__ import annotations

import logging
import threading
from typing import Any

import pytest
import structlog
from structlog.testing import capture_logs

from mlflow_flagsmith.conversions import (
    MAX_EVENT_NAME_LENGTH,
    MAX_METADATA_BYTES,
    MAX_STRING_VALUE_BYTES,
    ConversionStats,
    ConversionTracker,
)
from mlflow_flagsmith.errors import InvalidConversionError, InvalidIdentityError
from mlflow_flagsmith.identity import MAX_IDENTIFIER_LENGTH, identity_hash
from tests.fakes import FakeConversionRecorder

QUIET = structlog.make_filtering_bound_logger(logging.CRITICAL)(None, [], {})
RAW_ID = "alice@example.com-very-secret"


def make_tracker(
    recorder: FakeConversionRecorder | None = None, logger: Any = QUIET
) -> tuple[ConversionTracker, FakeConversionRecorder]:
    recorder = recorder or FakeConversionRecorder()
    return ConversionTracker(recorder, logger=logger), recorder


@pytest.mark.parametrize(
    ("identifier", "event", "value", "metadata"),
    [
        ("user-1", "purchase", None, None),
        ("user-1", "purchase", 1, {"model": "challenger"}),
        ("user-1", "purchase", 0.5, {}),
        ("user-1", "purchase", True, {"ok": True, "n": 3, "x": 1.5}),
        ("user-1", "feedback", "thumbs_up", None),
        ("user-1", "a" * MAX_EVENT_NAME_LENGTH, None, None),
        ("x" * MAX_IDENTIFIER_LENGTH, "purchase", None, None),
    ],
)
def test_valid_conversions_are_accepted(
    identifier: str, event: str, value: Any, metadata: Any
) -> None:
    tracker, recorder = make_tracker()
    assert tracker.track_conversion(identifier, event, value, metadata) is True
    assert recorder.calls == [(event, identifier, value, metadata)]
    assert tracker.stats == ConversionStats(accepted=1)


def test_identifier_and_event_are_stripped() -> None:
    tracker, recorder = make_tracker()
    assert tracker.track_conversion("  user-1 ", "  purchase\n")
    assert recorder.calls == [("purchase", "user-1", None, None)]


@pytest.mark.parametrize(
    ("identifier", "event", "value", "metadata", "error"),
    [
        ("", "e", None, None, InvalidIdentityError),
        ("   ", "e", None, None, InvalidIdentityError),
        (None, "e", None, None, InvalidIdentityError),
        ("x" * (MAX_IDENTIFIER_LENGTH + 1), "e", None, None, InvalidIdentityError),
        ("u", "", None, None, InvalidConversionError),
        ("u", "  ", None, None, InvalidConversionError),
        ("u", None, None, None, InvalidConversionError),
        ("u", 5, None, None, InvalidConversionError),
        ("u", "$flag_exposure", None, None, InvalidConversionError),
        ("u", " $custom", None, None, InvalidConversionError),
        ("u", "a" * (MAX_EVENT_NAME_LENGTH + 1), None, None, InvalidConversionError),
        ("u", "e", float("nan"), None, InvalidConversionError),
        ("u", "e", float("inf"), None, InvalidConversionError),
        ("u", "e", float("-inf"), None, InvalidConversionError),
        ("u", "e", [1], None, InvalidConversionError),
        ("u", "e", {"a": 1}, None, InvalidConversionError),
        ("u", "e", b"bytes", None, InvalidConversionError),
        ("u", "e", "bad\x00value", None, InvalidConversionError),
        ("u", "e", "x" * (MAX_STRING_VALUE_BYTES + 1), None, InvalidConversionError),
        ("u", "e", None, ["not", "a", "mapping"], InvalidConversionError),
        ("u", "e", None, {1: "x"}, InvalidConversionError),
        ("u", "e", None, {"nested": {"a": 1}}, InvalidConversionError),
        ("u", "e", None, {"list": [1, 2]}, InvalidConversionError),
        ("u", "e", None, {"none": None}, InvalidConversionError),
        ("u", "e", None, {"nan": float("nan")}, InvalidConversionError),
        ("u", "e", None, {"big": "x" * (MAX_METADATA_BYTES + 1)}, InvalidConversionError),
    ],
)
def test_invalid_input_raises_and_never_reaches_recorder(
    identifier: Any, event: Any, value: Any, metadata: Any, error: type[Exception]
) -> None:
    tracker, recorder = make_tracker()
    with pytest.raises(error):
        tracker.track_conversion(identifier, event, value, metadata)
    assert recorder.calls == []
    assert tracker.stats == ConversionStats()


@pytest.mark.parametrize("error", [ValueError("Events must be enabled"), RuntimeError("boom")])
def test_recorder_failure_is_swallowed_counted_and_logged_without_pii(
    error: Exception,
) -> None:
    tracker, _ = make_tracker(FakeConversionRecorder(error=error), logger=structlog.get_logger())
    with capture_logs() as logs:
        accepted = tracker.track_conversion(RAW_ID, "purchase", 42, {"email": "bob@example.com"})
    assert accepted is False
    assert tracker.stats == ConversionStats(failed=1)
    [entry] = [log for log in logs if log["event"] == "conversion_recording_failed"]
    assert entry["log_level"] == "warning"
    assert entry["identity_hash"] == identity_hash(RAW_ID)
    assert entry["conversion_event"] == "purchase"
    assert entry["error_type"] == type(error).__name__
    rendered = repr(logs)
    assert RAW_ID not in rendered
    assert "bob@example.com" not in rendered
    assert "42" not in rendered.replace(identity_hash(RAW_ID), "")


def test_failure_does_not_poison_later_calls() -> None:
    recorder = FakeConversionRecorder(error=RuntimeError("boom"))
    tracker, _ = make_tracker(recorder)
    assert tracker.track_conversion("u", "e") is False
    recorder.error = None
    assert tracker.track_conversion("u", "e") is True
    assert tracker.stats == ConversionStats(accepted=1, failed=1)


def test_after_close_returns_false_and_logs_debug() -> None:
    tracker, recorder = make_tracker(logger=structlog.get_logger())
    tracker.close()
    tracker.close()
    with capture_logs() as logs:
        assert tracker.track_conversion(RAW_ID, "purchase") is False
    assert tracker.closed
    assert recorder.calls == []
    assert tracker.stats == ConversionStats(dropped=1)
    [entry] = logs
    assert entry["log_level"] == "debug"
    assert RAW_ID not in repr(logs)


def test_invalid_input_still_raises_after_close() -> None:
    tracker, _ = make_tracker()
    tracker.close()
    with pytest.raises(InvalidConversionError):
        tracker.track_conversion("u", "$bad")


def test_without_recorder_conversions_are_dropped() -> None:
    tracker = ConversionTracker(None, logger=QUIET)
    assert tracker.track_conversion("u", "e") is False
    assert tracker.stats == ConversionStats(dropped=1)


def test_stats_are_a_frozen_snapshot() -> None:
    tracker, _ = make_tracker()
    before = tracker.stats
    tracker.track_conversion("u", "e")
    assert before == ConversionStats()
    with pytest.raises(AttributeError):
        before.accepted = 5  # type: ignore[misc]


def test_counters_are_exact_under_concurrency() -> None:
    tracker, recorder = make_tracker()
    threads, per_thread = 8, 200

    def work() -> None:
        for _ in range(per_thread):
            tracker.track_conversion("u", "e")

    pool = [threading.Thread(target=work) for _ in range(threads)]
    for thread in pool:
        thread.start()
    for thread in pool:
        thread.join()
    assert tracker.stats.accepted == threads * per_thread
    assert len(recorder.calls) == threads * per_thread
