"""Sends one conversion event to a real Flagsmith. Skipped without credentials.

``Flagsmith.flush_events()`` swallows rejected or refused batches: the SDK only logs them
(loggers ``flagsmith.analytics`` and ``flagsmith.flagsmith``, both children of
``flagsmith``). The test therefore fails on any WARNING or higher from the ``flagsmith``
logger tree during track + flush.

This is a delivery smoke test, not full verification. Querying the event back from the
results store will come with the Docker demo stack.
"""

from __future__ import annotations

import logging
import os
import uuid

import pytest

from mlflow_flagsmith.adapters.flagsmith import FlagsmithConversionRecorder, build_flagsmith_client
from mlflow_flagsmith.config import RouterSettings
from mlflow_flagsmith.conversions import ConversionTracker

ENV_KEY = "MLFLOW_FLAGSMITH_FLAGSMITH_ENVIRONMENT_KEY"


@pytest.mark.skipif(not os.environ.get(ENV_KEY), reason=f"{ENV_KEY} is not set")
def test_conversion_is_sent_to_flagsmith(caplog: pytest.LogCaptureFixture) -> None:
    settings = RouterSettings.model_validate(
        {
            "flagsmith_environment_key": os.environ[ENV_KEY],
            "flagsmith_api_url": os.environ.get("MLFLOW_FLAGSMITH_FLAGSMITH_API_URL"),
            "events_api_url": os.environ.get("MLFLOW_FLAGSMITH_EVENTS_API_URL"),
            "enable_local_evaluation": False,
            "model_name": "sentiment-classifier",
            "flag_key": "sentiment-routing",
            "aliases": ["champion"],
        }
    )
    client = build_flagsmith_client(settings)
    try:
        tracker = ConversionTracker(FlagsmithConversionRecorder(client))
        identity = f"integration-{uuid.uuid4()}"
        with caplog.at_level(logging.WARNING, logger="flagsmith"):
            assert tracker.track_conversion(identity, "integration_test", 1, {"source": "pytest"})
            client.flush_events()
        problems = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
        assert problems == [], f"Flagsmith SDK reported delivery problems: {problems}"
    finally:
        client.close(timeout_seconds=5)
    assert tracker.stats.accepted == 1
    assert tracker.stats.failed == 0
