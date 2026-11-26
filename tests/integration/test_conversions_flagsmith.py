"""Sends one conversion event to a real Flagsmith. Skipped without credentials."""

from __future__ import annotations

import os
import uuid

import pytest

from mlflow_flagsmith.adapters.flagsmith import FlagsmithConversionRecorder, build_flagsmith_client
from mlflow_flagsmith.config import RouterSettings
from mlflow_flagsmith.conversions import ConversionTracker

ENV_KEY = "MLFLOW_FLAGSMITH_FLAGSMITH_ENVIRONMENT_KEY"


@pytest.mark.skipif(not os.environ.get(ENV_KEY), reason=f"{ENV_KEY} is not set")
def test_conversion_is_sent_to_flagsmith() -> None:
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
        assert tracker.track_conversion(identity, "integration_test", 1, {"source": "pytest"})
        client.flush_events()
    finally:
        client.close(timeout_seconds=5)
    assert tracker.stats.accepted == 1
    assert tracker.stats.failed == 0
