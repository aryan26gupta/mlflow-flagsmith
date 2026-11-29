from __future__ import annotations

from typing import Any
from unittest import mock
from unittest.mock import create_autospec

import pytest
from flagsmith import EventProcessorConfig, Flagsmith
from flagsmith.analytics import DEFAULT_EVENT_API_URL
from flagsmith.models import DefaultFlag, ExperimentMetadata, Flag, Flags

from mlflow_flagsmith.adapters.flagsmith import (
    FlagsmithConversionRecorder,
    FlagsmithEvaluator,
    FlagsmithExposureRecorder,
    build_flagsmith_client,
)
from mlflow_flagsmith.config import RouterSettings
from mlflow_flagsmith.ports import FlagDecision


def _flag(
    *,
    enabled: bool = True,
    value: str = "challenger",
    variant: str | None = "challenger",
    experiment: ExperimentMetadata | None = None,
) -> Flag:
    return Flag(
        enabled=enabled,
        value=value,
        feature_id=1,
        feature_name="routing",
        variant=variant,
        experiment=experiment,
    )


def _client_returning(flag: Flag | DefaultFlag) -> Any:
    client = create_autospec(Flagsmith, instance=True)
    flags = create_autospec(Flags, instance=True)
    flags.get_flag.return_value = flag
    client.get_identity_flags.return_value = flags
    return client


EXPERIMENT_IN = ExperimentMetadata(id=7, name="exp", in_experiment=True)
EXPERIMENT_OUT = ExperimentMetadata(id=8, name="exp", in_experiment=False)


@pytest.mark.parametrize(
    ("flag", "expected"),
    [
        (
            _flag(experiment=EXPERIMENT_IN),
            FlagDecision(True, "challenger", "challenger", True, 7),
        ),
        (
            _flag(experiment=EXPERIMENT_OUT),
            FlagDecision(True, "challenger", "challenger", False, 8),
        ),
        (_flag(), FlagDecision(True, "challenger", "challenger", False, None)),
        (
            _flag(enabled=False, variant=None, value="champion"),
            FlagDecision(False, "champion", None, False, None),
        ),
        (DefaultFlag(enabled=False, value=None), FlagDecision(False, None, None, False, None)),
    ],
)
def test_decision_mapping(flag: Flag | DefaultFlag, expected: FlagDecision) -> None:
    assert (
        FlagsmithEvaluator(_client_returning(flag)).evaluate("routing", "user-1", None) == expected
    )


class RecordingUsage:
    def __init__(self) -> None:
        self.keys: list[str] = []

    def record(self, flag_key: str) -> None:
        self.keys.append(flag_key)


@pytest.mark.parametrize(
    ("flag", "expected_keys"),
    [
        (_flag(), ["routing"]),
        (_flag(enabled=False, variant=None, value="champion"), ["routing"]),
        (DefaultFlag(enabled=False, value=None), []),
    ],
)
def test_evaluate_counts_usage_for_real_flags_only(
    flag: Flag | DefaultFlag, expected_keys: list[str]
) -> None:
    usage = RecordingUsage()
    FlagsmithEvaluator(_client_returning(flag), usage).evaluate("routing", "user-1", None)
    assert usage.keys == expected_keys


def test_evaluate_never_records_exposure() -> None:
    client = _client_returning(_flag(experiment=EXPERIMENT_IN))
    traits = {"plan": "pro"}
    FlagsmithEvaluator(client).evaluate("routing", "user-1", traits)
    client.get_identity_flags.assert_called_once_with("user-1", traits)
    client.get_identity_flags.return_value.get_flag.assert_called_once_with("routing")
    client.get_experiment_flag.assert_not_called()
    client.track_exposure_event.assert_not_called()


def test_recorder_sends_exactly_what_get_experiment_flag_sends() -> None:
    """Mirror ``Flagsmith.get_experiment_flag`` (flagsmith 6.7.0, flagsmith.py:399-405).

    The SDK's own method is run against a stand-in client and the arguments it hands to
    ``track_exposure_event`` are compared with those the recorder sends.
    """
    traits = {"plan": "pro"}
    flag = _flag(experiment=EXPERIMENT_IN)
    sdk_client = mock.Mock(spec=Flagsmith)
    sdk_client._event_processor = object()
    sdk_client.get_identity_flags.return_value = Flags(flags={"routing": flag})
    Flagsmith.get_experiment_flag(sdk_client, "routing", "user-1", traits)

    ours = create_autospec(Flagsmith, instance=True)
    FlagsmithExposureRecorder(ours).record_exposure("routing", "user-1", "challenger", 7, traits)

    sdk_client.track_exposure_event.assert_called_once()
    assert ours.track_exposure_event.call_args == sdk_client.track_exposure_event.call_args
    assert ours.track_exposure_event.call_args.kwargs == {
        "feature_name": "routing",
        "identifier": "user-1",
        "value": "challenger",
        "traits": traits,
        "metadata": {"experiment_id": 7},
    }


def _settings(**overrides: Any) -> RouterSettings:
    values: dict[str, Any] = {
        "flagsmith_environment_key": "ser.key",
        "model_name": "m",
        "flag_key": "f",
        "aliases": ["champion"],
    }
    values.update(overrides)
    return RouterSettings.model_validate(values)


@pytest.mark.parametrize(
    ("overrides", "expected_events", "expected_config"),
    [
        ({}, True, DEFAULT_EVENT_API_URL),
        ({"events_api_url": "https://events.example"}, True, "https://events.example"),
        ({"events_api_url": "https://events.example", "enable_events": False}, False, None),
        ({"enable_events": False}, False, None),
    ],
)
def test_build_client_kwargs(
    overrides: dict[str, Any], expected_events: bool, expected_config: str | None
) -> None:
    settings = _settings(
        flagsmith_api_url="https://flags.example/api/v1/",
        enable_local_evaluation=False,
        environment_refresh_interval_seconds=12.5,
        events_max_buffer_items=50,
        events_flush_interval_seconds=2.5,
        **overrides,
    )
    with mock.patch("mlflow_flagsmith.adapters.flagsmith.Flagsmith") as constructor:
        client = build_flagsmith_client(settings)
    assert client is constructor.return_value
    kwargs = constructor.call_args.kwargs
    assert kwargs["environment_key"] == "ser.key"
    assert kwargs["api_url"] == "https://flags.example/api/v1/"
    assert kwargs["enable_local_evaluation"] is False
    assert kwargs["environment_refresh_interval_seconds"] == 12.5
    assert kwargs["enable_events"] is expected_events
    config = kwargs["event_processor_config"]
    if expected_config is None:
        assert config is None
    else:
        assert isinstance(config, EventProcessorConfig)
        assert config.events_api_url == expected_config
        assert config.max_buffer_items == 50
        assert config.flush_interval_seconds == 2.5


@pytest.mark.parametrize(
    ("value", "metadata", "expected_metadata"),
    [
        (None, None, None),
        (1, {"model": "challenger", "n": 2}, {"model": "challenger", "n": 2}),
        (0.5, {}, {}),
        (True, {"ok": True}, {"ok": True}),
        ("positive", None, None),
    ],
)
def test_conversion_recorder_calls_track_event_with_exact_kwargs(
    value: Any, metadata: Any, expected_metadata: Any
) -> None:
    client = create_autospec(Flagsmith, instance=True)
    FlagsmithConversionRecorder(client).record_conversion("purchase", "user-1", value, metadata)
    client.track_event.assert_called_once_with(
        event="purchase", identifier="user-1", value=value, metadata=expected_metadata
    )


@pytest.mark.parametrize(
    ("value", "expected"),
    [(True, 1), (False, 0), (1, 1), (0, 0), (1.5, 1.5), ("x", "x"), ("true", "true"), (None, None)],
)
def test_conversion_recorder_sends_bools_as_numbers(value: Any, expected: Any) -> None:
    client = create_autospec(Flagsmith, instance=True)
    FlagsmithConversionRecorder(client).record_conversion("e", "u", value, None)
    sent = client.track_event.call_args.kwargs["value"]
    assert sent == expected
    assert type(sent) is type(expected)


def test_conversion_recorder_copies_metadata() -> None:
    client = create_autospec(Flagsmith, instance=True)
    metadata = {"a": 1}
    FlagsmithConversionRecorder(client).record_conversion("e", "u", None, metadata)
    sent = client.track_event.call_args.kwargs["metadata"]
    assert sent == metadata
    assert sent is not metadata


def test_conversion_recorder_propagates_sdk_errors() -> None:
    client = create_autospec(Flagsmith, instance=True)
    client.track_event.side_effect = ValueError("Events must be enabled to track events.")
    with pytest.raises(ValueError, match="Events must be enabled"):
        FlagsmithConversionRecorder(client).record_conversion("e", "u", None, None)
