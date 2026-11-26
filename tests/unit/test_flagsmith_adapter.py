from __future__ import annotations

from typing import Any
from unittest import mock
from unittest.mock import create_autospec

import pytest
from flagsmith import EventProcessorConfig, Flagsmith
from flagsmith.models import DefaultFlag, ExperimentMetadata, Flag, Flags

from mlflow_flagsmith.adapters.flagsmith import FlagsmithEvaluator, build_flagsmith_client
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


EXPERIMENT_IN = ExperimentMetadata(id=7, name="exp", in_experiment=True)
EXPERIMENT_OUT = ExperimentMetadata(id=7, name="exp", in_experiment=False)


@pytest.mark.parametrize(
    ("flag", "expected"),
    [
        (
            _flag(experiment=EXPERIMENT_IN),
            FlagDecision(True, "challenger", "challenger", True),
        ),
        (
            _flag(experiment=EXPERIMENT_OUT),
            FlagDecision(True, "challenger", "challenger", False),
        ),
        (_flag(), FlagDecision(True, "challenger", "challenger", False)),
        (
            _flag(enabled=False, variant=None, value="champion"),
            FlagDecision(False, "champion", None, False),
        ),
        (DefaultFlag(enabled=False, value=None), FlagDecision(False, None, None, False)),
    ],
)
@pytest.mark.parametrize("use_experiments", [True, False])
def test_decision_mapping(
    flag: Flag | DefaultFlag, expected: FlagDecision, use_experiments: bool
) -> None:
    client = create_autospec(Flagsmith, instance=True)
    client.get_experiment_flag.return_value = flag
    client.get_identity_flags.return_value = (
        Flags(flags={"routing": flag})
        if isinstance(flag, Flag)
        else create_autospec(Flags, instance=True, **{"get_flag.return_value": flag})
    )
    evaluator = FlagsmithEvaluator(client, use_experiments=use_experiments)
    assert evaluator.evaluate("routing", "user-1", None) == expected


def test_experiment_path_records_exposure_via_experiment_flag() -> None:
    client = create_autospec(Flagsmith, instance=True)
    client.get_experiment_flag.return_value = _flag(experiment=EXPERIMENT_IN)
    traits = {"plan": "pro"}
    FlagsmithEvaluator(client, use_experiments=True).evaluate("routing", "user-1", traits)
    client.get_experiment_flag.assert_called_once_with("routing", "user-1", traits)
    client.get_identity_flags.assert_not_called()


def test_plain_path_uses_identity_flags() -> None:
    client = create_autospec(Flagsmith, instance=True)
    flags = create_autospec(Flags, instance=True)
    flags.get_flag.return_value = _flag()
    client.get_identity_flags.return_value = flags
    FlagsmithEvaluator(client, use_experiments=False).evaluate("routing", "user-1", {"a": 1})
    client.get_identity_flags.assert_called_once_with("user-1", {"a": 1})
    flags.get_flag.assert_called_once_with("routing")
    client.get_experiment_flag.assert_not_called()


def test_close_delegates() -> None:
    client = create_autospec(Flagsmith, instance=True)
    FlagsmithEvaluator(client, use_experiments=False).close()
    client.close.assert_called_once_with()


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
        ({}, True, None),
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
