"""Flagsmith-backed implementations of the evaluator, exposure and conversion ports."""

from __future__ import annotations

from collections.abc import Mapping

from flagsmith import EventProcessorConfig, Flagsmith
from flagsmith.models import DefaultFlag, Flag

from mlflow_flagsmith.config import RouterSettings
from mlflow_flagsmith.ports import (
    ConversionValue,
    FlagDecision,
    FlagUsageRecorder,
    MetadataValue,
    TraitValue,
)


class FlagsmithEvaluator:
    """Evaluates flags through a caller-owned ``Flagsmith`` client without side effects.

    Evaluation never records an exposure; pair it with ``FlagsmithExposureRecorder``
    so exposures are only recorded for the variant the router actually served.
    The evaluator does not own the client: call ``client.close()`` at shutdown.

    If ``usage_recorder`` is given, each evaluation of a flag that exists in Flagsmith
    is counted for its usage analytics. SDK default flags are not counted.
    """

    def __init__(self, client: Flagsmith, usage_recorder: FlagUsageRecorder | None = None) -> None:
        self._client = client
        self._usage_recorder = usage_recorder

    def evaluate(
        self,
        flag_key: str,
        identifier: str,
        traits: Mapping[str, TraitValue] | None,
    ) -> FlagDecision:
        """Evaluate ``flag_key`` for ``identifier`` and map the result to a ``FlagDecision``."""
        flag = self._client.get_identity_flags(identifier, traits).get_flag(flag_key)
        if self._usage_recorder is not None and isinstance(flag, Flag):
            self._usage_recorder.record(flag_key)
        return _to_decision(flag)


class FlagsmithExposureRecorder:
    """Records exposure events through a caller-owned ``Flagsmith`` client.

    The client must have events enabled. Arguments mirror what
    ``Flagsmith.get_experiment_flag`` sends, so results match the SDK's own helper.
    """

    def __init__(self, client: Flagsmith) -> None:
        self._client = client

    def record_exposure(
        self,
        flag_key: str,
        identifier: str,
        variant_key: str,
        experiment_id: int,
        traits: Mapping[str, TraitValue] | None,
    ) -> None:
        """Send one exposure event for ``variant_key`` of experiment ``experiment_id``."""
        self._client.track_exposure_event(
            feature_name=flag_key,
            identifier=identifier,
            value=variant_key,
            traits=traits,
            metadata={"experiment_id": experiment_id},
        )


class FlagsmithConversionRecorder:
    """Records conversion events through a caller-owned ``Flagsmith`` client.

    The client must have events enabled, otherwise ``track_event`` raises
    ``ValueError``. Delivery is buffered, batched and retried by the SDK's own event
    processor; this adapter adds no queue of its own. The client is flushed by
    ``client.close()``, which the caller must run at shutdown.
    """

    def __init__(self, client: Flagsmith) -> None:
        self._client = client

    def record_conversion(
        self,
        event: str,
        identifier: str,
        value: ConversionValue | None,
        metadata: Mapping[str, MetadataValue] | None,
    ) -> None:
        """Send one event named ``event`` for ``identifier``.

        A ``bool`` value is sent as ``1``/``0``: Flagsmith stores ``value`` as text and
        casts it to a number for sum/mean metrics, so ``True`` (stored as ``"true"``)
        would aggregate as 0.
        """
        self._client.track_event(
            event=event,
            identifier=identifier,
            value=_numeric_bool(value),
            metadata=dict(metadata) if metadata is not None else None,
        )


def _numeric_bool(value: ConversionValue | None) -> ConversionValue | None:
    # bool must be checked as such: isinstance(True, int) is True.
    if isinstance(value, bool):
        return int(value)
    return value


def _to_decision(flag: Flag | DefaultFlag) -> FlagDecision:
    if not isinstance(flag, Flag):
        return FlagDecision(
            enabled=flag.enabled, value=flag.value, variant_key=None, in_experiment=False
        )
    experiment = flag.experiment
    return FlagDecision(
        enabled=flag.enabled,
        value=flag.value,
        variant_key=flag.variant,
        in_experiment=bool(experiment and experiment.in_experiment),
        experiment_id=experiment.id if experiment else None,
    )


def build_flagsmith_client(settings: RouterSettings) -> Flagsmith:
    """Create a ``Flagsmith`` client from settings. The caller must ``close()`` it."""
    event_config = _event_processor_config(settings) if settings.enable_events else None
    return Flagsmith(
        environment_key=settings.flagsmith_environment_key.get_secret_value(),
        api_url=settings.flagsmith_api_url,
        enable_local_evaluation=settings.enable_local_evaluation,
        environment_refresh_interval_seconds=settings.environment_refresh_interval_seconds,
        enable_events=settings.enable_events,
        event_processor_config=event_config,
    )


def _event_processor_config(settings: RouterSettings) -> EventProcessorConfig:
    config = EventProcessorConfig(
        max_buffer_items=settings.events_max_buffer_items,
        flush_interval_seconds=settings.events_flush_interval_seconds,
    )
    if settings.events_api_url:
        config.events_api_url = settings.events_api_url
    return config
