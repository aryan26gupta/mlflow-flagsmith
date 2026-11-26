"""Flagsmith-backed implementation of the ``FlagEvaluator`` port."""

from __future__ import annotations

from collections.abc import Mapping

from flagsmith import EventProcessorConfig, Flagsmith
from flagsmith.models import DefaultFlag, Flag

from mlflow_flagsmith.config import RouterSettings
from mlflow_flagsmith.ports import FlagDecision, TraitValue


class FlagsmithEvaluator:
    """Evaluates flags through a caller-owned ``Flagsmith`` client.

    With ``use_experiments`` the client's ``get_experiment_flag`` is used, which
    records an exposure event; the client must then have events enabled. The
    evaluator does not own the client: call ``client.close()`` at shutdown.
    """

    def __init__(self, client: Flagsmith, use_experiments: bool) -> None:
        self._client = client
        self._use_experiments = use_experiments

    def evaluate(
        self,
        flag_key: str,
        identifier: str,
        traits: Mapping[str, TraitValue] | None,
    ) -> FlagDecision:
        """Evaluate ``flag_key`` for ``identifier`` and map the result to a ``FlagDecision``."""
        flag = self._fetch(flag_key, identifier, traits)
        return _to_decision(flag)

    def _fetch(
        self,
        flag_key: str,
        identifier: str,
        traits: Mapping[str, TraitValue] | None,
    ) -> Flag | DefaultFlag:
        if self._use_experiments:
            return self._client.get_experiment_flag(flag_key, identifier, traits)
        return self._client.get_identity_flags(identifier, traits).get_flag(flag_key)

    def close(self) -> None:
        """Close the underlying client (stops polling and flushes events)."""
        self._client.close()


def _to_decision(flag: Flag | DefaultFlag) -> FlagDecision:
    if not isinstance(flag, Flag):
        return FlagDecision(
            enabled=flag.enabled, value=flag.value, variant_key=None, in_experiment=False
        )
    return FlagDecision(
        enabled=flag.enabled,
        value=flag.value,
        variant_key=flag.variant,
        in_experiment=bool(flag.experiment and flag.experiment.in_experiment),
    )


def build_flagsmith_client(settings: RouterSettings) -> Flagsmith:
    """Create a ``Flagsmith`` client from settings. The caller must ``close()`` it."""
    event_config = (
        EventProcessorConfig(events_api_url=settings.events_api_url)
        if settings.enable_events and settings.events_api_url
        else None
    )
    return Flagsmith(
        environment_key=settings.flagsmith_environment_key.get_secret_value(),
        api_url=settings.flagsmith_api_url,
        enable_local_evaluation=settings.enable_local_evaluation,
        environment_refresh_interval_seconds=settings.environment_refresh_interval_seconds,
        enable_events=settings.enable_events,
        event_processor_config=event_config,
    )
