"""Interfaces the router depends on, so it can be tested without network or MLflow."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol

TraitValue = str | int | float | bool | None

ConversionValue = str | int | float | bool
"""Value of a conversion event; matches what ``Flagsmith.track_event`` accepts."""

MetadataValue = str | int | float | bool
"""A scalar JSON value. Metadata is kept flat on purpose: it is stored as text in the
results warehouse, has a small size cap server-side, and nested structures would make
every sink (Flagsmith today, others later) decide how to flatten them."""


@dataclass(frozen=True)
class FlagDecision:
    """The outcome of evaluating a flag for one identity."""

    enabled: bool
    value: object
    variant_key: str | None
    in_experiment: bool
    experiment_id: int | None = None


class FlagEvaluator(Protocol):
    """Evaluates a feature flag for an identity."""

    def evaluate(
        self,
        flag_key: str,
        identifier: str,
        traits: Mapping[str, TraitValue] | None,
    ) -> FlagDecision:
        """Return the flag decision for ``identifier``."""
        ...


class ExposureRecorder(Protocol):
    """Records that an identity was actually served a variant of an experiment."""

    def record_exposure(
        self,
        flag_key: str,
        identifier: str,
        variant_key: str,
        experiment_id: int,
        traits: Mapping[str, TraitValue] | None,
    ) -> None:
        """Record one exposure."""
        ...


class ConversionRecorder(Protocol):
    """Records an outcome (conversion) event for an identity.

    Implementations may raise; ``ConversionTracker`` is responsible for keeping
    failures out of the serving path.
    """

    def record_conversion(
        self,
        event: str,
        identifier: str,
        value: ConversionValue | None,
        metadata: Mapping[str, MetadataValue] | None,
    ) -> None:
        """Record one conversion event."""
        ...


class Predictor(Protocol):
    """A loaded model."""

    def predict(self, data: Any) -> Any:
        """Run inference."""
        ...


class ModelRegistry(Protocol):
    """Resolves aliases to versions and loads model versions."""

    def resolve_alias(self, model_name: str, alias: str) -> str:
        """Return the version string the alias currently points at."""
        ...

    def load(self, model_name: str, version: str) -> Predictor:
        """Load a model version."""
        ...
