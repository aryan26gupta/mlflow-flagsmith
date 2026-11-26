"""Interfaces the router depends on, so it can be tested without network or MLflow."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol

TraitValue = str | int | float | bool | None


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
