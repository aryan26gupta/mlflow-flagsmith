"""In-memory fakes for the router's ports."""

from __future__ import annotations

import hashlib
import threading
from collections.abc import Mapping
from typing import Any

from mlflow_flagsmith.errors import AliasNotFoundError, ModelLoadError
from mlflow_flagsmith.ports import ConversionValue, FlagDecision, MetadataValue, TraitValue


class FakePredictor:
    """Predictor that echoes its version so tests can tell models apart."""

    def __init__(self, version: str) -> None:
        self.version = version

    def predict(self, data: Any) -> Any:
        if data == "explode":
            raise RuntimeError("model exploded")
        return {"version": self.version, "data": data}


class FakeEvaluator:
    """Deterministic bucketing: sha256(identifier) % 100 against cumulative weights.

    Like the real engine (flagsmith-flag-engine 11.1.2,
    ``flag_engine/segments/evaluator.py`` ~L396-414), identities in the control bucket
    (here: ``control_alias``, whose value is the flag's control value) get the reserved
    variant key ``"control"``; other buckets use the alias as their variant key.
    """

    def __init__(
        self,
        weights: Mapping[str, int] | None = None,
        *,
        enabled: bool = True,
        value_override: object = None,
        error: Exception | None = None,
        in_experiment: bool = True,
        experiment_id: int | None = 7,
        variant_override: str | None = None,
        control_alias: str = "champion",
    ) -> None:
        self.weights = dict(weights or {"champion": 100})
        self.enabled = enabled
        self.value_override = value_override
        self.error = error
        self.in_experiment = in_experiment
        self.experiment_id = experiment_id
        self.variant_override = variant_override
        self.control_alias = control_alias
        self.calls: list[tuple[str, str, Mapping[str, TraitValue] | None]] = []

    def bucket(self, identifier: str) -> str:
        point = int(hashlib.sha256(identifier.encode()).hexdigest(), 16) % 100
        upper = 0
        for alias, weight in self.weights.items():
            upper += weight
            if point < upper:
                return alias
        return next(iter(self.weights))

    def _variant_for(self, alias: str) -> str:
        return "control" if alias == self.control_alias else alias

    def evaluate(
        self,
        flag_key: str,
        identifier: str,
        traits: Mapping[str, TraitValue] | None,
    ) -> FlagDecision:
        self.calls.append((flag_key, identifier, traits))
        if self.error is not None:
            raise self.error
        alias = self.bucket(identifier)
        value = self.value_override if self.value_override is not None else alias
        return FlagDecision(
            enabled=self.enabled,
            value=value,
            variant_key=self.variant_override or self._variant_for(alias),
            in_experiment=self.in_experiment,
            experiment_id=self.experiment_id,
        )


class FakeExposureRecorder:
    """Collects exposures; optionally raises."""

    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.calls: list[tuple[str, str, str, int, Mapping[str, TraitValue] | None]] = []

    def record_exposure(
        self,
        flag_key: str,
        identifier: str,
        variant_key: str,
        experiment_id: int,
        traits: Mapping[str, TraitValue] | None,
    ) -> None:
        if self.error is not None:
            raise self.error
        self.calls.append((flag_key, identifier, variant_key, experiment_id, traits))


class FakeConversionRecorder:
    """Collects conversions; optionally raises."""

    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.calls: list[
            tuple[str, str, ConversionValue | None, Mapping[str, MetadataValue] | None]
        ] = []

    def record_conversion(
        self,
        event: str,
        identifier: str,
        value: ConversionValue | None,
        metadata: Mapping[str, MetadataValue] | None,
    ) -> None:
        if self.error is not None:
            raise self.error
        self.calls.append((event, identifier, value, metadata))


class FakeRegistry:
    """Registry whose alias pointers and failures are mutable from tests."""

    def __init__(self, aliases: Mapping[str, str]) -> None:
        self._lock = threading.Lock()
        self._aliases = dict(aliases)
        self.load_failures: set[str] = set()
        self.loaded: list[str] = []

    def move(self, alias: str, version: str) -> None:
        with self._lock:
            self._aliases[alias] = version

    def remove(self, alias: str) -> None:
        with self._lock:
            self._aliases.pop(alias, None)

    def resolve_alias(self, model_name: str, alias: str) -> str:
        with self._lock:
            try:
                return self._aliases[alias]
            except KeyError as err:
                raise AliasNotFoundError(f"{model_name}@{alias}") from err

    def load(self, model_name: str, version: str) -> FakePredictor:
        if version in self.load_failures:
            raise ModelLoadError(f"{model_name}/{version}")
        with self._lock:
            self.loaded.append(version)
        return FakePredictor(version)
