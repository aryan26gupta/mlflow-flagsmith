"""In-memory fakes for the router's ports."""

from __future__ import annotations

import hashlib
import threading
from collections.abc import Mapping
from typing import Any

from mlflow_flagsmith.conversions import ConversionStats
from mlflow_flagsmith.errors import AliasNotFoundError, ModelLoadError
from mlflow_flagsmith.ports import ConversionValue, FlagDecision, MetadataValue, TraitValue
from mlflow_flagsmith.router import RoutedPrediction
from mlflow_flagsmith.routing import FallbackReason, RouteConfig, RouteSource
from mlflow_flagsmith.runtime import RuntimeStats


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


class FakeRouter:
    """Router stand-in with a shared call log and controllable refresh behaviour."""

    def __init__(
        self,
        call_log: list[str] | None = None,
        *,
        fail_calls: set[int] | None = None,
        block: threading.Event | None = None,
    ) -> None:
        self.call_log = call_log if call_log is not None else []
        self.fail_calls = fail_calls or set()
        self.block = block
        self.entered = threading.Event()
        self.refresh_calls = 0
        self.refreshed = threading.Event()
        self.refreshed_target = 0
        self.is_ready = False
        self.predictions: list[tuple[str, Any, Mapping[str, TraitValue] | None]] = []
        self._lock = threading.Lock()

    @property
    def ready(self) -> bool:
        return self.is_ready

    def expect_refreshes(self, count: int) -> threading.Event:
        """Return an event set once ``refresh`` has been called ``count`` times."""
        with self._lock:
            self.refreshed_target = count
            self.refreshed.clear()
            if self.refresh_calls >= count:
                self.refreshed.set()
        return self.refreshed

    def refresh(self) -> None:
        with self._lock:
            self.refresh_calls += 1
            call = self.refresh_calls
        self.call_log.append(f"refresh:{call}")
        if self.block is not None and call > 1:
            self.entered.set()
            self.block.wait(timeout=10)
        try:
            if call in self.fail_calls:
                raise RuntimeError(f"refresh {call} failed")
            self.is_ready = True
        finally:
            with self._lock:
                if self.refresh_calls >= self.refreshed_target:
                    self.refreshed.set()

    def predict(
        self, identifier: str, data: Any, traits: Mapping[str, TraitValue] | None = None
    ) -> Any:
        self.predictions.append((identifier, data, traits))
        return "prediction"


class FakeClient:
    """Closeable that records when and how it was closed."""

    def __init__(
        self,
        call_log: list[str] | None = None,
        *,
        error: Exception | None = None,
        on_close: Any = None,
    ) -> None:
        self.call_log = call_log if call_log is not None else []
        self.error = error
        self.on_close = on_close
        self.close_calls: list[float] = []

    def close(self, timeout_seconds: float) -> None:
        self.close_calls.append(timeout_seconds)
        self.call_log.append("client_close")
        if self.on_close is not None:
            self.on_close()
        if self.error is not None:
            raise self.error


class FakeClock:
    """A clock that returns scripted readings (the last one repeats) and signals the first read.

    Lets a test decide exactly how much "time" passed between two reads without sleeping.
    """

    def __init__(self, *readings: float) -> None:
        self._readings = list(readings) or [0.0]
        self._index = 0
        self._lock = threading.Lock()
        self.first_read = threading.Event()

    def __call__(self) -> float:
        with self._lock:
            value = self._readings[min(self._index, len(self._readings) - 1)]
            self._index += 1
        self.first_read.set()
        return value


class FakeServingRuntime:
    """``ServingRuntime`` stand-in for the HTTP layer.

    ``block`` pauses inside ``predict`` so a test can fill ``max_in_flight``.
    ``entered`` is set once ``entered_target`` predictions are inside that pause.
    ``close`` is idempotent in effect (``ready`` stays false) but every call is counted.
    """

    def __init__(
        self,
        *,
        prediction: Any = "positive",
        alias: str = "champion",
        model_version: str = "3",
        source: RouteSource = RouteSource.FLAG,
        fallback_reason: FallbackReason | None = None,
        in_experiment: bool = True,
        exposure_recorded: bool = True,
        latency_ms: float = 4.0,
        error: Exception | None = None,
        conversion_result: bool = True,
        conversion_error: Exception | None = None,
        fail_start: BaseException | None = None,
        block: threading.Event | None = None,
        entered: threading.Event | None = None,
        entered_target: int = 1,
        stats: RuntimeStats | None = None,
    ) -> None:
        self.prediction = prediction
        self.alias = alias
        self.model_version = model_version
        self.source = source
        self.fallback_reason = fallback_reason
        self.in_experiment = in_experiment
        self.exposure_recorded = exposure_recorded
        self.latency_ms = latency_ms
        self.error = error
        self.conversion_result = conversion_result
        self.conversion_error = conversion_error
        self.fail_start = fail_start
        self.block = block
        self.entered = entered or threading.Event()
        self.entered_target = entered_target
        self._stats = stats or RuntimeStats(ConversionStats())
        self._ready = False
        self._closed = False
        self._active = 0
        self._lock = threading.Lock()
        self.start_calls = 0
        self.close_calls = 0
        self.predictions: list[tuple[str, Any, Mapping[str, TraitValue] | None]] = []
        self.conversions: list[tuple[str, str, Any, Any]] = []

    @property
    def ready(self) -> bool:
        return self._ready and not self._closed

    @property
    def stats(self) -> RuntimeStats:
        return self._stats

    @stats.setter
    def stats(self, value: RuntimeStats) -> None:
        self._stats = value

    def start(self) -> None:
        self.start_calls += 1
        if self.fail_start is not None:
            raise self.fail_start
        self._ready = True

    def close(self, timeout: float | None = None) -> None:
        del timeout
        self.close_calls += 1
        self._closed = True
        self._ready = False

    def predict(
        self, identifier: str, data: Any, traits: Mapping[str, TraitValue] | None = None
    ) -> RoutedPrediction:
        self.predictions.append((identifier, data, traits))
        with self._lock:
            self._active += 1
            if self._active >= self.entered_target:
                self.entered.set()
        try:
            if self.block is not None and not self.block.wait(timeout=10):
                raise TimeoutError("predict block timed out")
            if self.error is not None:
                raise self.error
            return RoutedPrediction(
                alias=self.alias,
                model_version=self.model_version,
                prediction=self.prediction,
                route=RouteConfig(alias=self.alias if self.alias.strip() else "champion"),
                source=self.source,
                fallback_reason=self.fallback_reason,
                in_experiment=self.in_experiment,
                exposure_recorded=self.exposure_recorded,
                latency_ms=self.latency_ms,
            )
        finally:
            with self._lock:
                self._active -= 1

    def track_conversion(
        self,
        identifier: str,
        event: str,
        value: ConversionValue | None = None,
        metadata: Mapping[str, MetadataValue] | None = None,
    ) -> bool:
        if self.conversion_error is not None:
            raise self.conversion_error
        self.conversions.append((identifier, event, value, metadata))
        if self._closed:
            return False
        return self.conversion_result
