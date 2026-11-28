"""The slice of ``RouterRuntime`` the HTTP layer depends on."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, Protocol

from mlflow_flagsmith.ports import ConversionValue, MetadataValue, TraitValue
from mlflow_flagsmith.router import RoutedPrediction
from mlflow_flagsmith.runtime import RuntimeStats


class ServingRuntime(Protocol):
    """Lifecycle and inference operations ``create_app`` needs.

    ``RouterRuntime`` satisfies this. Tests supply a fake with the same methods.
    """

    @property
    def ready(self) -> bool:
        """True when the runtime can serve a prediction."""
        ...

    @property
    def stats(self) -> RuntimeStats:
        """Current conversion and refresh counters. Monotonic for the process lifetime."""
        ...

    def start(self) -> None:
        """Load models and start background work. Raise if the first refresh fails."""
        ...

    def close(self, timeout: float | None = None) -> None:
        """Stop background work and flush events. Idempotent."""
        ...

    def predict(
        self,
        identifier: str,
        data: Any,
        traits: Mapping[str, TraitValue] | None = None,
    ) -> RoutedPrediction:
        """Route ``identifier`` and run the model."""
        ...

    def track_conversion(
        self,
        identifier: str,
        event: str,
        value: ConversionValue | None = None,
        metadata: Mapping[str, MetadataValue] | None = None,
    ) -> bool:
        """Record a conversion. ``False`` means declined, not a caller error."""
        ...


RuntimeFactory = Callable[[], ServingRuntime]
