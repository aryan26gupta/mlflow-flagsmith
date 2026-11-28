"""Per-app Prometheus metrics.

Counters that the runtime already keeps (conversions, refreshes) are *not* incremented
here. A custom collector reads ``runtime.stats`` at scrape time and reports those
absolute values, so a scrape cannot double-count and the series stay monotonic for as
long as the runtime's own counters do.

Request-path series (predictions, latency, rejections, feedback) are incremented once
per request because the runtime does not count those.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

from prometheus_client import Counter, Histogram
from prometheus_client.core import CounterMetricFamily, GaugeMetricFamily
from prometheus_client.metrics_core import Metric
from prometheus_client.registry import Collector, CollectorRegistry

from mlflow_flagsmith.conversions import ConversionStats
from mlflow_flagsmith.runtime import RuntimeStats
from mlflow_flagsmith.serving.protocols import ServingRuntime

RuntimeLookup = Callable[[], ServingRuntime | None]
FlagLookup = Callable[[], bool]

OTHER_ALIAS = "other"
NO_FALLBACK = "none"

PREDICTIONS = "mlflow_flagsmith_predictions_total"
PREDICTION_LATENCY = "mlflow_flagsmith_prediction_latency_seconds"
PREDICTION_ERRORS = "mlflow_flagsmith_prediction_errors_total"
EXPOSURES = "mlflow_flagsmith_exposures_recorded_total"
REJECTED = "mlflow_flagsmith_requests_rejected_total"
FEEDBACK = "mlflow_flagsmith_feedback_total"
CONVERSIONS_ACCEPTED = "mlflow_flagsmith_conversions_accepted_total"
CONVERSIONS_FAILED = "mlflow_flagsmith_conversions_failed_total"
CONVERSIONS_DROPPED = "mlflow_flagsmith_conversions_dropped_total"
REFRESH_SUCCESSES = "mlflow_flagsmith_refresh_successes_total"
REFRESH_FAILURES = "mlflow_flagsmith_refresh_failures_total"
READY = "mlflow_flagsmith_ready"

# reason label on requests_rejected_total
REASON_OVERLOAD = "overload"
REASON_TOO_LARGE = "too_large"

# result label on feedback_total
FEEDBACK_ACCEPTED = "accepted"
FEEDBACK_NOT_ACCEPTED = "not_accepted"
FEEDBACK_INVALID = "invalid"


def bound_alias(alias: str, allowed: frozenset[str]) -> str:
    """Return ``alias`` when it is one of the configured aliases, otherwise ``other``."""
    if alias in allowed:
        return alias
    return OTHER_ALIAS


@dataclass
class AppMetrics:
    """The request-path collectors, plus the alias allow-list used to bound labels."""

    predictions: Counter
    latency: Histogram
    prediction_errors: Counter
    exposures: Counter
    rejected: Counter
    feedback: Counter
    allowed_aliases: frozenset[str]

    def alias(self, alias: str) -> str:
        """A metric label for ``alias`` with bounded cardinality."""
        return bound_alias(alias, self.allowed_aliases)


def build_metrics(registry: CollectorRegistry, aliases: Iterable[str]) -> AppMetrics:
    """Register the request-path metrics on ``registry`` (never the global registry)."""
    labels = ("alias",)
    return AppMetrics(
        predictions=Counter(
            PREDICTIONS,
            "Predictions that were routed, serialized and returned.",
            labelnames=("alias", "source", "fallback_reason"),
            registry=registry,
        ),
        latency=Histogram(
            PREDICTION_LATENCY,
            "Router-reported prediction latency in seconds.",
            labelnames=labels,
            registry=registry,
        ),
        prediction_errors=Counter(
            PREDICTION_ERRORS,
            "Predictions that failed in the model or could not be serialized.",
            labelnames=labels,
            registry=registry,
        ),
        exposures=Counter(
            EXPOSURES,
            "Predictions whose exposure event was accepted by the recorder.",
            labelnames=labels,
            registry=registry,
        ),
        rejected=Counter(
            REJECTED,
            "Requests rejected before inference (overload or body too large).",
            labelnames=("reason",),
            registry=registry,
        ),
        feedback=Counter(
            FEEDBACK,
            "Feedback requests by outcome (accepted, not_accepted, invalid).",
            labelnames=("result",),
            registry=registry,
        ),
        allowed_aliases=frozenset(aliases),
    )


class RuntimeStatsCollector(Collector):
    """Export ``runtime.stats`` and readiness as they stand at scrape time."""

    def __init__(self, runtime_of: RuntimeLookup, shutting_down_of: FlagLookup) -> None:
        self._runtime_of = runtime_of
        self._shutting_down_of = shutting_down_of

    def collect(self) -> Iterable[Metric]:
        """Yield absolute counter values and the ready gauge."""
        runtime = self._runtime_of()
        stats = runtime.stats if runtime is not None else RuntimeStats(ConversionStats())
        conversions = stats.conversions
        yield _counter(
            CONVERSIONS_ACCEPTED, "Conversions the recorder accepted.", conversions.accepted
        )
        yield _counter(CONVERSIONS_FAILED, "Conversions the recorder rejected.", conversions.failed)
        yield _counter(
            CONVERSIONS_DROPPED,
            "Conversions dropped because events are disabled or the runtime is closed.",
            conversions.dropped,
        )
        yield _counter(
            REFRESH_SUCCESSES, "Alias refreshes that succeeded.", stats.refresh_successes
        )
        yield _counter(REFRESH_FAILURES, "Alias refreshes that failed.", stats.refresh_failures)
        ready = runtime is not None and runtime.ready and not self._shutting_down_of()
        gauge = GaugeMetricFamily(READY, "1 when the server is ready to take traffic, else 0.")
        gauge.add_metric([], 1 if ready else 0)
        yield gauge


def _counter(name: str, documentation: str, value: int) -> CounterMetricFamily:
    metric = CounterMetricFamily(name, documentation)
    metric.add_metric([], value)
    return metric
