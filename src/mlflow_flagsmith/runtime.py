"""Composition root and lifecycle owner for flag-routed serving."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import TracebackType
from typing import Any, Protocol

import mlflow
import structlog
from mlflow import MlflowClient

from mlflow_flagsmith.adapters.flag_usage import FlagUsageReporter, build_flag_usage_reporter
from mlflow_flagsmith.adapters.flagsmith import (
    FlagsmithConversionRecorder,
    FlagsmithEvaluator,
    FlagsmithExposureRecorder,
    build_flagsmith_client,
)
from mlflow_flagsmith.adapters.mlflow_registry import MlflowModelRegistry
from mlflow_flagsmith.config import RouterSettings
from mlflow_flagsmith.conversions import ConversionStats, ConversionTracker
from mlflow_flagsmith.errors import RuntimeLifecycleError, RuntimeStartupError
from mlflow_flagsmith.ports import ConversionValue, MetadataValue, TraitValue
from mlflow_flagsmith.router import FlagRoutedModel, RoutedPrediction

_MIN_FLUSH_SECONDS = 0.5
"""Floor for the client flush during ``close``.

A refresher that uses up the whole shutdown budget must not leave the event flush with
nothing, or buffered exposures and conversions would be dropped. The price is that the
total time of ``close`` can exceed its budget by at most this much."""


class Router(Protocol):
    """What the runtime needs from a router (``FlagRoutedModel`` satisfies it)."""

    @property
    def ready(self) -> bool:
        """True after the first successful refresh."""
        ...

    def refresh(self) -> None:
        """Re-resolve aliases and swap in a new snapshot."""
        ...

    def predict(
        self,
        identifier: str,
        data: Any,
        traits: Mapping[str, TraitValue] | None = None,
    ) -> RoutedPrediction:
        """Route ``identifier`` and run the model on ``data``."""
        ...


class Closeable(Protocol):
    """A resource that flushes and releases itself, e.g. the ``Flagsmith`` client."""

    def close(self, timeout_seconds: float) -> None:
        """Release the resource, waiting at most ``timeout_seconds`` for pending work."""
        ...


class BackgroundReporter(Closeable, Protocol):
    """A ``Closeable`` with its own sender thread, e.g. ``FlagUsageReporter``."""

    def start(self) -> None:
        """Start the sender thread."""
        ...


@dataclass(frozen=True)
class RuntimeStats:
    """A point-in-time copy of the runtime's counters."""

    conversions: ConversionStats
    refresh_successes: int = 0
    refresh_failures: int = 0


class RouterRuntime:
    """Owns the router, conversion tracking, the background refresher and the client.

    Ownership (goroutine-style): the runtime owns exactly one daemon refresher thread,
    created in ``start`` and joined in ``close``. It is a daemon on purpose: a non-daemon
    thread would be joined by ``threading._shutdown`` before ``atexit`` handlers run, and
    the loop only ends on ``close``, so forgetting ``close`` would hang interpreter exit
    forever. Refreshes are read-only, so being killed at exit is harmless.

    The runtime also owns the ``client`` and the optional ``usage_reporter`` it was given.
    The reporter is started after the first successful refresh and closed before the
    client. ``close`` (or leaving the context manager) is still required: it flushes the
    Flagsmith client, and events still buffered at exit (exposures, conversions, usage
    counts) are lost if it never runs.

    ``start`` runs the first refresh synchronously and raises ``RuntimeStartupError`` if
    it fails, so a server fails fast instead of serving as not-ready forever. A failed
    start leaves the runtime unstarted (retryable); call ``close`` to release the client
    (the context manager does this for you). Later refresh failures are logged and
    counted; the router keeps serving its previous snapshot.

    ``clock`` (keyword-only) exists so tests can drive the shutdown deadline
    deterministically; production code should leave it at ``time.monotonic``.

    Lifecycle transitions are serialised by one lock, so ``close`` blocks while a
    ``start`` is still loading models. ``close`` is idempotent and thread-safe: concurrent
    callers all return only after shutdown has completed.
    """

    def __init__(
        self,
        router: Router,
        tracker: ConversionTracker,
        *,
        client: Closeable | None,
        refresh_interval_seconds: float,
        shutdown_timeout_seconds: float = 10.0,
        events_enabled: bool = True,
        usage_reporter: BackgroundReporter | None = None,
        logger: Any = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if refresh_interval_seconds <= 0:
            raise ValueError("refresh_interval_seconds must be > 0")
        if shutdown_timeout_seconds <= 0:
            raise ValueError("shutdown_timeout_seconds must be > 0")
        self._router = router
        self._tracker = tracker
        self._client = client
        self._interval = refresh_interval_seconds
        self._shutdown_timeout = shutdown_timeout_seconds
        self._events_enabled = events_enabled
        self._usage_reporter = usage_reporter
        self._clock = clock  # only ``close`` reads it, to compute the shutdown deadline
        self._log = logger or structlog.get_logger("mlflow_flagsmith.runtime")
        self._lifecycle_lock = threading.Lock()
        self._state_lock = threading.Lock()  # guards the two flags; never held during I/O
        self._stats_lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._started = False
        self._closed = False
        self._refresh_successes = 0
        self._refresh_failures = 0

    @classmethod
    def from_settings(cls, settings: RouterSettings, *, logger: Any = None) -> RouterRuntime:
        """Build the real Flagsmith client, adapters and router from ``settings``.

        Exposure and conversion recording are wired only when ``enable_events`` is true,
        and flag usage reporting only when ``enable_analytics`` is true. If
        ``mlflow_tracking_uri`` is set it becomes MLflow's process-wide tracking URI,
        because ``models:/`` URIs are loaded through global state. The runtime is not
        started; use ``start()`` or ``with``.
        """
        client = build_flagsmith_client(settings)
        usage: FlagUsageReporter | None = None
        try:
            events = settings.enable_events
            if settings.enable_analytics:
                usage = build_flag_usage_reporter(settings, logger=logger)
            router = FlagRoutedModel(
                FlagsmithEvaluator(client, usage),
                _build_registry(settings),
                model_name=settings.model_name,
                flag_key=settings.flag_key,
                default_alias=settings.default_alias,
                aliases=settings.aliases,
                exposure_recorder=FlagsmithExposureRecorder(client) if events else None,
                logger=logger,
            )
            tracker = ConversionTracker(
                FlagsmithConversionRecorder(client) if events else None, logger=logger
            )
            return cls(
                router,
                tracker,
                client=client,
                refresh_interval_seconds=settings.alias_refresh_interval_seconds,
                shutdown_timeout_seconds=settings.shutdown_timeout_seconds,
                events_enabled=events,
                usage_reporter=usage,
                logger=logger,
            )
        except Exception:
            if usage is not None:
                usage.close(timeout_seconds=settings.shutdown_timeout_seconds)
            client.close(timeout_seconds=settings.shutdown_timeout_seconds)
            raise

    @property
    def ready(self) -> bool:
        """True if started, not closed, and the router has a snapshot."""
        with self._state_lock:
            active = self._started and not self._closed
        return active and self._router.ready

    @property
    def stats(self) -> RuntimeStats:
        """Current counters."""
        with self._stats_lock:
            return RuntimeStats(
                self._tracker.stats, self._refresh_successes, self._refresh_failures
            )

    def start(self) -> None:
        """Perform the first refresh, then start the background refresher.

        Raises:
            RuntimeLifecycleError: if already started or already closed.
            RuntimeStartupError: if the first refresh fails.
        """
        with self._lifecycle_lock:
            with self._state_lock:
                closed, started = self._closed, self._started
            if closed:
                raise RuntimeLifecycleError("runtime is closed")
            if started:
                raise RuntimeLifecycleError("runtime is already started")
            try:
                self._router.refresh()
            except Exception as err:
                self._log.error("runtime_start_failed", error_type=type(err).__name__)
                raise RuntimeStartupError(f"initial model refresh failed: {err}") from err
            self._count_refresh(True)
            if not self._events_enabled:
                self._log.warning(
                    "conversion_tracking_disabled",
                    reason="events are disabled; track_conversion will return False",
                )
            self._thread = threading.Thread(
                target=self._refresh_loop, name="mlflow-flagsmith-refresher", daemon=True
            )
            self._thread.start()
            if self._usage_reporter is not None:
                self._usage_reporter.start()
            with self._state_lock:
                self._started = True
        self._log.info("runtime_started", refresh_interval_seconds=self._interval)

    def close(self, timeout: float | None = None) -> None:
        """Stop the refresher and flush the client. Idempotent and thread-safe.

        Order: (1) refuse new conversions, (2) stop and join the refresher, (3) send the
        remaining usage counts, (4) flush and close the client. A failure in one step is
        logged and does not skip the next.
        ``timeout`` (default: ``shutdown_timeout_seconds``) is a single budget for the whole
        call: the refresher join may use all of it, and the client flush gets whatever
        remains, but never less than ``_MIN_FLUSH_SECONDS``. So the total can exceed the
        budget by at most that floor.
        """
        budget = self._shutdown_timeout if timeout is None else timeout
        deadline = self._clock() + budget
        with self._lifecycle_lock:
            with self._state_lock:
                if self._closed:
                    return
                self._closed = True
            self._tracker.close()
            self._stop_refresher(budget)
            self._close_usage_reporter(max(deadline - self._clock(), _MIN_FLUSH_SECONDS))
            self._close_client(max(deadline - self._clock(), _MIN_FLUSH_SECONDS))
        self._log.info("runtime_closed")

    def predict(
        self,
        identifier: str,
        data: Any,
        traits: Mapping[str, TraitValue] | None = None,
    ) -> RoutedPrediction:
        """Delegate to ``FlagRoutedModel.predict``."""
        return self._router.predict(identifier, data, traits)

    def track_conversion(
        self,
        identifier: str,
        event: str,
        value: ConversionValue | None = None,
        metadata: Mapping[str, MetadataValue] | None = None,
    ) -> bool:
        """Delegate to ``ConversionTracker.track_conversion``."""
        return self._tracker.track_conversion(identifier, event, value, metadata)

    def __enter__(self) -> RouterRuntime:
        try:
            self.start()
        except BaseException:
            self.close()
            raise
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def _count_refresh(self, success: bool) -> None:
        with self._stats_lock:
            if success:
                self._refresh_successes += 1
            else:
                self._refresh_failures += 1

    def _refresh_loop(self) -> None:
        # Runs on the runtime-owned thread until ``_stop`` is set. ``Event.wait`` doubles
        # as the sleep so ``close`` interrupts it immediately.
        while not self._stop.wait(self._interval):
            try:
                self._router.refresh()
            except Exception as err:
                self._count_refresh(False)
                self._log.error(
                    "background_refresh_failed", error_type=type(err).__name__, exc_info=True
                )
            else:
                self._count_refresh(True)

    def _stop_refresher(self, timeout: float) -> None:
        self._stop.set()
        thread = self._thread
        if thread is None or thread is threading.current_thread():
            return
        try:
            thread.join(timeout)
        except Exception:
            self._log.error("refresher_join_failed", exc_info=True)
            return
        if thread.is_alive():
            self._log.warning("refresher_did_not_stop", timeout_seconds=timeout)

    def _close_usage_reporter(self, timeout: float) -> None:
        if self._usage_reporter is None:
            return
        try:
            self._usage_reporter.close(timeout_seconds=timeout)
        except Exception:
            self._log.error("usage_reporter_close_failed", exc_info=True)

    def _close_client(self, timeout: float) -> None:
        if self._client is None:
            return
        try:
            self._client.close(timeout_seconds=timeout)
        except Exception:
            self._log.error("client_close_failed", exc_info=True)


def _build_registry(settings: RouterSettings) -> MlflowModelRegistry:
    if settings.mlflow_tracking_uri:
        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
        return MlflowModelRegistry(MlflowClient(tracking_uri=settings.mlflow_tracking_uri))
    return MlflowModelRegistry()
