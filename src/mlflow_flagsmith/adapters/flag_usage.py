"""Flag usage analytics, sent to Flagsmith off the request path."""

from __future__ import annotations

import threading
from collections import Counter
from typing import Any

import requests
import structlog
from flagsmith.flagsmith import DEFAULT_API_URL

from mlflow_flagsmith.config import RouterSettings

ANALYTICS_PATH = "analytics/flags/"


def build_flag_usage_reporter(settings: RouterSettings, *, logger: Any = None) -> FlagUsageReporter:
    """Create an unstarted reporter for the same API and key as the Flagsmith client."""
    return FlagUsageReporter(
        settings.flagsmith_environment_key.get_secret_value(),
        settings.flagsmith_api_url or DEFAULT_API_URL,
        flush_interval_seconds=settings.analytics_flush_interval_seconds,
        logger=logger,
    )


class FlagUsageReporter:
    """Counts flag evaluations and posts them to Flagsmith's flag analytics endpoint.

    This replaces the SDK's ``enable_analytics``, which posts synchronously from inside
    ``get_flag`` (on the serving thread), mutates its counts without a lock, and is not
    flushed by ``Flagsmith.close``.

    ``record`` only increments a counter under a lock. Sending happens on one daemon
    thread owned by the reporter, created in ``start`` and joined in ``close``, which
    then sends whatever is left. Counts that fail to send are kept for the next attempt;
    the counter holds one entry per flag key, so retries cannot grow it without bound.
    """

    def __init__(
        self,
        environment_key: str,
        api_url: str,
        *,
        flush_interval_seconds: float = 10.0,
        request_timeout_seconds: float = 3.0,
        session: Any = None,
        logger: Any = None,
    ) -> None:
        if flush_interval_seconds <= 0:
            raise ValueError("flush_interval_seconds must be > 0")
        if request_timeout_seconds <= 0:
            raise ValueError("request_timeout_seconds must be > 0")
        self._endpoint = api_url.rstrip("/") + "/" + ANALYTICS_PATH
        self._headers = {"X-Environment-Key": environment_key}
        self._interval = flush_interval_seconds
        self._request_timeout = request_timeout_seconds
        self._session = session if session is not None else requests.Session()
        self._log = logger or structlog.get_logger("mlflow_flagsmith.flag_usage")
        self._counts: Counter[str] = Counter()
        self._counts_lock = threading.Lock()  # never held during I/O
        self._flush_lock = threading.Lock()  # one send at a time
        self._lifecycle_lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._closed = False

    @property
    def endpoint(self) -> str:
        """The analytics URL counts are posted to."""
        return self._endpoint

    def record(self, flag_key: str) -> None:
        """Count one evaluation of ``flag_key``. Dropped once the reporter is closed."""
        with self._counts_lock:
            if not self._closed:
                self._counts[flag_key] += 1

    def start(self) -> None:
        """Start the background sender. Does nothing if started or closed."""
        with self._lifecycle_lock:
            if self._thread is not None or self._closed:
                return
            self._thread = threading.Thread(
                target=self._flush_loop, name="mlflow-flagsmith-flag-usage", daemon=True
            )
            self._thread.start()

    def flush(self, timeout_seconds: float | None = None) -> bool:
        """Send the counts collected so far. Returns False if the send failed.

        Never raises: failures are logged and the counts are kept for the next flush.
        """
        with self._flush_lock:
            with self._counts_lock:
                batch = dict(self._counts)
                self._counts.clear()
            if not batch:
                return True
            timeout = self._request_timeout if timeout_seconds is None else timeout_seconds
            try:
                response = self._session.post(
                    self._endpoint, json=batch, headers=self._headers, timeout=timeout
                )
                response.raise_for_status()
            except Exception as err:
                with self._counts_lock:
                    self._counts.update(batch)
                self._log.warning(
                    "flag_usage_flush_failed",
                    error_type=type(err).__name__,
                    evaluations=sum(batch.values()),
                )
                return False
            return True

    def close(self, timeout_seconds: float) -> None:
        """Stop the sender, send what is left, and release the HTTP session. Idempotent.

        The join waits at most ``timeout_seconds``; the final send is bounded separately by
        ``min(timeout_seconds, request_timeout_seconds)``.
        """
        with self._lifecycle_lock:
            if self._closed:
                return
            self._stop.set()
            thread = self._thread
            if thread is not None and thread is not threading.current_thread():
                thread.join(timeout_seconds)
                if thread.is_alive():
                    self._log.warning("flag_usage_sender_did_not_stop")
            self.flush(min(self._request_timeout, timeout_seconds))
            with self._counts_lock:
                self._closed = True
                self._counts.clear()
            try:
                self._session.close()
            except Exception:
                self._log.error("flag_usage_session_close_failed", exc_info=True)

    def _flush_loop(self) -> None:
        # ``Event.wait`` doubles as the sleep so ``close`` interrupts it immediately.
        while not self._stop.wait(self._interval):
            self.flush()
