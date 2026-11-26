"""Validated, failure-isolated conversion tracking for application code.

Kept separate from the router: routing decides *which* model serves a request, while
conversions report *what happened afterwards* and can arrive from a different request,
process stage or thread. The only thing they share is the identity.
"""

from __future__ import annotations

import json
import math
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import structlog

from mlflow_flagsmith.errors import InvalidConversionError
from mlflow_flagsmith.identity import identity_hash, validate_identifier
from mlflow_flagsmith.ports import ConversionRecorder, ConversionValue, MetadataValue

MAX_EVENT_NAME_LENGTH = 128
"""Stricter than the Flagsmith ingestion limit (256) to leave headroom and keep names tidy."""

MAX_STRING_VALUE_BYTES = 128 * 1024
"""Flagsmith ingestion rejects larger event values (``MAX_VALUE_BYTES``)."""

MAX_METADATA_BYTES = 8 * 1024
"""Flagsmith ingestion rejects larger metadata (``MAX_METADATA_BYTES``)."""

_RESERVED_PREFIX = "$"
_SCALAR_TYPES = (str, int, float, bool)


@dataclass(frozen=True)
class ConversionStats:
    """A point-in-time copy of the tracker's counters.

    ``accepted``: handed to the recorder without error (the SDK delivers asynchronously,
    so this is not a delivery guarantee). ``failed``: the recorder raised.
    ``dropped``: not attempted because the tracker is closed or has no recorder.
    """

    accepted: int = 0
    failed: int = 0
    dropped: int = 0


class ConversionTracker:
    """Validates conversion events and hands them to a ``ConversionRecorder``.

    Invalid *caller input* raises ``InvalidConversionError`` / ``InvalidIdentityError``:
    it is a programming error and should be loud. Failures of the *sink* never
    propagate: they are logged (identity hash, event name and error type only), counted,
    and reported as ``False``. Thread-safe.

    With ``recorder=None`` (for example events are disabled) every valid call is
    dropped and returns ``False``. The tracker does not own the recorder's resources.
    """

    def __init__(self, recorder: ConversionRecorder | None, *, logger: Any = None) -> None:
        self._recorder = recorder
        self._log = logger or structlog.get_logger("mlflow_flagsmith.conversions")
        self._lock = threading.Lock()
        self._closed = False
        self._accepted = 0
        self._failed = 0
        self._dropped = 0

    @property
    def closed(self) -> bool:
        """True once ``close`` has been called."""
        with self._lock:
            return self._closed

    @property
    def stats(self) -> ConversionStats:
        """Current counters."""
        with self._lock:
            return ConversionStats(self._accepted, self._failed, self._dropped)

    def close(self) -> None:
        """Refuse all further conversions. Idempotent."""
        with self._lock:
            self._closed = True

    def track_conversion(
        self,
        identifier: str,
        event: str,
        value: ConversionValue | None = None,
        metadata: Mapping[str, MetadataValue] | None = None,
    ) -> bool:
        """Record ``event`` for ``identifier``; return True if the recorder accepted it.

        Raises:
            InvalidIdentityError: if the identifier is empty, too long or not a string.
            InvalidConversionError: if the event name, value or metadata is invalid.
        """
        identifier = validate_identifier(identifier)
        event = _validate_event(event)
        _validate_value(value)
        _validate_metadata(metadata)
        tag = identity_hash(identifier)
        if self._recorder is None or self.closed:
            self._count_dropped()
            self._log.debug("conversion_dropped", identity_hash=tag, conversion_event=event)
            return False
        try:
            self._recorder.record_conversion(event, identifier, value, metadata)
        except Exception as err:
            with self._lock:
                self._failed += 1
            self._log.warning(
                "conversion_recording_failed",
                identity_hash=tag,
                conversion_event=event,
                error_type=type(err).__name__,
            )
            return False
        with self._lock:
            self._accepted += 1
        return True

    def _count_dropped(self) -> None:
        with self._lock:
            self._dropped += 1


def _validate_event(event: object) -> str:
    if not isinstance(event, str):
        raise InvalidConversionError("event must be a string")
    name = event.strip()
    if not name:
        raise InvalidConversionError("event must not be empty")
    if len(name) > MAX_EVENT_NAME_LENGTH:
        raise InvalidConversionError(f"event exceeds {MAX_EVENT_NAME_LENGTH} characters")
    if name.startswith(_RESERVED_PREFIX):
        raise InvalidConversionError(
            f"event must not start with reserved prefix {_RESERVED_PREFIX!r}"
        )
    return name


def _validate_value(value: object) -> None:
    if value is None:
        return
    if not isinstance(value, _SCALAR_TYPES):
        raise InvalidConversionError(
            f"value must be str, int, float or bool, got {type(value).__name__}"
        )
    if isinstance(value, float) and not math.isfinite(value):
        raise InvalidConversionError("value must be a finite number")
    if isinstance(value, str):
        if "\x00" in value:
            raise InvalidConversionError("value must not contain null characters")
        if len(value.encode(errors="replace")) > MAX_STRING_VALUE_BYTES:
            raise InvalidConversionError(f"value exceeds {MAX_STRING_VALUE_BYTES} bytes")


def _validate_metadata(metadata: object) -> None:
    if metadata is None:
        return
    if not isinstance(metadata, Mapping):
        raise InvalidConversionError("metadata must be a mapping")
    for key, item in metadata.items():
        if not isinstance(key, str):
            raise InvalidConversionError("metadata keys must be strings")
        if not isinstance(item, _SCALAR_TYPES):
            raise InvalidConversionError(
                f"metadata value for {key!r} must be a scalar (str, int, float, bool), "
                f"got {type(item).__name__}"
            )
        if isinstance(item, float) and not math.isfinite(item):
            raise InvalidConversionError(f"metadata value for {key!r} must be finite")
    try:
        size = len(json.dumps(metadata, allow_nan=False, ensure_ascii=False).encode())
    except (TypeError, ValueError) as err:
        raise InvalidConversionError(f"metadata is not JSON-serialisable: {err}") from err
    if size > MAX_METADATA_BYTES:
        raise InvalidConversionError(f"metadata exceeds {MAX_METADATA_BYTES} bytes")
