"""Suite-wide fixtures."""

from __future__ import annotations

import threading
from collections.abc import Iterator

import pytest

_GRACE_SECONDS = 2.0


@pytest.fixture(autouse=True)
def no_thread_leaks() -> Iterator[None]:
    """Fail any test that leaves a thread running that it did not find at the start.

    Threads still finishing after the test body get a short grace join, so a test is
    not failed for a thread that is merely about to exit. The failure message lists the
    names of the threads that survived.
    """
    baseline = set(threading.enumerate())
    yield
    new = [t for t in threading.enumerate() if t not in baseline]
    for thread in new:
        thread.join(timeout=_GRACE_SECONDS)
    leaked = [t.name for t in new if t.is_alive()]
    assert not leaked, f"test leaked threads: {leaked}"
