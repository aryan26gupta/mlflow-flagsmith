"""Identity helpers shared by routing and conversion tracking."""

from __future__ import annotations

import hashlib

from mlflow_flagsmith.errors import InvalidIdentityError

MAX_IDENTIFIER_LENGTH = 1000


def identity_hash(identifier: str) -> str:
    """Return a short, non-reversible tag for logging an identifier."""
    return hashlib.sha256(identifier.encode()).hexdigest()[:12]


def validate_identifier(identifier: object) -> str:
    """Return ``identifier`` stripped of surrounding whitespace.

    Raises:
        InvalidIdentityError: if it is not a string, is blank, or is too long.
    """
    if not isinstance(identifier, str):
        raise InvalidIdentityError("identifier must be a string")
    stripped = identifier.strip()
    if not stripped:
        raise InvalidIdentityError("identifier must not be empty")
    if len(stripped) > MAX_IDENTIFIER_LENGTH:
        raise InvalidIdentityError(f"identifier exceeds {MAX_IDENTIFIER_LENGTH} characters")
    return stripped
