"""Fail with an actionable message when the serve extra is not installed."""

from __future__ import annotations

_INSTALL = "pip install 'mlflow-flagsmith[serve]'"


def require_serve_extra() -> None:
    """Import the serving dependencies or raise ``ImportError`` naming the extra."""
    try:
        import fastapi  # noqa: F401
        import prometheus_client  # noqa: F401
        import uvicorn  # noqa: F401
    except ImportError as err:
        raise ImportError(
            "mlflow_flagsmith.serving requires the optional 'serve' extra. "
            f"Install it with: {_INSTALL}"
        ) from err
