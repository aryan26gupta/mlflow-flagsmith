"""HTTP serving for flag-routed predictions.

Importing this package requires the optional ``serve`` extra. The rest of
``mlflow_flagsmith`` imports without it.
"""

from __future__ import annotations

from mlflow_flagsmith.serving._require import require_serve_extra

require_serve_extra()

from mlflow_flagsmith.serving.app import create_app  # noqa: E402
from mlflow_flagsmith.serving.protocols import RuntimeFactory, ServingRuntime  # noqa: E402

__all__ = ["RuntimeFactory", "ServingRuntime", "create_app"]
