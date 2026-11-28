"""Request bodies for the versioned HTTP API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from mlflow_flagsmith.ports import MetadataValue, TraitValue


class PredictRequest(BaseModel):
    """One routed prediction.

    ``inputs`` is forwarded to the pyfunc model unchanged (after the row-count check).
    Hugging Face text-classification pyfunc models accept a list of strings or a
    dataframe-like dict. ``traits`` are scalar Flagsmith identity traits.
    """

    model_config = ConfigDict(extra="forbid")

    identifier: str = Field(min_length=1)
    inputs: Any
    traits: dict[str, TraitValue] | None = None


class FeedbackRequest(BaseModel):
    """One conversion event for an identity that was (or will be) routed."""

    model_config = ConfigDict(extra="forbid")

    identifier: str = Field(min_length=1)
    event: str = Field(min_length=1)
    value: str | int | float | bool | None = None
    metadata: dict[str, MetadataValue] | None = None


def input_rows(inputs: Any) -> int:
    """How many rows ``inputs`` would ask the model to score.

    A list counts as rows. A dataframe-like dict counts as the longest list-valued
    column (a dict of scalars is one logical record and returns 0 here; the body-size
    limit is what bounds it). Anything else is a single value.
    """
    if isinstance(inputs, list):
        return len(inputs)
    if isinstance(inputs, dict):
        lengths = [len(column) for column in inputs.values() if isinstance(column, list)]
        return max(lengths) if lengths else 0
    return 0
