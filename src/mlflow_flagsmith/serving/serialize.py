"""Convert model outputs into JSON-native values without logging the contents."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from mlflow_flagsmith.errors import UnserialisablePredictionError

_MAX_DEPTH = 32


def to_jsonable(value: Any, *, _depth: int = 0) -> Any:
    """Return a JSON-native copy of ``value``.

    pandas ``DataFrame`` becomes a list of records, ``Series`` a list. NumPy arrays
    become lists and NumPy scalars become Python scalars. Mappings and sequences are
    walked. Anything else raises ``UnserialisablePredictionError`` carrying only the
    type name.

    Raises:
        UnserialisablePredictionError: if ``value`` (or something nested in it) is not
            a supported shape, a float is non-finite, or the structure is deeper than
            ``_MAX_DEPTH``.
    """
    if _depth > _MAX_DEPTH:
        raise UnserialisablePredictionError("nested")
    if value is None or isinstance(value, str):
        return value
    # bool is a subclass of int; NumPy scalars also subclass the Python numbers,
    # so coerce with the constructor to get a real JSON-native value.
    if isinstance(value, bool):
        return bool(value)
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        number = float(value)
        if not math.isfinite(number):
            raise UnserialisablePredictionError("float")
        return number
    module = type(value).__module__
    if module == "numpy" or module.startswith("numpy."):
        return _from_numpy(value, _depth)
    if module == "pandas" or module.startswith("pandas."):
        return _from_pandas(value, _depth)
    if isinstance(value, Mapping):
        return _from_mapping(value, _depth)
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [to_jsonable(item, _depth=_depth + 1) for item in value]
    raise UnserialisablePredictionError(type(value).__name__)


def _from_numpy(value: Any, depth: int) -> Any:
    shape = getattr(value, "shape", None)
    if shape == () and callable(getattr(value, "item", None)):
        return to_jsonable(value.item(), _depth=depth + 1)
    tolist = getattr(value, "tolist", None)
    if shape is not None and callable(tolist):
        return to_jsonable(tolist(), _depth=depth + 1)
    if callable(getattr(value, "item", None)):
        return to_jsonable(value.item(), _depth=depth + 1)
    raise UnserialisablePredictionError(type(value).__name__)


def _from_pandas(value: Any, depth: int) -> Any:
    name = type(value).__name__
    if name == "DataFrame":
        return to_jsonable(value.to_dict(orient="records"), _depth=depth + 1)
    if name == "Series":
        return to_jsonable(value.tolist(), _depth=depth + 1)
    raise UnserialisablePredictionError(name)


def _from_mapping(value: Mapping[Any, Any], depth: int) -> dict[str, Any]:
    encoded: dict[str, Any] = {}
    for key, item in value.items():
        if not isinstance(key, str):
            raise UnserialisablePredictionError(type(key).__name__)
        encoded[key] = to_jsonable(item, _depth=depth + 1)
    return encoded
