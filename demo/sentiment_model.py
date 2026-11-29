"""Self-contained sentiment pyfunc logged as MLflow model code.

MLflow copies this file into the model artifact and executes it on load under a
private module name. It must not import ``demo`` (or anything else that is not
installed in the serving environment). Per-alias settings arrive as
``model_config``: ``source_model``, ``alias``, and ``tiny``.

``/v1/predict`` forwards ``inputs`` unchanged. This model accepts a list of
strings and returns one ``{"label": "positive" | "negative", "score": float}``
per string. See ``collapse_scores`` for the three-class neutral mapping.
"""

from __future__ import annotations

import math
import re
from typing import Any

import mlflow
import mlflow.pyfunc

# Config ids, used only when the pipeline returns LABEL_* instead of id2label text.
# SST-2 and Siebert are binary (0 negative, 1 positive). cardiffnlp is
# 0 negative, 1 neutral, 2 positive. LABEL_1 is not mapped without a model id.
_LABEL_IDS: dict[str, dict[str, str]] = {
    "distilbert-base-uncased-finetuned-sst-2-english": {
        "label_0": "negative",
        "label_1": "positive",
    },
    "siebert/sentiment-roberta-large-english": {
        "label_0": "negative",
        "label_1": "positive",
    },
    "cardiffnlp/twitter-roberta-base-sentiment-latest": {
        "label_0": "negative",
        "label_1": "neutral",
        "label_2": "positive",
    },
}

_POSITIVE_WORDS = frozenset(
    {
        "amazing",
        "awesome",
        "beautiful",
        "best",
        "delightful",
        "enjoy",
        "excellent",
        "fantastic",
        "good",
        "great",
        "happy",
        "love",
        "wonderful",
    }
)
_NEGATIVE_WORDS = frozenset(
    {
        "awful",
        "bad",
        "boring",
        "disappointing",
        "dull",
        "hate",
        "horrible",
        "poor",
        "sad",
        "terrible",
        "waste",
        "worst",
    }
)
# Extra tokens so the three tiny models are not identical.
_ALIAS_POSITIVE: dict[str, frozenset[str]] = {
    "champion": frozenset(),
    "challenger": frozenset({"decent", "solid"}),
    "social": frozenset({"fire", "goat", "lit"}),
}
_ALIAS_NEGATIVE: dict[str, frozenset[str]] = {
    "champion": frozenset(),
    "challenger": frozenset({"meh", "mid"}),
    "social": frozenset({"cringe", "toxic", "trash"}),
}

_TOKEN = re.compile(r"[a-z0-9']+")


def sentiment_class(raw: str, *, model_id: str | None = None) -> str:
    """Map one pipeline label to ``positive``, ``negative``, or ``neutral``.

    Word labels from the model configs (``POSITIVE``, ``negative``, ``neutral``)
    are matched case-insensitively. ``LABEL_0`` / ``LABEL_1`` / ``LABEL_2`` are
    resolved only through ``model_id``, because LABEL_1 is positive for SST-2 and
    neutral for cardiffnlp.
    """
    text = raw.strip().lower().replace("-", "_").replace(" ", "_")
    mapped = _LABEL_IDS.get(model_id or "", {}).get(text)
    if mapped is not None:
        return mapped
    if text in {"positive", "pos"} or text.endswith("_positive"):
        return "positive"
    if text in {"negative", "neg"} or text.endswith("_negative"):
        return "negative"
    if text in {"neutral", "neu"} or text.endswith("_neutral"):
        return "neutral"
    raise ValueError(f"unrecognised sentiment label {raw!r}")


def collapse_scores(
    scores: list[dict[str, Any]] | tuple[dict[str, Any], ...],
    *,
    model_id: str | None = None,
) -> dict[str, str | float]:
    """Collapse a text-classification score list to one binary record.

    ``label`` is ``positive`` or ``negative``. ``score`` is that class's
    probability as the pipeline reported it. Probabilities are not renormalised
    after neutral is dropped.

    cardiffnlp/twitter-roberta-base-sentiment-latest emits negative, neutral, and
    positive. Neutral is not a feedback label. The binary choice is whichever of
    positive or negative has the higher score, so a mostly-neutral tweet still
    follows the stronger polar class. A tie, including a row that only contains
    neutral, maps to ``negative``. When the polar class is absent its score is
    ``0.0`` (a top-1 neutral result has no positive or negative probability to
    report). The same tie-break is used by the tiny keyword models.
    """
    if not scores:
        raise ValueError("sentiment model returned no scores")
    positive = 0.0
    negative = 0.0
    for item in scores:
        kind = sentiment_class(str(item["label"]), model_id=model_id)
        value = float(item["score"])
        if not math.isfinite(value):
            raise ValueError("sentiment score must be finite")
        if kind == "positive":
            positive += value
        elif kind == "negative":
            negative += value
    if positive > negative:
        return {"label": "positive", "score": positive}
    return {"label": "negative", "score": negative}


def coerce_texts(model_input: Any) -> list[str]:
    """Turn a pyfunc payload into a list of strings.

    Accepts a string, a list of strings, a list of ``{"text": ...}`` records,
    a column dict (``text`` / ``inputs`` / ``sentence``), or a dataframe-like
    object with those columns. ``/v1/predict`` in this demo sends a list of strings.
    """
    if isinstance(model_input, str):
        return [model_input]
    if isinstance(model_input, list):
        texts: list[str] = []
        for item in model_input:
            if isinstance(item, str):
                texts.append(item)
            elif isinstance(item, dict):
                texts.append(_text_from_mapping(item))
            else:
                raise TypeError(f"unsupported input row type {type(item).__name__}")
        return texts
    if isinstance(model_input, dict):
        return _texts_from_columns(model_input)
    columns = getattr(model_input, "columns", None)
    if columns is not None:
        names = [str(name) for name in columns]
        for key in ("text", "inputs", "sentence", "content"):
            if key in names:
                return [str(value) for value in model_input[key].tolist()]
        if len(names) == 1:
            return [str(value) for value in model_input[names[0]].tolist()]
    raise TypeError(f"unsupported model input type {type(model_input).__name__}")


def _text_from_mapping(item: dict[str, Any]) -> str:
    for key in ("text", "inputs", "sentence", "content"):
        value = item.get(key)
        if isinstance(value, str):
            return value
    raise TypeError("input record has no text field")


def _texts_from_columns(model_input: dict[str, Any]) -> list[str]:
    for key in ("text", "inputs", "sentence", "content"):
        column = model_input.get(key)
        if isinstance(column, list):
            return [str(value) for value in column]
        if isinstance(column, str):
            return [column]
    raise TypeError("column input has no text field")


def tiny_sentiment(text: str, *, alias: str) -> dict[str, str | float]:
    """Keyword sentiment. No negation, no downloads.

    Each token in the positive or negative list counts once per occurrence.
    The label is the side with the higher count. Ties, including a sentence
    with no keywords, are ``negative`` (same rule as ``collapse_scores``).
    ``score`` is the winning count divided by the number of keyword hits, or
    ``0.5`` when there are no hits. ``social`` and ``challenger`` add a few
    extra tokens so the three aliases can disagree.
    """
    tokens = _TOKEN.findall(text.lower())
    positive_words = _POSITIVE_WORDS | _ALIAS_POSITIVE.get(alias, frozenset())
    negative_words = _NEGATIVE_WORDS | _ALIAS_NEGATIVE.get(alias, frozenset())
    positive = sum(1 for token in tokens if token in positive_words)
    negative = sum(1 for token in tokens if token in negative_words)
    total = positive + negative
    if total == 0:
        return {"label": "negative", "score": 0.5}
    if positive > negative:
        return {"label": "positive", "score": positive / total}
    return {"label": "negative", "score": negative / total}


def normalize_pipeline_output(
    raw: Any,
    *,
    batch_size: int,
    model_id: str | None = None,
) -> list[dict[str, str | float]]:
    """Normalise one ``pipeline`` return value into one record per input string.

    A single string comes back as a list of class scores. A batch comes back as
    a list of those lists, or as a list of top-1 dicts when ``top_k`` is 1.
    """
    if batch_size < 1:
        return []
    if batch_size == 1 and isinstance(raw, list) and len(raw) == 1 and isinstance(raw[0], list):
        # A one-string call is still a batch. Current transformers returns
        # [[{label, score}, ...]] instead of a flat list of class scores.
        raw = raw[0]
    if batch_size == 1:
        return [collapse_scores(_as_scores(raw), model_id=model_id)]
    if not isinstance(raw, list) or len(raw) != batch_size:
        raise ValueError(f"expected {batch_size} pipeline rows, got {type(raw).__name__}")
    return [collapse_scores(_as_scores(row), model_id=model_id) for row in raw]


def _as_scores(raw: Any) -> list[dict[str, Any]]:
    if isinstance(raw, dict):
        return [raw]
    if isinstance(raw, list) and (not raw or isinstance(raw[0], dict)):
        return raw
    raise TypeError(f"unexpected pipeline row type {type(raw).__name__}")


def _import_pipeline() -> Any:
    try:
        from transformers import pipeline
    except ImportError as err:
        raise RuntimeError(
            "transformers is required for a real sentiment model. "
            "Install the demo extra (mlflow-flagsmith[demo]) or pass --tiny."
        ) from err
    return pipeline


class SentimentModel(mlflow.pyfunc.PythonModel):
    """Binary sentiment over a list of strings.

    ``tiny`` uses :func:`tiny_sentiment`. Otherwise ``load_context`` builds a
    transformers text-classification pipeline for ``source_model``. ``predict``
    calls it with ``top_k=None`` so neutral can be compared with the polar
    classes. Alias settings come from ``context.model_config`` when MLflow loads
    this file; the constructor arguments are for direct unit tests.
    """

    def __init__(
        self,
        source_model: str | None = None,
        alias: str | None = None,
        *,
        tiny: bool = False,
    ) -> None:
        self.source_model = source_model
        self.alias = alias
        self.tiny = tiny
        self._pipeline: Any = None

    def _configure(self, context: Any) -> None:
        config = getattr(context, "model_config", None) if context is not None else None
        if not isinstance(config, dict) or not config:
            return
        self.source_model = str(config["source_model"])
        self.alias = str(config["alias"])
        self.tiny = bool(config["tiny"])

    def load_context(self, context: Any) -> None:
        self._configure(context)
        if self.tiny or self._pipeline is not None:
            return
        pipeline = _import_pipeline()
        # device=-1 is CPU. Class scores are requested at call time (top_k=None).
        self._pipeline = pipeline(
            "sentiment-analysis",
            model=self.source_model,
            device=-1,
        )

    def predict(
        self,
        context: Any,
        model_input: list[str],
        params: dict[str, Any] | None = None,
    ) -> list[dict[str, str | float]]:
        del params
        self._configure(context)
        texts = coerce_texts(model_input)
        if not texts:
            return []
        if self.source_model is None or self.alias is None:
            raise RuntimeError("sentiment model config is missing source_model or alias")
        if self.tiny:
            return [tiny_sentiment(text, alias=self.alias) for text in texts]
        if self._pipeline is None:
            self.load_context(context)
        # top_k=None returns every class so neutral can be compared with the
        # polar scores. truncation keeps long reviews inside the model window.
        raw = self._pipeline(texts, top_k=None, truncation=True)
        if len(texts) == 1 and isinstance(raw, list) and raw and isinstance(raw[0], dict):
            # Some pipeline versions unwrap a one-example batch into class scores.
            return normalize_pipeline_output(raw, batch_size=1, model_id=self.source_model)
        return normalize_pipeline_output(raw, batch_size=len(texts), model_id=self.source_model)


# Required so `log_model(python_model=<this file>)` records the class instead of
# cloudpickling an instance that points back at the demo package.
mlflow.models.set_model(SentimentModel())
