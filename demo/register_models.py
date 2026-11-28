"""Register sentiment classifiers as MLflow pyfunc versions of one registered model.

``/v1/predict`` forwards ``inputs`` unchanged to ``PyFuncModel.predict``. This demo
sends a list of strings (one sentence per request). Each returned row is
``{"label": "positive" | "negative", "score": float}``, in the same order as the
input strings. A single-column string dataframe is also accepted: MLflow converts
it to ``list[str]`` when the saved signature says so.

cardiffnlp/twitter-roberta-base-sentiment-latest is three-class. See
``collapse_scores`` for how ``neutral`` becomes a binary label.

``--tiny`` logs deterministic keyword models and does not import transformers or
torch. Real registrations lazy-import those libraries inside ``load_context``.

The ``source_model`` tag is the Hugging Face id, or ``tiny:<id>`` for the keyword
stand-in, so a tiny alias does not count as the real model (and the reverse).
Re-running skips an alias whose current version already has that tag.
"""

from __future__ import annotations

import argparse
import math
import os
import re
from typing import Any

import mlflow
import mlflow.pyfunc
from mlflow.exceptions import MlflowException

SOURCE_TAG = "source_model"
TINY_PREFIX = "tiny:"

# alias -> Hugging Face model id
ALIASES: dict[str, str] = {
    "champion": "distilbert-base-uncased-finetuned-sst-2-english",
    "challenger": "siebert/sentiment-roberta-large-english",
    "social": "cardiffnlp/twitter-roberta-base-sentiment-latest",
}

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

_ABSENT = frozenset({"RESOURCE_DOES_NOT_EXIST", "NOT_FOUND", "ENDPOINT_NOT_FOUND"})
_TOKEN = re.compile(r"[a-z0-9']+")


def source_tag(model_id: str, *, tiny: bool) -> str:
    """Tag value stored on the registered model version."""
    if tiny:
        return f"{TINY_PREFIX}{model_id}"
    return model_id


def should_skip_registration(existing_source: str | None, desired_source: str) -> bool:
    """Skip when the alias already points at a version with this ``source_model`` tag."""
    return existing_source == desired_source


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
    transformers text-classification pipeline for ``source_model`` and asks for
    every class score (``top_k=None``) so neutral can be compared with the polar
    classes. The pipeline object is dropped from the pickled state; serving
    rebuilds it in ``load_context``.
    """

    def __init__(self, source_model: str, alias: str, *, tiny: bool) -> None:
        self.source_model = source_model
        self.alias = alias
        self.tiny = tiny
        self._pipeline: Any = None

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state["_pipeline"] = None
        return state

    def load_context(self, context: Any) -> None:
        del context
        if self.tiny or self._pipeline is not None:
            return
        pipeline = _import_pipeline()
        # device=-1 is CPU. top_k=None asks for every class, including neutral.
        self._pipeline = pipeline(
            "sentiment-analysis",
            model=self.source_model,
            truncation=True,
            top_k=None,
            device=-1,
        )

    def predict(
        self,
        context: Any,
        model_input: list[str],
        params: dict[str, Any] | None = None,
    ) -> list[dict[str, str | float]]:
        del context, params
        texts = coerce_texts(model_input)
        if not texts:
            return []
        if self.tiny:
            return [tiny_sentiment(text, alias=self.alias) for text in texts]
        if self._pipeline is None:
            self.load_context(None)
        # A length-1 list is still a batch for the pipeline, which then returns
        # a list of per-example score lists. Pass the raw list either way.
        raw = self._pipeline(texts)
        if len(texts) == 1 and isinstance(raw, list) and raw and isinstance(raw[0], dict):
            # Some pipeline versions unwrap a one-example batch into class scores.
            return normalize_pipeline_output(raw, batch_size=1, model_id=self.source_model)
        return normalize_pipeline_output(raw, batch_size=len(texts), model_id=self.source_model)


def alias_source_tag(client: Any, model_name: str, alias: str) -> str | None:
    """Return the ``source_model`` tag for ``alias``, or ``None`` when it is unset.

    A missing alias is ``None``. The file store reports that as
    ``RESOURCE_DOES_NOT_EXIST``. The tracking server reports it as
    ``INVALID_PARAMETER_VALUE`` with "not found" in the message.
    """
    try:
        version = client.get_model_version_by_alias(model_name, alias)
    except MlflowException as err:
        if _alias_is_absent(err):
            return None
        raise
    return _tag_value(version, SOURCE_TAG)


def _alias_is_absent(err: MlflowException) -> bool:
    code = getattr(err, "error_code", None)
    if code in _ABSENT:
        return True
    return code == "INVALID_PARAMETER_VALUE" and "not found" in str(err).lower()


def _tag_value(version: Any, key: str) -> str | None:
    tags = getattr(version, "tags", None)
    if tags is None:
        return None
    if isinstance(tags, dict):
        value = tags.get(key)
        return None if value is None else str(value)
    for tag in tags:
        if getattr(tag, "key", None) == key:
            return str(tag.value)
    return None


def register_aliases(
    client: Any,
    *,
    model_name: str,
    tiny: bool,
    only: str | None = None,
    log_version: Any = None,
) -> list[str]:
    """Log a version and set the alias unless the source tag already matches.

    Returns the aliases that were skipped.
    """
    if only is not None and only not in ALIASES:
        known = ", ".join(ALIASES)
        raise ValueError(f"unknown alias {only!r}; expected one of {known}")
    skipped: list[str] = []
    writer = log_version or _log_version
    for alias, model_id in ALIASES.items():
        if only is not None and alias != only:
            continue
        desired = source_tag(model_id, tiny=tiny)
        current = alias_source_tag(client, model_name, alias)
        if should_skip_registration(current, desired):
            print(f"skip {alias}: {SOURCE_TAG}={desired} already registered")
            skipped.append(alias)
            continue
        model = SentimentModel(model_id, alias, tiny=tiny)
        version = writer(model, model_name=model_name, alias=alias)
        client.set_model_version_tag(model_name, version, SOURCE_TAG, desired)
        client.set_registered_model_alias(model_name, alias, version)
        print(f"registered {alias} version {version} ({SOURCE_TAG}={desired})")
    return skipped


def _pip_requirements(tiny: bool) -> list[str]:
    if tiny:
        return ["mlflow>=3.0"]
    return ["mlflow>=3.0", "transformers", "torch"]


def _log_version(model: SentimentModel, *, model_name: str, alias: str) -> str:
    # Avoid copying this repo's uv.lock into every version (it pulls the whole project).
    os.environ["MLFLOW_LOG_UV_FILES"] = "false"
    with mlflow.start_run(run_name=f"register-{alias}"):
        info = mlflow.pyfunc.log_model(
            name="model",
            python_model=model,
            registered_model_name=model_name,
            pip_requirements=_pip_requirements(model.tiny),
        )
    version = info.registered_model_version
    if not version:
        raise RuntimeError(f"alias {alias!r} was logged but not registered")
    return str(version)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tracking-uri",
        default=os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5001"),
        help="MLflow tracking URI (default: $MLFLOW_TRACKING_URI or http://localhost:5001)",
    )
    parser.add_argument("--model-name", default="sentiment-classifier")
    parser.add_argument("--only", choices=tuple(ALIASES), default=None)
    parser.add_argument(
        "--tiny",
        action="store_true",
        help="register deterministic keyword models instead of downloading Hugging Face weights",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    mlflow.set_tracking_uri(args.tracking_uri)
    client = mlflow.MlflowClient(tracking_uri=args.tracking_uri)
    print(f"tracking uri {args.tracking_uri} model {args.model_name} tiny={args.tiny}")
    register_aliases(client, model_name=args.model_name, tiny=args.tiny, only=args.only)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
