"""Sentiment pyfunc normalisation, tiny models, and alias idempotency."""

from __future__ import annotations

import sys
from typing import Any

import pytest
from demo.register_models import (
    _MODEL_FILE,
    ALIASES,
    CODE_TAG,
    SOURCE_TAG,
    alias_source_tag,
    default_tracking_uri,
    model_code_digest,
    model_config_for,
    register_aliases,
    resolve_proxy_artifact_location,
    should_skip_registration,
    source_tag,
)
from demo.sentiment_model import (
    SentimentModel,
    coerce_texts,
    collapse_scores,
    normalize_pipeline_output,
    sentiment_class,
    tiny_sentiment,
)
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import (
    INTERNAL_ERROR,
    INVALID_PARAMETER_VALUE,
    RESOURCE_DOES_NOT_EXIST,
)

CHAMPION = ALIASES["champion"]
SOCIAL = ALIASES["social"]


def test_default_tracking_uri_prefers_mlflow_then_demo_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.delenv("MLFLOW_FLAGSMITH_MLFLOW_TRACKING_URI", raising=False)
    assert default_tracking_uri() == "http://localhost:5001"
    monkeypatch.setenv("MLFLOW_FLAGSMITH_MLFLOW_TRACKING_URI", "http://demo:5001")
    assert default_tracking_uri() == "http://demo:5001"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://override:5001")
    assert default_tracking_uri() == "http://override:5001"


def test_resolve_proxy_artifact_location_accepts_the_proxy() -> None:
    uri = "mlflow-artifacts:/1/run/artifacts/model"
    assert resolve_proxy_artifact_location(uri, None, alias="champion", version="3") == uri
    logged = "mlflow-artifacts:/0/models/m-abc/artifacts"
    assert (
        resolve_proxy_artifact_location("models:/m-abc", logged, alias="champion", version="1")
        == logged
    )
    with pytest.raises(RuntimeError, match="mlflow-artifacts:"):
        resolve_proxy_artifact_location(
            "/Users/me/mlruns/1/run/artifacts/model",
            None,
            alias="champion",
            version="3",
        )
    with pytest.raises(RuntimeError, match="models:/m-abc"):
        resolve_proxy_artifact_location(
            "models:/m-abc", "file:///tmp/mlruns", alias="social", version="1"
        )


def test_import_does_not_load_transformers_torch_or_datasets() -> None:
    import demo.register_models
    import demo.sentiment_model

    del demo.register_models, demo.sentiment_model

    assert "transformers" not in sys.modules
    assert "torch" not in sys.modules
    assert "datasets" not in sys.modules


def test_model_file_is_self_contained_and_logged_as_code() -> None:
    source = _MODEL_FILE.read_text(encoding="utf-8")
    assert "import demo" not in source
    assert "from demo" not in source
    assert "mlflow.models.set_model" in source
    assert _MODEL_FILE.name == "sentiment_model.py"
    config = model_config_for(CHAMPION, "champion", tiny=True)
    assert config == {"source_model": CHAMPION, "alias": "champion", "tiny": True}


def test_collapse_scores_binary_labels() -> None:
    assert collapse_scores(
        [{"label": "POSITIVE", "score": 0.2}, {"label": "NEGATIVE", "score": 0.8}]
    ) == {"label": "negative", "score": 0.8}
    assert collapse_scores([{"label": "LABEL_1", "score": 0.91}], model_id=CHAMPION) == {
        "label": "positive",
        "score": 0.91,
    }


def test_collapse_scores_maps_neutral_to_the_stronger_polar_class() -> None:
    # Neutral is the top class; positive still beats negative.
    assert collapse_scores(
        [
            {"label": "neutral", "score": 0.5},
            {"label": "positive", "score": 0.3},
            {"label": "negative", "score": 0.2},
        ],
        model_id=SOCIAL,
    ) == {"label": "positive", "score": 0.3}
    # cardiffnlp config ids: LABEL_1 is neutral, LABEL_2 positive, LABEL_0 negative.
    assert collapse_scores(
        [
            {"label": "LABEL_1", "score": 0.7},
            {"label": "LABEL_2", "score": 0.2},
            {"label": "LABEL_0", "score": 0.1},
        ],
        model_id=SOCIAL,
    ) == {"label": "positive", "score": 0.2}


def test_collapse_scores_ties_and_neutral_only_are_negative() -> None:
    assert collapse_scores(
        [
            {"label": "positive", "score": 0.4},
            {"label": "negative", "score": 0.4},
            {"label": "neutral", "score": 0.2},
        ]
    ) == {"label": "negative", "score": 0.4}
    assert collapse_scores([{"label": "NEUTRAL", "score": 0.9}]) == {
        "label": "negative",
        "score": 0.0,
    }


def test_sentiment_class_rejects_ambiguous_label_ids() -> None:
    assert sentiment_class("POSITIVE") == "positive"
    with pytest.raises(ValueError, match="unrecognised"):
        sentiment_class("LABEL_1")


def test_normalize_pipeline_output_batch_and_single_row() -> None:
    batch = [
        [{"label": "POSITIVE", "score": 0.9}, {"label": "NEGATIVE", "score": 0.1}],
        [{"label": "NEGATIVE", "score": 0.8}, {"label": "POSITIVE", "score": 0.2}],
    ]
    labels = [
        row["label"] for row in normalize_pipeline_output(batch, batch_size=2, model_id=CHAMPION)
    ]
    assert labels == ["positive", "negative"]
    single = normalize_pipeline_output(
        [{"label": "negative", "score": 0.6}, {"label": "positive", "score": 0.4}],
        batch_size=1,
    )
    assert single == [{"label": "negative", "score": 0.6}]
    wrapped = normalize_pipeline_output(
        [[{"label": "POSITIVE", "score": 0.7}, {"label": "NEGATIVE", "score": 0.3}]],
        batch_size=1,
        model_id=CHAMPION,
    )
    assert wrapped == [{"label": "positive", "score": 0.7}]
    assert normalize_pipeline_output([], batch_size=0) == []


def test_coerce_texts_accepts_the_shapes_predict_may_see() -> None:
    assert coerce_texts("hello") == ["hello"]
    assert coerce_texts(["a", "b"]) == ["a", "b"]
    assert coerce_texts({"inputs": ["a", "b"]}) == ["a", "b"]
    assert coerce_texts([{"sentence": "hi"}]) == ["hi"]

    class _Column:
        def tolist(self) -> list[str]:
            return ["great"]

    class _Frame:
        def __init__(self) -> None:
            self.columns = ["text"]

        def __getitem__(self, key: str) -> _Column:
            assert key == "text"
            return _Column()

    assert coerce_texts(_Frame()) == ["great"]
    with pytest.raises(TypeError):
        coerce_texts(3)


def test_tiny_sentiment_is_deterministic_and_alias_specific() -> None:
    assert tiny_sentiment("This film is great", alias="champion") == {
        "label": "positive",
        "score": 1.0,
    }
    assert tiny_sentiment("This film is terrible", alias="challenger")["label"] == "negative"
    assert tiny_sentiment("hello there", alias="social") == {"label": "negative", "score": 0.5}
    assert tiny_sentiment("this is lit", alias="social")["label"] == "positive"
    assert tiny_sentiment("this is lit", alias="champion")["label"] == "negative"
    mixed = tiny_sentiment("great but terrible and awful", alias="champion")
    assert mixed["label"] == "negative"
    assert mixed["score"] == pytest.approx(2 / 3)


def test_tiny_model_predict_returns_one_record_per_string() -> None:
    model = SentimentModel(CHAMPION, "champion", tiny=True)
    assert model.predict(None, ["a great movie"]) == [{"label": "positive", "score": 1.0}]
    labels = [row["label"] for row in model.predict(None, ["great", "terrible"])]
    assert labels == ["positive", "negative"]
    assert model.predict(None, []) == []


def test_model_config_configures_a_fresh_instance() -> None:
    model = SentimentModel()

    class _Context:
        def __init__(self) -> None:
            self.model_config = {"source_model": CHAMPION, "alias": "champion", "tiny": True}

    model.load_context(_Context())
    assert model.predict(None, ["a great movie"]) == [{"label": "positive", "score": 1.0}]


def test_source_tag_and_skip_decision() -> None:
    assert source_tag(CHAMPION, tiny=False) == CHAMPION
    assert source_tag(CHAMPION, tiny=True) == f"tiny:{CHAMPION}"
    assert should_skip_registration(CHAMPION, CHAMPION) is True
    assert should_skip_registration(None, CHAMPION) is False
    assert should_skip_registration(f"tiny:{CHAMPION}", CHAMPION) is False
    assert should_skip_registration("m", "m", existing_code="abc", desired_code="abc") is True
    assert should_skip_registration("m", "m", existing_code=None, desired_code="abc") is False
    assert should_skip_registration("m", "m", existing_code="old", desired_code="abc") is False


class _Version:
    def __init__(self, source: str) -> None:
        self.tags = {SOURCE_TAG: source, CODE_TAG: model_code_digest()}
        self.version = "3"


class _Client:
    def __init__(self, sources: dict[str, str | None]) -> None:
        self.sources = sources
        self.tags: list[tuple[Any, ...]] = []
        self.aliases: list[tuple[Any, ...]] = []

    def get_model_version_by_alias(self, model_name: str, alias: str) -> _Version:
        del model_name
        source = self.sources.get(alias)
        if source is None:
            raise MlflowException("missing alias", RESOURCE_DOES_NOT_EXIST)
        return _Version(source)

    def set_model_version_tag(self, name: str, version: str, key: str, value: str) -> None:
        self.tags.append((name, version, key, value))

    def set_registered_model_alias(self, name: str, alias: str, version: str) -> None:
        self.aliases.append((name, alias, version))


def test_register_aliases_skips_a_matching_source_tag() -> None:
    client = _Client(
        {
            "champion": f"tiny:{CHAMPION}",
            "challenger": None,
            "social": "some-other-model",
        }
    )
    logged: list[str] = []

    def log_version(config: dict[str, Any], *, model_name: str, alias: str) -> str:
        del model_name
        assert config == model_config_for(ALIASES[alias], alias, tiny=True)
        logged.append(alias)
        return "9"

    skipped = register_aliases(
        client,
        model_name="sentiment-classifier",
        tiny=True,
        log_version=log_version,
    )
    assert skipped == ["champion"]
    assert logged == ["challenger", "social"]
    assert client.aliases == [
        ("sentiment-classifier", "challenger", "9"),
        ("sentiment-classifier", "social", "9"),
    ]
    assert client.tags[0][2:] == (SOURCE_TAG, f"tiny:{ALIASES['challenger']}")
    assert alias_source_tag(client, "sentiment-classifier", "champion") == f"tiny:{CHAMPION}"
    assert alias_source_tag(client, "sentiment-classifier", "challenger") is None


def test_alias_source_tag_treats_server_missing_alias_as_absent() -> None:
    class _Server:
        def get_model_version_by_alias(self, model_name: str, alias: str) -> None:
            del model_name, alias
            raise MlflowException(
                "Registered model alias challenger not found.",
                INVALID_PARAMETER_VALUE,
            )

    assert alias_source_tag(_Server(), "sentiment-classifier", "challenger") is None


def test_alias_source_tag_reraises_unexpected_registry_errors() -> None:
    class _Broken:
        def get_model_version_by_alias(self, model_name: str, alias: str) -> None:
            del model_name, alias
            raise MlflowException("registry down", INTERNAL_ERROR)

    with pytest.raises(MlflowException, match="registry down"):
        alias_source_tag(_Broken(), "sentiment-classifier", "champion")
