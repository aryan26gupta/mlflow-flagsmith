"""Register sentiment classifiers as MLflow pyfunc versions of one registered model.

The model class lives in ``demo/sentiment_model.py`` and is logged as model code
(``python_model=<path>``), not cloudpickle. MLflow copies that file into the
artifact and executes it on load, so the serving process does not need ``demo``
on ``sys.path``. Each alias passes ``source_model``, ``alias``, and ``tiny``
through ``model_config``.

``/v1/predict`` forwards ``inputs`` unchanged to ``PyFuncModel.predict``. This demo
sends a list of strings (one sentence per request). Each returned row is
``{"label": "positive" | "negative", "score": float}``. See
``demo.sentiment_model.collapse_scores`` for the three-class neutral mapping.

``--tiny`` logs deterministic keyword models and does not import transformers or
torch. Real registrations lazy-import those libraries inside ``load_context``.

The ``source_model`` tag is the Hugging Face id, or ``tiny:<id>`` for the keyword
stand-in, so a tiny alias does not count as the real model (and the reverse).
Re-running skips an alias whose current version already has that tag and the
same ``model_code`` hash of ``sentiment_model.py``. A code change is logged again.

Artifacts are uploaded through the tracking server. The registered version's
source must be an ``mlflow-artifacts:`` URI. A ``file:`` path logged on the host
is not visible inside the router container, and ``load_model`` then fails with
"Could not find an MLmodel configuration file".
"""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
from typing import Any

import mlflow
from mlflow.exceptions import MlflowException

SOURCE_TAG = "source_model"
CODE_TAG = "model_code"
TINY_PREFIX = "tiny:"
PROXY_ARTIFACT_PREFIX = "mlflow-artifacts:"
_MODEL_FILE = Path(__file__).resolve().parent / "sentiment_model.py"
_DEFAULT_TRACKING_URI = "http://localhost:5001"

# alias -> Hugging Face model id
ALIASES: dict[str, str] = {
    "champion": "distilbert-base-uncased-finetuned-sst-2-english",
    "challenger": "siebert/sentiment-roberta-large-english",
    "social": "cardiffnlp/twitter-roberta-base-sentiment-latest",
}

_ABSENT = frozenset({"RESOURCE_DOES_NOT_EXIST", "NOT_FOUND", "ENDPOINT_NOT_FOUND"})


def default_tracking_uri() -> str:
    """Host tracking URI: ``MLFLOW_TRACKING_URI``, then the demo env, then localhost."""
    return (
        os.environ.get("MLFLOW_TRACKING_URI")
        or os.environ.get("MLFLOW_FLAGSMITH_MLFLOW_TRACKING_URI")
        or _DEFAULT_TRACKING_URI
    )


def resolve_proxy_artifact_location(
    source: str | None,
    artifact_location: str | None,
    *,
    alias: str,
    version: str,
) -> str:
    """Return the ``mlflow-artifacts:`` location the router can fetch.

    MLflow 3.18 stores the registry source as ``models:/m-<id>``. The bytes live
    at the logged model's artifact location, which is ``mlflow-artifacts:`` when
    the server is the artifact proxy. Older servers put that URI on the version
    source directly. A host filesystem path is not visible inside the router.
    """
    if source is not None and source.startswith(PROXY_ARTIFACT_PREFIX):
        return source
    if (
        source is not None
        and source.startswith("models:/")
        and artifact_location is not None
        and artifact_location.startswith(PROXY_ARTIFACT_PREFIX)
    ):
        return artifact_location
    shown_source = "<missing>" if source is None else source
    shown_location = "<missing>" if artifact_location is None else artifact_location
    raise RuntimeError(
        f"alias {alias!r} version {version} artifact source is {shown_source!r} "
        f"(location {shown_location!r}); expected a {PROXY_ARTIFACT_PREFIX} URI so the "
        "router container can load it through the MLflow artifact proxy"
    )


def source_tag(model_id: str, *, tiny: bool) -> str:
    """Tag value stored on the registered model version."""
    if tiny:
        return f"{TINY_PREFIX}{model_id}"
    return model_id


def model_code_digest(path: Path | None = None) -> str:
    """Short hash of the logged model file.

    Registration skips an alias only when this matches the ``model_code`` tag.
    A change to the pyfunc is logged as a new version instead of leaving the
    alias on the previous copy of the file.
    """
    file = _MODEL_FILE if path is None else path
    return hashlib.sha256(file.read_bytes()).hexdigest()[:16]


def should_skip_registration(
    existing_source: str | None,
    desired_source: str,
    *,
    existing_code: str | None = None,
    desired_code: str | None = None,
) -> bool:
    """Skip when the alias already points at this source and this model file.

    ``desired_code is None`` keeps the source-only check used by older callers.
    """
    if existing_source != desired_source:
        return False
    if desired_code is None:
        return True
    return existing_code == desired_code


def model_config_for(model_id: str, alias: str, *, tiny: bool) -> dict[str, Any]:
    """``model_config`` passed to the logged model code for one alias."""
    return {"source_model": model_id, "alias": alias, "tiny": tiny}


def alias_version_tag(client: Any, model_name: str, alias: str, key: str) -> str | None:
    """Return one version tag for ``alias``, or ``None`` when the alias or tag is unset.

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
    return _tag_value(version, key)


def alias_source_tag(client: Any, model_name: str, alias: str) -> str | None:
    """Return the ``source_model`` tag for ``alias``, or ``None`` when it is unset."""
    return alias_version_tag(client, model_name, alias, SOURCE_TAG)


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
    """Log a version and set the alias unless the source and model file already match.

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
        desired_code = model_code_digest()
        current = alias_source_tag(client, model_name, alias)
        current_code = alias_version_tag(client, model_name, alias, CODE_TAG)
        if should_skip_registration(
            current,
            desired,
            existing_code=current_code,
            desired_code=desired_code,
        ):
            print(f"skip {alias}: {SOURCE_TAG}={desired} already registered")
            skipped.append(alias)
            continue
        config = model_config_for(model_id, alias, tiny=tiny)
        version = writer(config, model_name=model_name, alias=alias)
        client.set_model_version_tag(model_name, version, SOURCE_TAG, desired)
        client.set_model_version_tag(model_name, version, CODE_TAG, desired_code)
        client.set_registered_model_alias(model_name, alias, version)
        print(f"registered {alias} version {version} ({SOURCE_TAG}={desired})")
    return skipped


def _pip_requirements(tiny: bool) -> list[str]:
    if tiny:
        return ["mlflow>=3.0"]
    return ["mlflow>=3.0", "transformers", "torch"]


def _log_version(config: dict[str, Any], *, model_name: str, alias: str) -> str:
    # Avoid copying this repo's uv.lock into every version (it pulls the whole project).
    os.environ["MLFLOW_LOG_UV_FILES"] = "false"
    tracking_uri = mlflow.get_tracking_uri()
    if not str(tracking_uri).startswith(("http://", "https://")):
        raise RuntimeError(
            f"tracking URI {tracking_uri!r} is not an HTTP tracking server; "
            "refusing to log artifacts onto the local filesystem"
        )
    with mlflow.start_run(run_name=f"register-{alias}"):
        info = mlflow.pyfunc.log_model(
            name="model",
            python_model=str(_MODEL_FILE),
            model_config=config,
            registered_model_name=model_name,
            pip_requirements=_pip_requirements(bool(config["tiny"])),
        )
    version = info.registered_model_version
    if not version:
        raise RuntimeError(f"alias {alias!r} was logged but not registered")
    client = mlflow.MlflowClient(tracking_uri=tracking_uri)
    registered = client.get_model_version(model_name, str(version))
    source = registered.source
    artifact_location = source if source and source.startswith(PROXY_ARTIFACT_PREFIX) else None
    if source and source.startswith("models:/"):
        model_id = source.removeprefix("models:/").split("/", 1)[0]
        artifact_location = client.get_logged_model(model_id).artifact_location
    checked = resolve_proxy_artifact_location(
        source, artifact_location, alias=alias, version=str(version)
    )
    print(f"artifact location for {alias} version {version}: {checked}")
    return str(version)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tracking-uri",
        default=default_tracking_uri(),
        help=(
            "MLflow tracking URI (default: $MLFLOW_TRACKING_URI, "
            "$MLFLOW_FLAGSMITH_MLFLOW_TRACKING_URI, or http://localhost:5001)"
        ),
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
