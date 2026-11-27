"""HTTP predict and feedback against a throwaway Flagsmith and a sqlite registry.

Run with ``RUN_INTEGRATION=1`` after sourcing ``.flagsmith-local/integration.env``.
The organisation is created for this test and deleted afterwards. Model outputs are the
tiny pyfunc from ``flagsmith_sandbox`` (one ``"ok"`` per input row).
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Iterator

import pytest
import requests
from starlette.testclient import TestClient

from mlflow_flagsmith.cli import main
from mlflow_flagsmith.config import RouterSettings, ServeSettings
from mlflow_flagsmith.runtime import RouterRuntime
from mlflow_flagsmith.serving import create_app
from tests.integration.flagsmith_sandbox import Sandbox, make_registry, make_sandbox

pytestmark = [pytest.mark.integration, pytest.mark.timeout(180)]

MODEL = "sentiment-classifier"
FLAG = "sentiment-routing"
ALIASES = ["champion", "challenger", "social"]
WEIGHTS = "challenger=30,social=20"


@pytest.fixture
def sandbox() -> Iterator[Sandbox]:
    yield from make_sandbox()


@pytest.fixture
def tracking_uri(tmp_path, monkeypatch: pytest.MonkeyPatch) -> str:  # type: ignore[no-untyped-def]
    monkeypatch.setenv("MLFLOW_DISABLE_TELEMETRY", "true")
    monkeypatch.setenv("DO_NOT_TRACK", "true")
    return make_registry(tmp_path, MODEL)


def _server_side_key(sandbox: Sandbox) -> str:
    """Create a server-side SDK key. Local evaluation will not run with the client key."""
    response = requests.post(
        f"{sandbox.api_url}/environments/{sandbox.environment_key}/api-keys/",
        headers={"Authorization": f"Api-Key {sandbox.master_key}"},
        json={"name": "serve-it"},
        timeout=20,
    )
    response.raise_for_status()
    key = str(response.json()["key"])
    if not key or key == sandbox.environment_key:
        raise AssertionError("Flagsmith did not return a server-side environment key")
    return key


def test_predict_is_sticky_and_feedback_is_flushed(
    sandbox: Sandbox,
    tracking_uri: str,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("MLFLOW_FLAGSMITH_ADMIN_API_URL", sandbox.api_url + "/")
    monkeypatch.setenv("MLFLOW_FLAGSMITH_ADMIN_API_KEY", sandbox.master_key)
    for name in ("ENVIRONMENT_KEY", "PROJECT_ID", "MODEL_NAME", "FLAG_KEY", "ALIASES"):
        monkeypatch.delenv(f"MLFLOW_FLAGSMITH_{name}", raising=False)
    common = [
        "--environment-key", sandbox.environment_key,
        "--project-id", str(sandbox.project_id),
        "--model-name", MODEL,
        "--flag-key", FLAG,
        "--mlflow-tracking-uri", tracking_uri,
        "--events-api-url", sandbox.sdk_events_url,
    ]  # fmt: skip

    def run(*argv: str) -> None:
        code = main([*argv, *common])
        out, err = capsys.readouterr()
        assert code == 0, f"{argv} -> {code}\n{out}\n{err}"

    run("warehouse", "ensure", "--apply")
    run("sync", "--weights", WEIGHTS, "--enable", "--apply")
    run(
        "experiment", "create", "--metric-event", "thumbs_up",
        "--weights", WEIGHTS, "--apply",
    )  # fmt: skip
    run("experiment", "start", "--apply")

    sdk_key = _server_side_key(sandbox)
    router_settings = RouterSettings(
        flagsmith_environment_key=sdk_key,  # type: ignore[arg-type]
        flagsmith_api_url=sandbox.api_url,
        events_api_url=sandbox.sdk_events_url,
        enable_local_evaluation=True,
        enable_events=True,
        model_name=MODEL,
        flag_key=FLAG,
        default_alias="champion",
        aliases=list(ALIASES),
        mlflow_tracking_uri=tracking_uri,
        alias_refresh_interval_seconds=3600,
        environment_refresh_interval_seconds=3600,
        events_flush_interval_seconds=3600,
        shutdown_timeout_seconds=10,
    )
    serve_settings = ServeSettings(aliases=list(ALIASES), max_in_flight=8, max_inputs=8)
    app = create_app(lambda: RouterRuntime.from_settings(router_settings), settings=serve_settings)

    seen: dict[str, str] = {}
    versions: dict[str, str] = {}
    exposures = 0
    with caplog.at_level(logging.WARNING, logger="flagsmith"):
        with TestClient(app) as client:
            for index in range(60):
                identity = f"serve-it-{index}"
                response = client.post(
                    "/v1/predict", json={"identifier": identity, "inputs": ["hello"]}
                )
                assert response.status_code == 200, response.text
                body = response.json()
                assert body["source"] == "flag"
                assert body["fallback_reason"] is None
                assert body["prediction"] == ["ok"]
                assert body["alias"] in ALIASES
                seen[identity] = body["alias"]
                versions[identity] = body["model_version"]
                if body["exposure_recorded"]:
                    exposures += 1
            for identity in list(seen)[:15]:
                again = client.post(
                    "/v1/predict", json={"identifier": identity, "inputs": ["hello again"]}
                )
                assert again.status_code == 200
                assert again.json()["alias"] == seen[identity]
                assert again.json()["model_version"] == versions[identity]
            feedback = client.post(
                "/v1/feedback",
                json={"identifier": "serve-it-0", "event": "thumbs_up", "value": 1},
            )
            assert feedback.status_code == 202
            assert feedback.json()["accepted"] is True
        problems = [
            record.getMessage() for record in caplog.records if record.levelno >= logging.WARNING
        ]
    assert problems == [], f"Flagsmith SDK reported delivery problems: {problems}"

    counts = Counter(seen.values())
    assert set(counts) == set(ALIASES)
    # Weights are 50/30/20 (control is the remainder). Bounds are loose on purpose.
    assert counts["champion"] > counts["social"]
    assert counts["challenger"] > 5
    assert counts["social"] > 3
    assert exposures >= 40
