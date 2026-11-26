"""Router behaviour against the REAL Flagsmith evaluation engine (offline, no network).

The SDK runs in offline mode on ``tests/fixtures/routing_environment.json``: a
multivariate ``routing`` feature whose control value is ``champion`` and whose variants
``challenger`` (20%) and ``social`` (10%) leave 70% in the control bucket.

Facts about the engine (flagsmith 6.7.0 / flag-engine 11.1.2) these tests rely on:

* Identities in the control bucket get the reserved variant key ``"control"``; other
  buckets get the option's ``key``. An option WITHOUT a ``key`` yields ``variant=None``,
  which the router treats as "no exposure", so the fixture gives every option a key.
* An experiment is represented by ``feature_states[].metadata.experiment`` in the
  environment document. Local evaluation passes it through verbatim, so ``in_experiment``
  is static per document, not per identity (the server decides that for remote evaluation).
* Offline mode starts no threads and no event processor, so exposures are captured by a
  fake recorder rather than sent.
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
import structlog
from flagsmith import Flagsmith
from flagsmith.offline_handlers import LocalFileHandler

from mlflow_flagsmith.adapters.flagsmith import FlagsmithEvaluator
from mlflow_flagsmith.router import FlagRoutedModel
from mlflow_flagsmith.routing import RouteSource
from tests.fakes import FakeExposureRecorder, FakeRegistry

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "routing_environment.json"
QUIET = structlog.make_filtering_bound_logger(logging.CRITICAL)(None, [], {})
ALIASES = ["champion", "challenger", "social"]
IDENTITIES = 10_000
Mutation = Callable[[dict[str, Any]], None]


@pytest.fixture
def make_client(tmp_path: Path) -> Iterator[Callable[..., Flagsmith]]:
    """Build offline clients from the fixture document (optionally mutated); close them all."""
    clients: list[Flagsmith] = []

    def build(mutate: Mutation | None = None) -> Flagsmith:
        document = json.loads(FIXTURE.read_text())
        if mutate:
            mutate(document)
        path = tmp_path / f"environment-{len(clients)}.json"
        path.write_text(json.dumps(document))
        client = Flagsmith(offline_mode=True, offline_handler=LocalFileHandler(str(path)))
        clients.append(client)
        return client

    yield build
    for client in clients:
        client.close()


def make_router(
    client: Flagsmith,
) -> tuple[FlagRoutedModel, FakeExposureRecorder]:
    recorder = FakeExposureRecorder()
    router = FlagRoutedModel(
        FlagsmithEvaluator(client),
        FakeRegistry({"champion": "1", "challenger": "2", "social": "3"}),
        model_name="sentiment-classifier",
        flag_key="routing",
        default_alias="champion",
        aliases=ALIASES,
        exposure_recorder=recorder,
        logger=QUIET,
    )
    router.refresh()
    return router, recorder


def engine_variant(client: Flagsmith, identifier: str) -> str | None:
    return client.get_identity_flags(identifier).get_flag("routing").variant


def _disable(document: dict[str, Any]) -> None:
    document["feature_states"][0]["enabled"] = False


def _not_in_experiment(document: dict[str, Any]) -> None:
    document["feature_states"][0]["metadata"]["experiment"]["in_experiment"] = False


def test_same_identifier_is_sticky_across_calls_and_across_clients(
    make_client: Callable[..., Flagsmith],
) -> None:
    first, _ = make_router(make_client())
    second, _ = make_router(make_client())
    identifiers = [f"user-{i}" for i in range(200)]
    expected = {i: first.predict(i, None).alias for i in identifiers}
    assert len(set(expected.values())) == 3  # the sample actually spans all buckets
    for _ in range(20):
        for identifier in identifiers:
            assert first.predict(identifier, None).alias == expected[identifier]
    assert {i: second.predict(i, None).alias for i in identifiers} == expected


def test_split_matches_configured_weights(make_client: Callable[..., Flagsmith]) -> None:
    router, _ = make_router(make_client())
    counts = Counter(router.predict(f"user-{i}", None).alias for i in range(IDENTITIES))
    for alias, share in {"champion": 0.7, "challenger": 0.2, "social": 0.1}.items():
        assert counts[alias] / IDENTITIES == pytest.approx(share, abs=0.02), counts


def test_exposures_use_the_variant_key_the_engine_returns(
    make_client: Callable[..., Flagsmith],
) -> None:
    client = make_client()
    router, recorder = make_router(client)
    results = {f"user-{i}": router.predict(f"user-{i}", None) for i in range(2000)}

    assert len(recorder.calls) == len(results)
    recorded = {call[1]: call for call in recorder.calls}
    for identifier, result in results.items():
        flag_key, _, variant_key, experiment_id, _ = recorded[identifier]
        assert (flag_key, experiment_id) == ("routing", 7)
        assert result.source is RouteSource.FLAG
        assert result.exposure_recorded is True
        assert variant_key == engine_variant(client, identifier)
        if result.alias == "champion":
            assert variant_key == "control"  # served the control value, exposed as "control"
        else:
            assert variant_key == result.alias
    assert Counter(call[2] for call in recorder.calls).keys() == {"control", "challenger", "social"}


@pytest.mark.parametrize(
    ("mutation", "source", "expected_aliases"),
    [
        (_disable, RouteSource.FLAG_DISABLED, {"champion"}),
        (_not_in_experiment, RouteSource.FLAG, {"champion", "challenger", "social"}),
    ],
    ids=["flag-disabled", "not-in-experiment"],
)
def test_no_exposure_when_disabled_or_outside_experiment(
    make_client: Callable[..., Flagsmith],
    mutation: Mutation,
    source: RouteSource,
    expected_aliases: set[str],
) -> None:
    router, recorder = make_router(make_client(mutation))
    results = [router.predict(f"user-{i}", None) for i in range(500)]
    assert {r.source for r in results} == {source}
    assert {r.alias for r in results} == expected_aliases
    assert not any(r.exposure_recorded for r in results)
    assert recorder.calls == []
