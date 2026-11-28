"""Sampling, summary stats, and the simulator's HTTP flow."""

from __future__ import annotations

import asyncio
import json
import sys

import httpx
import pytest
from demo.simulate import (
    PREDICTION_CORRECT,
    Outcome,
    accuracy,
    assign_sources,
    build_users,
    format_summary,
    is_correct,
    load_offline_samples,
    parse_predict_response,
    percentile,
    pick_sample,
    prediction_label,
    review_label,
    rows_to_samples,
    run_simulation,
    social_label,
    summarize,
)


def test_import_does_not_load_datasets() -> None:
    import demo.simulate  # noqa: F401

    assert "datasets" not in sys.modules
    assert "transformers" not in sys.modules
    assert "torch" not in sys.modules


def test_assign_sources_is_stable_and_about_seventy_percent_review() -> None:
    sources = assign_sources(1000, seed=0)
    assert sources.count("review") == 700
    assert sources.count("social") == 300
    assert assign_sources(1000, seed=0) == sources
    assert assign_sources(1000, seed=1) != sources
    users = build_users(3, seed=0)
    assert [user.identifier for user in users] == ["user-000000", "user-000001", "user-000002"]
    assert build_users(3, seed=0) == users


def test_pick_sample_stays_inside_the_source_and_cycles() -> None:
    samples = load_offline_samples()
    review = [sample for sample in samples if sample.source == "review"]
    chosen = [pick_sample(samples, "review", index) for index in range(len(review) + 1)]
    assert all(sample.source == "review" for sample in chosen)
    assert chosen[0] == chosen[len(review)]
    with pytest.raises(ValueError, match="no samples"):
        pick_sample(samples, "other", 0)


def test_offline_samples_cover_both_sources_and_labels() -> None:
    samples = load_offline_samples()
    assert len(samples) == 60
    assert {sample.source for sample in samples} == {"review", "social"}
    assert {sample.label for sample in samples} == {"positive", "negative"}
    assert sum(1 for sample in samples if sample.source == "review") > sum(
        1 for sample in samples if sample.source == "social"
    )


def test_dataset_row_mapping_drops_neutral_tweets() -> None:
    assert review_label(1) == "positive"
    assert review_label(0) == "negative"
    assert social_label(0) == "negative"
    assert social_label(2) == "positive"
    assert social_label(1) is None
    rows = [
        {"text": "great", "label": 2},
        {"text": "meh", "label": 1},
        {"text": "  ", "label": 0},
        {"text": "awful", "label": 0},
    ]
    samples = rows_to_samples(
        rows, text_key="text", label_of=social_label, source="social", limit=10
    )
    assert [(sample.text, sample.label) for sample in samples] == [
        ("great", "positive"),
        ("awful", "negative"),
    ]


def test_prediction_parsing_and_label_comparison() -> None:
    assert prediction_label({"label": "Positive", "score": 0.2}) == "positive"
    assert prediction_label([{"label": "negative", "score": 0.4}]) == "negative"
    alias, label = parse_predict_response(
        {"alias": "champion", "prediction": [{"label": "positive", "score": 1.0}]}
    )
    assert (alias, label) == ("champion", "positive")
    assert is_correct("positive", "positive") is True
    assert is_correct("positive", "negative") is False
    with pytest.raises(ValueError, match="not binary"):
        prediction_label({"label": "neutral"})
    with pytest.raises(ValueError, match="missing alias"):
        parse_predict_response({"prediction": {"label": "positive"}})


def test_percentile_and_accuracy() -> None:
    assert percentile([10, 20, 30, 40], 50) == 25
    assert percentile([10], 95) == 10
    assert percentile([0, 100], 0) == 0
    assert percentile([0, 100], 100) == 100
    assert percentile([0, 100], 95) == 95
    assert accuracy(3, 4) == 0.75
    assert accuracy(0, 0) is None
    with pytest.raises(ValueError):
        accuracy(2, 1)
    with pytest.raises(ValueError):
        percentile([], 50)


def test_summarize_groups_by_alias() -> None:
    outcomes = [
        Outcome("champion", 10, correct=True, error=False, scored=True),
        Outcome("champion", 30, correct=False, error=False, scored=True),
        Outcome("champion", 50, correct=False, error=True, scored=False),
        Outcome("social", 20, correct=True, error=True, scored=True),
    ]
    rows = summarize(outcomes)
    by_alias = {row.alias: row for row in rows}
    champion = by_alias["champion"]
    assert champion.requests == 3
    assert champion.errors == 1
    assert champion.accuracy == 0.5
    assert champion.p50_ms == 30
    assert champion.p95_ms == pytest.approx(48)
    social = by_alias["social"]
    assert social.accuracy == 1.0
    assert social.errors == 1
    text = format_summary(rows)
    assert "champion" in text
    assert "0.500" in text
    assert format_summary([]) == "no requests completed"


def _positive_response(request: httpx.Request) -> httpx.Response:
    body = json.loads(request.content.decode())
    if request.url.path == "/v1/predict":
        return httpx.Response(
            200,
            json={
                "prediction": [{"label": "positive", "score": 0.9}],
                "alias": "champion",
            },
        )
    assert request.url.path == "/v1/feedback"
    assert body["event"] == PREDICTION_CORRECT
    assert body["value"] in (0, 1)
    assert body["metadata"]["alias"] == "champion"
    return httpx.Response(202, json={"accepted": True})


def test_request_flow_against_mock_transport() -> None:
    seen: list[tuple[str, dict[str, object]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        seen.append((request.url.path, body))
        return _positive_response(request)

    users = build_users(4, seed=0)
    samples = load_offline_samples()

    async def _run() -> list[Outcome]:
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport, base_url="http://router") as client:
            return await run_simulation(
                client, users, samples, concurrency=1, rps=1000, duration=None
            )

    outcomes = asyncio.run(_run())
    assert len(outcomes) == 4
    assert [path for path, _body in seen] == ["/v1/predict", "/v1/feedback"] * 4
    predicts = [body for path, body in seen if path == "/v1/predict"]
    feedbacks = [body for path, body in seen if path == "/v1/feedback"]
    assert [body["identifier"] for body in predicts] == [user.identifier for user in users]
    assert [body["traits"] for body in predicts] == [{"source": user.source} for user in users]
    for index, user in enumerate(users):
        sample = pick_sample(samples, user.source, index)
        assert predicts[index]["inputs"] == [sample.text]
        expected = sample.label == "positive"
        assert outcomes[index].correct is expected
        assert outcomes[index].alias == "champion"
        assert outcomes[index].error is False
        assert outcomes[index].scored is True
        assert feedbacks[index]["value"] == (1 if expected else 0)
        assert feedbacks[index]["identifier"] == user.identifier


def test_predict_and_feedback_failures_are_errors() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/predict":
            return httpx.Response(500, json={"detail": "nope"})
        raise AssertionError("feedback should not be sent")

    users = build_users(1, seed=0)
    samples = load_offline_samples()

    async def _run() -> list[Outcome]:
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport, base_url="http://router") as client:
            return await run_simulation(
                client, users, samples, concurrency=1, rps=None, duration=None
            )

    outcomes = asyncio.run(_run())
    assert outcomes[0].error is True
    assert outcomes[0].scored is False
    assert outcomes[0].alias == "unknown"
    summary = summarize(outcomes)[0]
    assert summary.errors == 1
    assert summary.accuracy is None


def test_duration_zero_sends_nothing() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError(request.url.path)

    async def _run() -> list[Outcome]:
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport, base_url="http://router") as client:
            return await run_simulation(
                client,
                build_users(3, seed=0),
                load_offline_samples(),
                concurrency=1,
                rps=None,
                duration=0,
            )

    assert asyncio.run(_run()) == []


def test_cancel_stops_workers_and_keeps_finished_outcomes() -> None:
    predicts = 0
    gate = asyncio.Lock()

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal predicts
        if request.url.path == "/v1/predict":
            async with gate:
                predicts += 1
                slow = predicts > 1
            if slow:
                await asyncio.sleep(30)
            return httpx.Response(
                200,
                json={"prediction": {"label": "negative", "score": 0.5}, "alias": "social"},
            )
        return httpx.Response(202, json={"accepted": True})

    async def _run() -> list[Outcome]:
        transport = httpx.MockTransport(handler)
        sink: list[Outcome] = []
        async with httpx.AsyncClient(transport=transport, base_url="http://router") as client:
            task = asyncio.create_task(
                run_simulation(
                    client,
                    build_users(6, seed=0),
                    load_offline_samples(),
                    concurrency=2,
                    rps=None,
                    duration=None,
                    sink=sink,
                )
            )
            for _ in range(50):
                if sink:
                    break
                await asyncio.sleep(0.01)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        return sink

    finished = asyncio.run(_run())
    assert len(finished) >= 1
    assert all(item.alias == "social" and item.scored for item in finished)
