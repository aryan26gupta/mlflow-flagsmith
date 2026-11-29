"""Send labelled sentiment traffic at ``mlflow-flagsmith serve``.

Each simulated user has a stable identifier and a ``source`` trait: about 70%
``review`` (SST-2 and IMDB sentences) and 30% ``social`` (``tweet_eval``
sentiment, neutral tweets dropped). The client posts ``/v1/predict`` with that
identity, then posts ``prediction_correct`` (1 or 0) to ``/v1/feedback``.

``--offline-samples`` reads :file:`demo/samples.jsonl` and does not import
``datasets``. Hugging Face datasets are imported only when online samples are
requested.

Ctrl-C cancels in-flight tasks and still prints the per-alias summary.
Latency is the client-measured ``/v1/predict`` round trip, in milliseconds.
Accuracy is the fraction of parsed predictions that match the ground-truth
label. A failed predict or feedback increments ``errors``; a feedback failure
still counts toward accuracy because the label comparison already happened.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import random
import sys
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

PREDICTION_CORRECT = "prediction_correct"
_REVIEW_FRACTION = 0.7


@dataclass(frozen=True)
class Sample:
    """One labelled sentence."""

    text: str
    label: str
    source: str


@dataclass(frozen=True)
class User:
    """A stable identity and the Flagsmith ``source`` trait sent with it."""

    identifier: str
    source: str


@dataclass(frozen=True)
class Outcome:
    """One finished predict attempt.

    ``scored`` is true when the prediction body was parsed. ``error`` is true
    when the predict call failed, the body could not be parsed, or feedback was
    not accepted. Accuracy uses scored attempts only.
    """

    alias: str
    latency_ms: float
    correct: bool
    error: bool
    scored: bool


@dataclass(frozen=True)
class AliasSummary:
    """Aggregate stats for one alias."""

    alias: str
    requests: int
    accuracy: float | None
    p50_ms: float | None
    p95_ms: float | None
    errors: int


def assign_sources(
    count: int,
    *,
    review_fraction: float = _REVIEW_FRACTION,
    seed: int = 0,
) -> list[str]:
    """Stable ``review`` / ``social`` labels, about ``review_fraction`` review.

    The split is an exact rounded count, shuffled with ``seed``. The same
    ``count`` and ``seed`` always produce the same sequence.
    """
    if count < 0:
        raise ValueError("count must be >= 0")
    if not 0.0 <= review_fraction <= 1.0:
        raise ValueError("review_fraction must be between 0 and 1")
    review_count = min(count, max(0, round(count * review_fraction)))
    sources = ["review"] * review_count + ["social"] * (count - review_count)
    # Reproducible traffic mix, not a secret.
    generator = random.Random(seed)  # noqa: S311
    generator.shuffle(sources)
    return sources


def build_users(count: int, *, seed: int = 0) -> list[User]:
    """Identifiers ``user-000000`` upward, paired with :func:`assign_sources`."""
    sources = assign_sources(count, seed=seed)
    return [
        User(identifier=f"user-{index:06d}", source=source) for index, source in enumerate(sources)
    ]


def pick_sample(samples: Sequence[Sample], source: str, index: int) -> Sample:
    """Cycle through samples of ``source``. ``index`` is the request number."""
    if index < 0:
        raise ValueError("index must be >= 0")
    pool = [sample for sample in samples if sample.source == source]
    if not pool:
        raise ValueError(f"no samples for source {source!r}")
    return pool[index % len(pool)]


def review_label(raw: Any) -> str:
    """SST-2 / IMDB: ``0`` negative, ``1`` positive."""
    value = int(raw)
    if value == 1:
        return "positive"
    if value == 0:
        return "negative"
    raise ValueError(f"unexpected review label {raw!r}")


def social_label(raw: Any) -> str | None:
    """``tweet_eval`` sentiment: ``0`` negative, ``1`` neutral (dropped), ``2`` positive."""
    value = int(raw)
    if value == 1:
        return None
    if value == 2:
        return "positive"
    if value == 0:
        return "negative"
    raise ValueError(f"unexpected tweet label {raw!r}")


def rows_to_samples(
    rows: Iterable[Mapping[str, Any]],
    *,
    text_key: str,
    label_of: Callable[[Any], str | None],
    source: str,
    limit: int,
) -> list[Sample]:
    """Keep up to ``limit`` non-empty rows. ``label_of`` returning ``None`` drops the row."""
    samples: list[Sample] = []
    for row in rows:
        label = label_of(row["label"])
        if label is None:
            continue
        text = str(row[text_key]).strip()
        if not text:
            continue
        samples.append(Sample(text=text, label=label, source=source))
        if len(samples) >= limit:
            break
    return samples


def offline_samples_path() -> Path:
    """Bundled labelled file used by ``--offline-samples``."""
    return Path(__file__).resolve().parent / "samples.jsonl"


def load_jsonl_samples(path: Path) -> list[Sample]:
    """Load ``{"text", "label", "source"}`` lines. ``label`` is positive or negative."""
    samples: list[Sample] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            label = _require_choice(
                row.get("label"), allowed={"positive", "negative"}, field="label", line=line_number
            )
            source = _require_choice(
                row.get("source"), allowed={"review", "social"}, field="source", line=line_number
            )
            text = row.get("text")
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"line {line_number}: text must be a non-empty string")
            samples.append(Sample(text=text.strip(), label=label, source=source))
    if not samples:
        raise ValueError(f"no samples in {path}")
    return samples


def load_offline_samples() -> list[Sample]:
    """Read the bundled sample file."""
    return load_jsonl_samples(offline_samples_path())


def load_online_samples() -> list[Sample]:
    """SST-2 validation, a slice of IMDB test, and tweet_eval with neutral removed."""
    load_dataset = _import_load_dataset()
    sst2 = load_dataset("glue", "sst2", split="validation")
    imdb = load_dataset("imdb", split="test[:200]")
    tweets = load_dataset("tweet_eval", "sentiment", split="test")
    samples: list[Sample] = []
    samples.extend(
        rows_to_samples(
            sst2, text_key="sentence", label_of=review_label, source="review", limit=872
        )
    )
    samples.extend(
        rows_to_samples(imdb, text_key="text", label_of=review_label, source="review", limit=200)
    )
    samples.extend(
        rows_to_samples(tweets, text_key="text", label_of=social_label, source="social", limit=1000)
    )
    if not any(sample.source == "review" for sample in samples):
        raise RuntimeError("online review samples are empty")
    if not any(sample.source == "social" for sample in samples):
        raise RuntimeError("online social samples are empty")
    return samples


def _import_load_dataset() -> Any:
    try:
        from datasets import load_dataset
    except ImportError as err:
        raise RuntimeError(
            "datasets is not installed. Install the demo extra "
            "(mlflow-flagsmith[demo]) or pass --offline-samples."
        ) from err
    return load_dataset


def _require_choice(value: object, *, allowed: set[str], field: str, line: int) -> str:
    if not isinstance(value, str) or value not in allowed:
        choices = ", ".join(sorted(allowed))
        raise ValueError(f"line {line}: {field} must be one of {choices}")
    return value


def predict_payload(user: User, sample: Sample) -> dict[str, Any]:
    """JSON body for ``/v1/predict``."""
    return {
        "identifier": user.identifier,
        "inputs": [sample.text],
        "traits": {"source": user.source},
    }


def feedback_payload(user: User, *, correct: bool, alias: str) -> dict[str, Any]:
    """JSON body for ``/v1/feedback`` with ``prediction_correct`` 1 or 0."""
    return {
        "identifier": user.identifier,
        "event": PREDICTION_CORRECT,
        "value": 1 if correct else 0,
        "metadata": {"alias": alias, "source": user.source},
    }


def prediction_label(payload: Any) -> str:
    """Read ``positive`` or ``negative`` from a prediction object or a one-row list."""
    record = payload
    if isinstance(payload, list):
        if not payload:
            raise ValueError("empty prediction")
        record = payload[0]
    if not isinstance(record, dict) or "label" not in record:
        raise ValueError("prediction has no label")
    label = str(record["label"]).strip().lower()
    if label not in {"positive", "negative"}:
        raise ValueError(f"prediction label {label!r} is not binary")
    return label


def parse_predict_response(body: Mapping[str, Any]) -> tuple[str, str]:
    """Return ``(alias, label)`` from a ``/v1/predict`` JSON object."""
    alias = body.get("alias")
    if not isinstance(alias, str) or not alias:
        raise ValueError("predict response is missing alias")
    return alias, prediction_label(body.get("prediction"))


def is_correct(predicted: str, truth: str) -> bool:
    """True when the predicted binary label equals the ground truth."""
    return predicted == truth


def percentile(values: Sequence[float], pct: float) -> float:
    """Linear-interpolation percentile. ``pct`` is in ``[0, 100]`` (NumPy's default)."""
    if not values:
        raise ValueError("percentile of empty data")
    if not 0.0 <= pct <= 100.0:
        raise ValueError("pct must be between 0 and 100")
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * (pct / 100.0)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return ordered[low]
    weight = rank - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


def accuracy(correct: int, scored: int) -> float | None:
    """``correct / scored``, or ``None`` when nothing was scored."""
    if scored < 0 or correct < 0 or correct > scored:
        raise ValueError("accuracy counts must satisfy 0 <= correct <= scored")
    if scored == 0:
        return None
    return correct / scored


def summarize(outcomes: Sequence[Outcome]) -> list[AliasSummary]:
    """Per-alias requests, accuracy, latency percentiles, and errors."""
    grouped: dict[str, list[Outcome]] = {}
    for outcome in outcomes:
        grouped.setdefault(outcome.alias, []).append(outcome)
    rows: list[AliasSummary] = []
    for alias in sorted(grouped):
        group = grouped[alias]
        scored = [item for item in group if item.scored]
        correct = sum(1 for item in scored if item.correct)
        latencies = [item.latency_ms for item in group]
        rows.append(
            AliasSummary(
                alias=alias,
                requests=len(group),
                accuracy=accuracy(correct, len(scored)),
                p50_ms=percentile(latencies, 50) if latencies else None,
                p95_ms=percentile(latencies, 95) if latencies else None,
                errors=sum(1 for item in group if item.error),
            )
        )
    return rows


def format_summary(rows: Sequence[AliasSummary]) -> str:
    """Plain-text table. Accuracy is a fraction; latency is milliseconds."""
    if not rows:
        return "no requests completed"
    header = (
        f"{'alias':<12} {'requests':>8} {'accuracy':>8} {'p50_ms':>8} {'p95_ms':>8} {'errors':>8}"
    )
    lines = [header]
    for row in rows:
        accuracy_text = "-" if row.accuracy is None else f"{row.accuracy:.3f}"
        p50 = "-" if row.p50_ms is None else f"{row.p50_ms:.1f}"
        p95 = "-" if row.p95_ms is None else f"{row.p95_ms:.1f}"
        lines.append(
            f"{row.alias:<12} {row.requests:8d} {accuracy_text:>8} "
            f"{p50:>8} {p95:>8} {row.errors:8d}"
        )
    return "\n".join(lines)


def _elapsed_ms(started: float) -> float:
    return (time.perf_counter() - started) * 1000.0


async def send_one(client: httpx.AsyncClient, user: User, sample: Sample) -> Outcome:
    """Predict one sentence and report whether the label matched."""
    started = time.perf_counter()
    try:
        response = await client.post("/v1/predict", json=predict_payload(user, sample))
    except httpx.HTTPError:
        return Outcome("unknown", _elapsed_ms(started), correct=False, error=True, scored=False)
    latency_ms = _elapsed_ms(started)
    if response.status_code != 200:
        return Outcome("unknown", latency_ms, correct=False, error=True, scored=False)
    try:
        alias, label = parse_predict_response(response.json())
    except (ValueError, json.JSONDecodeError):
        return Outcome("unknown", latency_ms, correct=False, error=True, scored=False)
    correct = is_correct(label, sample.label)
    try:
        feedback = await client.post(
            "/v1/feedback",
            json=feedback_payload(user, correct=correct, alias=alias),
        )
    except httpx.HTTPError:
        return Outcome(alias, latency_ms, correct=correct, error=True, scored=True)
    if feedback.status_code != 202:
        return Outcome(alias, latency_ms, correct=correct, error=True, scored=True)
    return Outcome(alias, latency_ms, correct=correct, error=False, scored=True)


async def run_simulation(
    client: httpx.AsyncClient,
    users: Sequence[User],
    samples: Sequence[Sample],
    *,
    concurrency: int,
    rps: float | None,
    duration: float | None,
    sink: list[Outcome] | None = None,
) -> list[Outcome]:
    """Send traffic until each user has been used once, or until ``duration`` seconds.

    ``rps`` caps how fast new requests are started. ``concurrency`` caps how many
    are in flight. Finished requests are appended to ``sink`` (or a fresh list)
    before the coroutine waits again, so a cancel still leaves completed work in
    that list. The same list is returned when the run finishes on its own.
    """
    if not users:
        raise ValueError("users must not be empty")
    if not samples:
        raise ValueError("samples must not be empty")
    if concurrency < 1:
        raise ValueError("concurrency must be >= 1")
    outcomes: list[Outcome] = [] if sink is None else sink
    semaphore = asyncio.Semaphore(concurrency)
    stop = asyncio.Event()
    started = time.perf_counter()
    deadline = None if duration is None else started + duration
    interval = 0.0 if not rps else 1.0 / rps

    async def one(index: int) -> None:
        user = users[index % len(users)]
        sample = pick_sample(samples, user.source, index)
        async with semaphore:
            if stop.is_set():
                return
            outcome = await send_one(client, user, sample)
        outcomes.append(outcome)

    tasks: list[asyncio.Task[None]] = []
    index = 0
    limit = None if deadline is not None else len(users)
    try:
        while limit is None or index < limit:
            if stop.is_set():
                break
            if deadline is not None and time.perf_counter() >= deadline:
                break
            if interval:
                delay = (started + index * interval) - time.perf_counter()
                if delay > 0:
                    await asyncio.sleep(delay)
            if deadline is not None and time.perf_counter() >= deadline:
                break
            inflight = [task for task in tasks if not task.done()]
            if len(inflight) >= concurrency:
                await asyncio.wait(inflight, return_when=asyncio.FIRST_COMPLETED)
            tasks.append(asyncio.create_task(one(index)))
            index += 1
        if tasks:
            await asyncio.gather(*tasks)
    except asyncio.CancelledError:
        stop.set()
        for task in tasks:
            task.cancel()
        # On 3.11+ a cancelled task cannot await cleanup until its cancel count is zero.
        # 3.10 has no cancel count, so catching CancelledError is enough there.
        current = asyncio.current_task()
        if current is not None and sys.version_info >= (3, 11):
            while current.cancelling():
                current.uncancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        raise
    return outcomes


def _positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError as err:
        raise argparse.ArgumentTypeError("must be an integer") from err
    if number < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return number


def _positive_float(value: str) -> float:
    try:
        number = float(value)
    except ValueError as err:
        raise argparse.ArgumentTypeError("must be a number") from err
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be > 0")
    return number


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--router-url", default="http://localhost:8080")
    parser.add_argument("--users", type=_positive_int, default=1000)
    parser.add_argument("--rps", type=_positive_float, default=None)
    parser.add_argument(
        "--duration",
        type=_positive_float,
        default=None,
        help="seconds to send traffic (default: one request per user)",
    )
    parser.add_argument("--concurrency", type=_positive_int, default=20)
    parser.add_argument(
        "--offline-samples",
        action="store_true",
        help="use demo/samples.jsonl instead of downloading SST-2, IMDB, and tweet_eval",
    )
    parser.add_argument("--seed", type=int, default=0, help="shuffle seed for the source mix")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        asyncio.run(_serve(args))
    except KeyboardInterrupt:
        return 130
    return 0


async def _serve(args: argparse.Namespace) -> None:
    """Run traffic and print the summary, including when the task is cancelled."""
    samples = load_offline_samples() if args.offline_samples else load_online_samples()
    users = build_users(args.users, seed=args.seed)
    completed: list[Outcome] = []
    try:
        timeout = httpx.Timeout(30.0)
        async with httpx.AsyncClient(base_url=args.router_url, timeout=timeout) as client:
            await run_simulation(
                client,
                users,
                samples,
                concurrency=args.concurrency,
                rps=args.rps,
                duration=args.duration,
                sink=completed,
            )
    finally:
        print(format_summary(summarize(completed)))


if __name__ == "__main__":
    raise SystemExit(main())
