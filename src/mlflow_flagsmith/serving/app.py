"""FastAPI application factory for flag-routed inference.

Shutdown chain (this process does not install signal handlers):

1. Uvicorn receives SIGTERM or SIGINT and stops accepting connections.
2. It waits up to ``timeout_graceful_shutdown`` for in-flight requests.
3. It runs this lifespan's shutdown, which marks the app not-ready and calls
   ``runtime.close()`` exactly once.
4. ``close`` refuses new conversions, joins the alias refresher inside the single
   shutdown budget, then flushes the Flagsmith client (at least 0.5s of that budget
   is reserved for the flush, so ``close`` can outlast the budget by that much).

``/healthz`` stays 200 during that drain so a liveness probe does not SIGKILL the
process while events are still flushing. ``/readyz`` goes 503 as soon as shutdown
starts, which is what should take the process out of a load balancer.
"""

from __future__ import annotations

import threading
from collections.abc import Mapping, Sequence
from contextlib import asynccontextmanager
from typing import Any, cast

import structlog
from fastapi import APIRouter, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, generate_latest
from starlette.concurrency import run_in_threadpool

from mlflow_flagsmith import __version__
from mlflow_flagsmith.config import ServeSettings
from mlflow_flagsmith.errors import (
    InputLimitError,
    InvalidConversionError,
    InvalidIdentityError,
    MlflowFlagsmithError,
    PredictionError,
    RouterNotReadyError,
    UnserialisablePredictionError,
)
from mlflow_flagsmith.identity import identity_hash, validate_identifier
from mlflow_flagsmith.router import RoutedPrediction
from mlflow_flagsmith.serving.metrics import (
    FEEDBACK_ACCEPTED,
    FEEDBACK_INVALID,
    FEEDBACK_NOT_ACCEPTED,
    NO_FALLBACK,
    REASON_OVERLOAD,
    REASON_TOO_LARGE,
    AppMetrics,
    RuntimeStatsCollector,
    build_metrics,
)
from mlflow_flagsmith.serving.middleware import (
    BodySizeLimitMiddleware,
    RequestContextMiddleware,
    predict_log_fields,
)
from mlflow_flagsmith.serving.protocols import RuntimeFactory, ServingRuntime
from mlflow_flagsmith.serving.schemas import FeedbackRequest, PredictRequest, input_rows
from mlflow_flagsmith.serving.serialize import to_jsonable

_LOG = structlog.get_logger("mlflow_flagsmith.serving")


class InFlightGate:
    """A non-blocking permit for ``max_in_flight`` predictions.

    ``try_acquire`` fails immediately when every permit is taken, so a saturated
    server responds 503 instead of queueing work on the thread pool.
    """

    def __init__(self, limit: int) -> None:
        if limit < 1:
            raise ValueError("max_in_flight must be >= 1")
        self._limit = limit
        self._lock = threading.Lock()
        self._in_flight = 0

    def try_acquire(self) -> bool:
        """Take one permit. Return ``False`` without waiting when none are free."""
        with self._lock:
            if self._in_flight >= self._limit:
                return False
            self._in_flight += 1
            return True

    def release(self) -> None:
        """Return one permit. Only call after a successful ``try_acquire``."""
        with self._lock:
            if self._in_flight <= 0:
                raise RuntimeError("in-flight permit released too many times")
            self._in_flight -= 1


def create_app(
    runtime: ServingRuntime | RuntimeFactory,
    *,
    settings: ServeSettings,
    extra_routers: Sequence[APIRouter] = (),
    registry: CollectorRegistry | None = None,
) -> FastAPI:
    """Build the inference API around ``runtime``.

    ``runtime`` may be a started-later instance or a zero-argument factory. The
    factory is called from the lifespan, so construction (and the Flagsmith client)
    happens at startup and ``close`` can release it if ``start`` fails.

    ``extra_routers`` are included as-is. ``serve`` mounts the audit webhook router here.

    ``registry`` defaults to a fresh ``CollectorRegistry``, not the process-global
    one, so two apps (and two tests) do not share samples.
    """
    metrics_registry = registry if registry is not None else CollectorRegistry()
    metrics = build_metrics(metrics_registry, settings.aliases)
    factory = _as_factory(runtime)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> Any:
        app.state.shutting_down = False
        started: ServingRuntime | None = None
        try:
            started = factory()
            app.state.runtime = started
            try:
                started.start()
            except Exception as err:
                # The runtime's client exists even when the first refresh fails.
                # Close it so a failed boot does not leak the Flagsmith threads.
                _LOG.error("serve_start_failed", error_type=type(err).__name__)
                _close_quietly(started)
                app.state.runtime = None
                started = None
                raise
            _LOG.info("serve_started")
            yield
        finally:
            app.state.shutting_down = True
            if started is not None:
                _LOG.info("serve_stopping")
                started.close()
                started = None

    app = FastAPI(
        title="mlflow-flagsmith",
        version=__version__,
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.metrics = metrics
    app.state.log = _LOG
    app.state.runtime = None
    app.state.shutting_down = False
    app.state.gate = InFlightGate(settings.max_in_flight)
    app.state.registry = metrics_registry

    metrics_registry.register(
        RuntimeStatsCollector(
            lambda: app.state.runtime,
            lambda: bool(app.state.shutting_down),
        )
    )

    def _reject_large() -> None:
        metrics.rejected.labels(reason=REASON_TOO_LARGE).inc()

    # Added last runs first: request id and access log wrap the body-size check.
    app.add_middleware(
        BodySizeLimitMiddleware,
        max_bytes=settings.max_body_bytes,
        on_too_large=_reject_large,
    )
    app.add_middleware(RequestContextMiddleware)

    app.include_router(_api_router())
    for extra in extra_routers:
        app.include_router(extra)

    _install_exception_handlers(app)
    return app


def _as_factory(runtime: ServingRuntime | RuntimeFactory) -> RuntimeFactory:
    predict = getattr(runtime, "predict", None)
    start = getattr(runtime, "start", None)
    if callable(predict) and callable(start):
        held = cast(ServingRuntime, runtime)
        return lambda: held
    if not callable(runtime):
        raise TypeError("runtime must be a RouterRuntime-like instance or a zero-argument factory")
    return runtime


def _close_quietly(runtime: ServingRuntime) -> None:
    try:
        runtime.close()
    except Exception as err:
        _LOG.error("serve_close_failed", error_type=type(err).__name__)


def _api_router() -> APIRouter:
    router = APIRouter()

    @router.get("/healthz")
    async def healthz() -> dict[str, str]:
        """Liveness: the process can answer. Stays 200 while shutting down."""
        return {"status": "ok"}

    @router.get("/readyz")
    async def readyz(request: Request) -> JSONResponse:
        """Readiness: 200 only when the runtime is up and the process is not draining."""
        ready = _is_ready(request)
        return JSONResponse(
            {"status": "ready" if ready else "not_ready"},
            status_code=200 if ready else 503,
        )

    @router.get("/metrics")
    async def metrics(request: Request) -> Response:
        """Prometheus text exposition for this app's private registry."""
        payload = generate_latest(request.app.state.registry)
        return Response(content=payload, media_type=CONTENT_TYPE_LATEST)

    @router.post("/v1/predict")
    async def predict(body: PredictRequest, request: Request) -> JSONResponse:
        """Route ``identifier`` and run the model off the event loop."""
        settings: ServeSettings = request.app.state.settings
        metrics: AppMetrics = request.app.state.metrics
        identifier = validate_identifier(body.identifier)
        # Hash only. The raw identifier is never written to request.state or the log.
        _annotate_predict(request, identity_hash=identity_hash(identifier))
        if input_rows(body.inputs) > settings.max_inputs:
            raise InputLimitError("inputs exceed the configured maximum length")
        if not _is_ready(request):
            raise RouterNotReadyError("runtime is not ready")
        gate: InFlightGate = request.app.state.gate
        if not gate.try_acquire():
            metrics.rejected.labels(reason=REASON_OVERLOAD).inc()
            return _overload(request)
        try:
            # The permit is held across the thread-pool hop so a saturated server
            # never queues inference behind the anyio default thread limiter.
            rendered = await run_in_threadpool(
                _predict_in_worker,
                request.app.state.runtime,
                identifier,
                body.inputs,
                body.traits,
                str(request.state.request_id),
            )
        finally:
            gate.release()
        return _prediction_response(request, rendered)

    @router.post("/v1/feedback", status_code=202)
    async def feedback(body: FeedbackRequest, request: Request) -> JSONResponse:
        """Hand a conversion to the runtime.

        HTTP 202 means the request was valid and was processed. ``accepted`` is false
        when the tracker declined it: events are disabled, the runtime is closed, or
        the sink failed and was isolated. That is not a client error. A 5xx would
        invite retries that cannot succeed while the tracker is disabled or closed,
        and sink failures are already counted and logged. Callers that need a
        delivery signal should read ``accepted``.

        A runtime that was never started (no lifespan) is 503. A closed runtime still
        answers 202 with ``accepted: false``.
        """
        runtime: ServingRuntime | None = request.app.state.runtime
        if runtime is None:
            raise RouterNotReadyError("runtime is not ready")
        metrics: AppMetrics = request.app.state.metrics
        try:
            identifier = validate_identifier(body.identifier)
        except InvalidIdentityError:
            metrics.feedback.labels(result=FEEDBACK_INVALID).inc()
            raise
        try:
            accepted = await run_in_threadpool(
                _feedback_in_worker,
                runtime,
                identifier,
                body.event,
                body.value,
                body.metadata,
                str(request.state.request_id),
            )
        except (InvalidConversionError, InvalidIdentityError):
            metrics.feedback.labels(result=FEEDBACK_INVALID).inc()
            raise
        label = FEEDBACK_ACCEPTED if accepted else FEEDBACK_NOT_ACCEPTED
        metrics.feedback.labels(result=label).inc()
        return JSONResponse({"accepted": accepted}, status_code=202)

    return router


def _is_ready(request: Request) -> bool:
    runtime: ServingRuntime | None = request.app.state.runtime
    if runtime is None or request.app.state.shutting_down:
        return False
    return bool(runtime.ready)


def _overload(request: Request) -> JSONResponse:
    settings: ServeSettings = request.app.state.settings
    return JSONResponse(
        {"detail": "server is at capacity"},
        status_code=503,
        headers={"Retry-After": str(settings.retry_after_seconds)},
    )


def _predict_in_worker(
    runtime: ServingRuntime,
    identifier: str,
    inputs: Any,
    traits: Mapping[str, Any] | None,
    request_id: str,
) -> tuple[RoutedPrediction, Any]:
    # The thread pool does not inherit the request task's contextvars.
    structlog.contextvars.bind_contextvars(request_id=request_id)
    try:
        prediction = runtime.predict(identifier, inputs, traits)
        try:
            payload = to_jsonable(prediction.prediction)
        except UnserialisablePredictionError as err:
            raise UnserialisablePredictionError(
                err.value_type, alias=prediction.alias, model_version=prediction.model_version
            ) from err
        return prediction, payload
    finally:
        structlog.contextvars.unbind_contextvars("request_id")


def _feedback_in_worker(
    runtime: ServingRuntime,
    identifier: str,
    event: str,
    value: Any,
    metadata: Mapping[str, Any] | None,
    request_id: str,
) -> bool:
    structlog.contextvars.bind_contextvars(request_id=request_id)
    try:
        return bool(runtime.track_conversion(identifier, event, value, metadata))
    finally:
        structlog.contextvars.unbind_contextvars("request_id")


def _prediction_response(request: Request, rendered: tuple[RoutedPrediction, Any]) -> JSONResponse:
    result, payload = rendered
    metrics: AppMetrics = request.app.state.metrics
    alias = metrics.alias(result.alias)
    reason = result.fallback_reason.value if result.fallback_reason else NO_FALLBACK
    metrics.predictions.labels(
        alias=alias, source=result.source.value, fallback_reason=reason
    ).inc()
    metrics.latency.labels(alias=alias).observe(max(float(result.latency_ms), 0.0) / 1000.0)
    if result.exposure_recorded:
        metrics.exposures.labels(alias=alias).inc()
    # The access log keeps the real alias; only the metric label is bounded.
    _annotate_predict(
        request,
        alias=result.alias,
        source=result.source.value,
        fallback_reason=reason,
    )
    fallback = result.fallback_reason.value if result.fallback_reason else None
    return JSONResponse(
        {
            "prediction": payload,
            "alias": result.alias,
            "model_version": result.model_version,
            "source": result.source.value,
            "fallback_reason": fallback,
            "in_experiment": result.in_experiment,
            "exposure_recorded": result.exposure_recorded,
            "latency_ms": result.latency_ms,
            "request_id": request.state.request_id,
        }
    )


def _annotate_predict(request: Request, **fields: Any) -> None:
    """Merge safe predict fields onto the request for the access log."""
    current = getattr(request.state, "predict_access", None)
    merged: dict[str, Any] = dict(current) if isinstance(current, dict) else {}
    merged.update(fields)
    request.state.predict_access = predict_log_fields(merged)


def _install_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse({"detail": _safe_validation_errors(exc)}, status_code=422)

    @app.exception_handler(InputLimitError)
    async def input_limit(request: Request, exc: InputLimitError) -> JSONResponse:
        del request, exc
        return JSONResponse(
            {"detail": "inputs exceed the configured maximum length"}, status_code=422
        )

    @app.exception_handler(InvalidIdentityError)
    async def invalid_identity(request: Request, exc: InvalidIdentityError) -> JSONResponse:
        del request, exc
        return JSONResponse({"detail": "invalid identifier"}, status_code=422)

    @app.exception_handler(InvalidConversionError)
    async def invalid_conversion(request: Request, exc: InvalidConversionError) -> JSONResponse:
        del request
        # Conversion messages describe the rule that failed, not the identifier or value.
        return JSONResponse({"detail": str(exc)}, status_code=422)

    @app.exception_handler(RouterNotReadyError)
    async def not_ready(request: Request, exc: RouterNotReadyError) -> JSONResponse:
        del request, exc
        return JSONResponse({"detail": "runtime is not ready"}, status_code=503)

    @app.exception_handler(PredictionError)
    async def prediction_failed(request: Request, exc: PredictionError) -> JSONResponse:
        metrics: AppMetrics = request.app.state.metrics
        metrics.prediction_errors.labels(alias=metrics.alias(exc.alias)).inc()
        _annotate_predict(request, alias=exc.alias)
        request.app.state.log.error(
            "prediction_failed",
            error_type=type(exc).__name__,
            alias=metrics.alias(exc.alias),
            model_version=exc.model_version,
        )
        detail = f"prediction failed for alias {exc.alias!r} version {exc.model_version!r}"
        return JSONResponse({"detail": detail}, status_code=500)

    @app.exception_handler(UnserialisablePredictionError)
    async def unserialisable(request: Request, exc: UnserialisablePredictionError) -> JSONResponse:
        metrics: AppMetrics = request.app.state.metrics
        if exc.alias is not None:
            alias = metrics.alias(exc.alias)
            metrics.prediction_errors.labels(alias=alias).inc()
            _annotate_predict(request, alias=alias)
        request.app.state.log.error(
            "prediction_not_serialisable",
            error_type=type(exc).__name__,
            value_type=exc.value_type,
        )
        return JSONResponse({"detail": "prediction could not be serialized"}, status_code=500)

    @app.exception_handler(MlflowFlagsmithError)
    async def domain_error(request: Request, exc: MlflowFlagsmithError) -> JSONResponse:
        request.app.state.log.error("domain_error", error_type=type(exc).__name__)
        return JSONResponse({"detail": "internal error"}, status_code=500)

    @app.exception_handler(Exception)
    async def unhandled(request: Request, exc: Exception) -> JSONResponse:
        request.app.state.log.error("unhandled_error", error_type=type(exc).__name__)
        return JSONResponse({"detail": "internal error"}, status_code=500)


def _safe_validation_errors(exc: RequestValidationError) -> list[dict[str, Any]]:
    """Validation errors without the submitted values (identifiers, inputs, traits)."""
    safe: list[dict[str, Any]] = []
    for err in exc.errors():
        message = str(err.get("msg", "invalid request"))
        error_type = str(err.get("type", "value_error"))
        if error_type == "json_invalid" or error_type.startswith("json_"):
            message = "request body is not valid JSON"
        loc = err.get("loc", ())
        safe.append({"loc": [str(part) for part in loc], "msg": message, "type": error_type})
    return safe
