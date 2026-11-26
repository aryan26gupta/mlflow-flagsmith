"""Flag-routed model serving with atomically swapped registry snapshots."""

from __future__ import annotations

import hashlib
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import structlog

from mlflow_flagsmith.errors import (
    ConfigurationError,
    InvalidFlagValueError,
    InvalidIdentityError,
    PredictionError,
    RouterNotReadyError,
)
from mlflow_flagsmith.ports import (
    ExposureRecorder,
    FlagDecision,
    FlagEvaluator,
    ModelRegistry,
    Predictor,
    TraitValue,
)
from mlflow_flagsmith.routing import FallbackReason, RouteConfig, RouteSource, parse_flag_value

MAX_IDENTIFIER_LENGTH = 1000


@dataclass(frozen=True)
class RoutedPrediction:
    """A prediction plus the routing decision that produced it.

    ``route`` is the effective route: on fallback it is the default alias.
    ``exposure_recorded`` is True only if an exposure event was successfully sent.
    """

    alias: str
    model_version: str
    prediction: Any
    route: RouteConfig
    source: RouteSource
    fallback_reason: FallbackReason | None
    in_experiment: bool
    exposure_recorded: bool
    latency_ms: float


@dataclass(frozen=True)
class _Snapshot:
    versions: Mapping[str, str]
    predictors: Mapping[str, Predictor]


@dataclass(frozen=True)
class _Exposure:
    variant_key: str
    experiment_id: int


@dataclass(frozen=True)
class _Decision:
    alias: str
    route: RouteConfig
    source: RouteSource
    fallback_reason: FallbackReason | None
    in_experiment: bool
    exposure: _Exposure | None = None


def identity_hash(identifier: str) -> str:
    """Return a short, non-reversible tag for logging an identifier."""
    return hashlib.sha256(identifier.encode()).hexdigest()[:12]


class FlagRoutedModel:
    """Routes predictions between registry aliases according to a Flagsmith flag.

    Thread-safe: ``predict`` reads one immutable snapshot reference per call and
    holds no lock while running the model; ``refresh`` swaps the snapshot under a
    lock after loading new versions outside it.

    Exposures are recorded through the optional ``exposure_recorder`` only after a
    successful prediction, and only when the flag's assigned variant was actually
    served (never on kill switch or fallback); recorder failures never fail a request.

    The router does not own the evaluator's or recorder's resources. The caller (composition
    root) must close the Flagsmith client at shutdown.
    """

    def __init__(
        self,
        evaluator: FlagEvaluator,
        registry: ModelRegistry,
        *,
        model_name: str,
        flag_key: str,
        default_alias: str,
        aliases: Sequence[str],
        exposure_recorder: ExposureRecorder | None = None,
        logger: Any = None,
    ) -> None:
        if default_alias not in aliases:
            raise ConfigurationError(f"default_alias {default_alias!r} must be in aliases")
        self._evaluator = evaluator
        self._registry = registry
        self._exposure_recorder = exposure_recorder
        self._model_name = model_name
        self._flag_key = flag_key
        self._default_alias = default_alias
        self._aliases = tuple(dict.fromkeys(aliases))
        self._log = (logger or structlog.get_logger("mlflow_flagsmith.router")).bind(
            model_name=model_name, flag_key=flag_key
        )
        self._snapshot: _Snapshot | None = None
        self._swap_lock = threading.Lock()
        self._refresh_lock = threading.Lock()

    @property
    def ready(self) -> bool:
        """True after the first successful ``refresh``."""
        return self._read_snapshot() is not None

    def refresh(self) -> None:
        """Re-resolve aliases and swap in a new snapshot.

        Raises if the default alias cannot be resolved or loaded, leaving the
        previous snapshot in place. A failure on another alias is logged; the alias
        keeps its previous version if it had one (stale), otherwise it is left out
        and routes to the default as ``UNKNOWN_ALIAS``.
        """
        with self._refresh_lock:
            current = self._read_snapshot()
            versions: dict[str, str] = {}
            predictors: dict[str, Predictor] = {}
            for alias in self._alias_order():
                self._refresh_alias(alias, current, versions, predictors)
            with self._swap_lock:
                self._snapshot = _Snapshot(versions=versions, predictors=predictors)
        self._log.info("router_refreshed", versions=versions)

    def _read_snapshot(self) -> _Snapshot | None:
        with self._swap_lock:
            return self._snapshot

    def _alias_order(self) -> list[str]:
        others = [alias for alias in self._aliases if alias != self._default_alias]
        return [self._default_alias, *others]

    def _refresh_alias(
        self,
        alias: str,
        current: _Snapshot | None,
        versions: dict[str, str],
        predictors: dict[str, Predictor],
    ) -> None:
        cached = current.predictors if current else {}
        try:
            version = self._registry.resolve_alias(self._model_name, alias)
            if version not in predictors:
                predictors[version] = (
                    cached[version]
                    if version in cached
                    else self._registry.load(self._model_name, version)
                )
        except Exception as err:
            if alias == self._default_alias:
                raise
            self._keep_stale(alias, err, current, versions, predictors)
            return
        versions[alias] = version

    def _keep_stale(
        self,
        alias: str,
        err: Exception,
        current: _Snapshot | None,
        versions: dict[str, str],
        predictors: dict[str, Predictor],
    ) -> None:
        previous = current.versions.get(alias) if current else None
        stale = current is not None and previous is not None
        self._log.error(
            "alias_refresh_failed", alias=alias, error=str(err), stale=stale, exc_info=True
        )
        if current is not None and previous is not None:
            versions[alias] = previous
            predictors[previous] = current.predictors[previous]

    def predict(
        self,
        identifier: str,
        data: Any,
        traits: Mapping[str, TraitValue] | None = None,
    ) -> RoutedPrediction:
        """Route ``identifier`` to an alias and run the model on ``data``."""
        started = time.perf_counter()
        identifier = _validate_identifier(identifier)
        snapshot = self._read_snapshot()
        if snapshot is None:
            raise RouterNotReadyError("router has not completed its first refresh")
        tag = identity_hash(identifier)
        decision = self._decide(identifier, tag, traits, snapshot)
        version = snapshot.versions[decision.alias]
        prediction = self._run_model(snapshot, decision.alias, version, data)
        exposure_recorded = self._record_exposure(decision, identifier, tag, traits)
        latency_ms = (time.perf_counter() - started) * 1000
        reason = decision.fallback_reason
        self._log.debug(
            "routed_prediction",
            identity_hash=tag,
            alias=decision.alias,
            model_version=version,
            source=decision.source.value,
            fallback_reason=reason.value if reason else None,
            in_experiment=decision.in_experiment,
            exposure_recorded=exposure_recorded,
            latency_ms=latency_ms,
        )
        return RoutedPrediction(
            alias=decision.alias,
            model_version=version,
            prediction=prediction,
            route=decision.route,
            source=decision.source,
            fallback_reason=reason,
            in_experiment=decision.in_experiment,
            exposure_recorded=exposure_recorded,
            latency_ms=latency_ms,
        )

    @staticmethod
    def _run_model(snapshot: _Snapshot, alias: str, version: str, data: Any) -> Any:
        try:
            return snapshot.predictors[version].predict(data)
        except Exception as err:
            raise PredictionError(
                f"model prediction failed for alias {alias!r} version {version!r}",
                alias=alias,
                model_version=version,
            ) from err

    def _record_exposure(
        self,
        decision: _Decision,
        identifier: str,
        tag: str,
        traits: Mapping[str, TraitValue] | None,
    ) -> bool:
        exposure = decision.exposure
        if self._exposure_recorder is None or exposure is None:
            return False
        try:
            self._exposure_recorder.record_exposure(
                self._flag_key, identifier, exposure.variant_key, exposure.experiment_id, traits
            )
        except Exception:
            self._log.warning("exposure_recording_failed", identity_hash=tag, exc_info=True)
            return False
        return True

    def _decide(
        self,
        identifier: str,
        tag: str,
        traits: Mapping[str, TraitValue] | None,
        snapshot: _Snapshot,
    ) -> _Decision:
        try:
            flag = self._evaluator.evaluate(self._flag_key, identifier, traits)
        except Exception:
            self._log.warning("flag_evaluation_failed", identity_hash=tag, exc_info=True)
            return self._fallback(FallbackReason.EVALUATION_ERROR, False)
        if not flag.enabled:
            return _Decision(
                self._default_alias,
                RouteConfig(alias=self._default_alias),
                RouteSource.FLAG_DISABLED,
                None,
                flag.in_experiment,
            )
        return self._decide_enabled(flag, tag, snapshot)

    def _decide_enabled(self, flag: FlagDecision, tag: str, snapshot: _Snapshot) -> _Decision:
        try:
            route = parse_flag_value(flag.value)
        except InvalidFlagValueError as err:
            self._log.warning("invalid_flag_value", identity_hash=tag, error=str(err))
            return self._fallback(FallbackReason.INVALID_FLAG_VALUE, flag.in_experiment)
        if route.alias not in snapshot.versions:
            self._log.warning("unknown_alias", identity_hash=tag, alias=route.alias)
            return self._fallback(FallbackReason.UNKNOWN_ALIAS, flag.in_experiment)
        return _Decision(
            route.alias,
            route,
            RouteSource.FLAG,
            None,
            flag.in_experiment,
            _exposure_for(flag, route.alias),
        )

    def _fallback(self, reason: FallbackReason, in_experiment: bool) -> _Decision:
        return _Decision(
            self._default_alias,
            RouteConfig(alias=self._default_alias),
            RouteSource.FALLBACK,
            reason,
            in_experiment,
        )


def _exposure_for(flag: FlagDecision, served_alias: str) -> _Exposure | None:
    if not flag.in_experiment or flag.variant_key is None or flag.experiment_id is None:
        return None
    if flag.variant_key != served_alias:
        return None
    return _Exposure(flag.variant_key, flag.experiment_id)


def _validate_identifier(identifier: object) -> str:
    if not isinstance(identifier, str):
        raise InvalidIdentityError("identifier must be a string")
    stripped = identifier.strip()
    if not stripped:
        raise InvalidIdentityError("identifier must not be empty")
    if len(stripped) > MAX_IDENTIFIER_LENGTH:
        raise InvalidIdentityError(f"identifier exceeds {MAX_IDENTIFIER_LENGTH} characters")
    return stripped
