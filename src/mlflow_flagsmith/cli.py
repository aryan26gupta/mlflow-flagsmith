"""Command-line interface: ``sync``, ``experiment``, ``warehouse``, ``doctor``, ``webhook``
and ``serve``.

Every mutating command is a **dry run** unless ``--apply`` is given: it prints the plan and
exits ``3`` if changes are pending. Exit codes: ``0`` ok / applied, ``1`` error (including
bad arguments), ``2`` blocked, ``3`` dry run with pending changes. API credentials come
from the environment only (``MLFLOW_FLAGSMITH_ADMIN_API_KEY`` / ``..._ADMIN_USER_TOKEN``);
they are deliberately not CLI flags, so they never reach shell history or ``ps``.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, replace
from typing import Any, NoReturn, TextIO

import structlog
from pydantic import ValidationError

from mlflow_flagsmith import __version__
from mlflow_flagsmith.adapters.flagsmith_admin import (
    AuthScheme,
    FlagsmithAdminClient,
    FlagsmithExperimentLookup,
    FlagsmithFlagStateLookup,
)
from mlflow_flagsmith.capabilities import experimentation_blocker
from mlflow_flagsmith.config import AdminSettings, AuditSettings, RouterSettings, ServeSettings
from mlflow_flagsmith.doctor import run_doctor
from mlflow_flagsmith.errors import MlflowFlagsmithError
from mlflow_flagsmith.experiments import (
    AGGREGATIONS,
    DECISIONS,
    DIRECTIONS,
    EXPECTED_DIRECTIONS,
    CreateRequest,
    ExperimentExecutor,
    build_status,
    plan_complete,
    plan_create,
    plan_start,
    read_experiment_context,
)
from mlflow_flagsmith.planning import (
    EXIT_ERROR,
    EXIT_OK,
    ApplyResult,
    Plan,
    exit_code,
    render_json,
    render_text,
)
from mlflow_flagsmith.ports import FlagsmithAdminPort, RegistryAliasReader
from mlflow_flagsmith.sync import (
    SyncExecutor,
    build_desired_state,
    parse_weights,
    plan_sync,
    read_current_state,
    render_desired_summary,
)
from mlflow_flagsmith.warehouse import WarehouseExecutor, plan_warehouse, read_assessment
from mlflow_flagsmith.webhook_admin import register_webhook_command

AdminFactory = Callable[[AdminSettings, AuthScheme], FlagsmithAdminPort]
ReaderFactory = Callable[[AdminSettings], RegistryAliasReader]


def _default_admin(settings: AdminSettings, scheme: AuthScheme) -> FlagsmithAdminPort:
    return FlagsmithAdminClient.from_settings(settings, scheme)


def _default_reader(settings: AdminSettings) -> RegistryAliasReader:
    from mlflow import MlflowClient

    from mlflow_flagsmith.adapters.mlflow_registry import MlflowAliasReader

    return MlflowAliasReader(MlflowClient(tracking_uri=settings.mlflow_tracking_uri))


@dataclass(frozen=True)
class CliDeps:
    """Factories for the external systems, so tests can substitute fakes."""

    admin: AdminFactory = _default_admin
    reader: ReaderFactory = _default_reader


class _Parser(argparse.ArgumentParser):
    """Argparse that exits ``1`` on usage errors, so exit code ``2`` always means "blocked"."""

    def error(self, message: str) -> NoReturn:
        self.print_usage(sys.stderr)
        self.exit(EXIT_ERROR, f"{self.prog}: error: {message}\n")


def _common_options() -> _Parser:
    common = _Parser(add_help=False)
    group = common.add_argument_group("connection (flags override MLFLOW_FLAGSMITH_* env vars)")
    group.add_argument("--admin-api-url", help="Admin API base, e.g. http://localhost:8000/api/v1/")
    group.add_argument(
        "--environment-key",
        help="Flagsmith *client-side* environment key used in admin URLs (not the ser.* SDK key)",
    )
    group.add_argument("--project-id", type=int)
    group.add_argument("--model-name", help="MLflow registered model")
    group.add_argument("--flag-key", help="Flagsmith feature name")
    group.add_argument("--default-alias", help="control alias (default: champion)")
    group.add_argument("--aliases", help="restrict synced aliases (comma-separated)")
    group.add_argument("--mlflow-tracking-uri")
    group.add_argument(
        "--events-api-url", help="SDK events URL to check against the warehouse mode"
    )
    group.add_argument("--timeout", dest="admin_timeout_seconds", type=float)
    group.add_argument(
        "--auth",
        choices=("api-key", "token"),
        default="api-key",
        help="api-key: master API key (default); token: user token "
        "(MLFLOW_FLAGSMITH_ADMIN_USER_TOKEN)",
    )
    common.add_argument("--output", choices=("text", "json"), default="text")
    common.add_argument("-v", "--verbose", action="store_true", help="log API activity to stderr")
    return common


def _apply_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--apply",
        action="store_true",
        help="make the changes (default: dry run, print the plan only)",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = _Parser(
        prog="mlflow-flagsmith",
        description="MLflow plugin for routing inference between Model Registry aliases "
        "via Flagsmith. Mutating commands are dry runs unless --apply is given.",
        epilog="Exit codes: 0 ok/applied, 1 error, 2 blocked, 3 dry run with pending changes.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", parser_class=_Parser)
    common = _common_options()

    sync = sub.add_parser(
        "sync", parents=[common], help="sync registry aliases to Flagsmith variants and weights"
    )
    _apply_option(sync)
    sync.add_argument(
        "--weights",
        help="per-alias percentages, e.g. challenger=20,social=10; control gets the "
        "remainder; omitted aliases keep their current allocation",
    )
    sync.add_argument(
        "--prune", action="store_true", help="delete variants missing from the registry"
    )
    sync.add_argument("--enable", action="store_true", help="enable the flag in this environment")

    experiment = sub.add_parser("experiment", help="manage the experiment on the routing flag")
    exp_sub = experiment.add_subparsers(
        dest="experiment_command", required=True, parser_class=_Parser
    )
    create = exp_sub.add_parser(
        "create", parents=[common], help="create an experiment (status created)"
    )
    _apply_option(create)
    create.add_argument("--name", help="experiment name (default: <flag>-experiment)")
    create.add_argument("--hypothesis", default="Challenger improves the metric over control")
    create.add_argument(
        "--metric-event", required=True, help="warehouse event the metric aggregates"
    )
    create.add_argument("--metric-name", help="metric name (default: '<event> (<aggregation>)')")
    create.add_argument("--aggregation", choices=AGGREGATIONS, default="mean")
    create.add_argument("--direction", choices=DIRECTIONS, default="up", help="which way is better")
    create.add_argument("--expected-direction", choices=EXPECTED_DIRECTIONS, default="increase")
    create.add_argument(
        "--rollout-percentage", type=float, default=100.0, help="share of identities enrolled"
    )
    create.add_argument(
        "--weights", help="variant percentages within the cohort (default: current allocations)"
    )
    start = exp_sub.add_parser("start", parents=[common], help="start (or resume) the experiment")
    _apply_option(start)
    start.add_argument("--experiment-id", type=int)
    complete = exp_sub.add_parser(
        "complete", parents=[common], help="complete with a rollout decision"
    )
    _apply_option(complete)
    complete.add_argument("--experiment-id", type=int)
    complete.add_argument(
        "--decision",
        choices=DECISIONS,
        required=True,
        help="control: serve the default alias; variant: serve --variant to everyone; "
        "disable: turn the flag off",
    )
    complete.add_argument("--variant", help="alias to roll out (with --decision variant)")
    status = exp_sub.add_parser("status", parents=[common], help="show status and results")
    status.add_argument("--experiment-id", type=int)

    warehouse = sub.add_parser("warehouse", help="manage the environment's warehouse connection")
    wh_sub = warehouse.add_subparsers(dest="warehouse_command", required=True, parser_class=_Parser)
    ensure = wh_sub.add_parser(
        "ensure", parents=[common], help="make sure the connection is Flagsmith database mode"
    )
    _apply_option(ensure)
    ensure.add_argument(
        "--overwrite",
        action="store_true",
        help="allow replacing a deliberately configured (non-managed) warehouse",
    )

    sub.add_parser("doctor", parents=[common], help="read-only health checks")

    webhook = sub.add_parser("webhook", help="manage the Flagsmith audit webhook")
    wh_sub = webhook.add_subparsers(dest="webhook_command", required=True, parser_class=_Parser)
    register = wh_sub.add_parser(
        "register",
        parents=[common],
        help="create or update the environment webhook (secret from "
        "MLFLOW_FLAGSMITH_WEBHOOK_SECRET, never a flag)",
    )
    _apply_option(register)
    register.add_argument("--url", required=True, help="http(s) URL Flagsmith should POST to")
    register.add_argument(
        "--allow-unsigned",
        action="store_true",
        help="register with no signing secret (local dev only)",
    )
    _add_serve_parser(sub)
    return parser


def _add_serve_parser(sub: Any) -> None:
    """``serve`` is intentionally not a child of the admin connection flags.

    It reads ``RouterSettings`` and ``ServeSettings`` from the environment (host, port
    and log level can be overridden). Keeping the parser self-contained means another
    subcommand can be added beside it without sharing admin options it does not use.
    """
    serve = sub.add_parser(
        "serve",
        help="serve the flag-routed inference API (one runtime, one worker)",
        description="Serve the flag-routed inference API with one runtime and one worker. "
        "Each process has its own Flagsmith client; do not run multiple uvicorn workers.",
    )
    serve.add_argument("--host", help="bind address (default: 127.0.0.1 or MLFLOW_FLAGSMITH_HOST)")
    serve.add_argument(
        "--port", type=int, help="bind port (default: 8080 or MLFLOW_FLAGSMITH_PORT)"
    )
    serve.add_argument(
        "--log-level",
        choices=("debug", "info", "warning", "error", "critical"),
        help="log level (default: info or MLFLOW_FLAGSMITH_LOG_LEVEL)",
    )


_SETTING_FLAGS = (
    "admin_api_url", "environment_key", "project_id", "model_name", "flag_key",
    "default_alias", "aliases", "mlflow_tracking_uri", "events_api_url", "admin_timeout_seconds",
)  # fmt: skip


def settings_from_args(args: argparse.Namespace) -> AdminSettings:
    """Build settings: CLI flags (when given) override ``MLFLOW_FLAGSMITH_*`` variables."""
    overrides = {
        name: getattr(args, name)
        for name in _SETTING_FLAGS
        if getattr(args, name, None) is not None
    }
    return AdminSettings(**overrides)


def _configure_logging(verbose: bool) -> None:
    level = logging.INFO if verbose else logging.WARNING
    structlog.configure(
        processors=[
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.dev.ConsoleRenderer(colors=False),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(level),
        logger_factory=structlog.PrintLoggerFactory(sys.stderr),
        cache_logger_on_first_use=False,
    )


def main(
    argv: Sequence[str] | None = None,
    *,
    deps: CliDeps | None = None,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> int:
    """Run the CLI and return a process exit code."""
    out = stdout or sys.stdout
    err = stderr or sys.stderr
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        print(f"mlflow-flagsmith {__version__}", file=out)
        parser.print_usage(out)
        return EXIT_OK
    saved_logging_config = structlog.get_config()
    _configure_logging(getattr(args, "verbose", False))
    try:
        if args.command == "serve":
            return _cmd_serve(args)
        settings = settings_from_args(args)
        return _dispatch(args, settings, deps or CliDeps(), out)
    except ValidationError as error:
        # Print locations and messages only: pydantic's default text echoes input values.
        for item in error.errors():
            where = ".".join(str(part) for part in item["loc"])
            print(f"error: invalid setting {where}: {item['msg']}", file=err)
        return EXIT_ERROR
    except MlflowFlagsmithError as error:
        print(f"error: {error}", file=err)
        return EXIT_ERROR
    finally:
        # The CLI sends logs to stderr; do not leak that process-wide config to callers.
        structlog.configure(**saved_logging_config)


def _serve_overrides(args: argparse.Namespace) -> dict[str, Any]:
    overrides: dict[str, Any] = {}
    for name in ("host", "port", "log_level"):
        value = getattr(args, name, None)
        if value is not None:
            overrides[name] = value
    return overrides


def _configure_serve_logging(level_name: str) -> None:
    """JSON logs on stderr, with the per-request id merged in from context vars."""
    level = int(getattr(logging, level_name.upper()))
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(level),
        logger_factory=structlog.PrintLoggerFactory(sys.stderr),
        cache_logger_on_first_use=False,
    )


def _graceful_shutdown_seconds(budget: float) -> int:
    """How long uvicorn waits for lifespan shutdown, given the runtime's budget.

    ``RouterRuntime.close`` may spend the whole budget joining the refresher and still
    use a 0.5s floor for the Flagsmith flush, so it can outlast ``budget`` by that much.
    Uvicorn takes a whole number of seconds. Rounding the budget up and adding one
    keeps it from cancelling ``close`` mid-flush.
    """
    return math.ceil(budget) + 1


def _cmd_serve(args: argparse.Namespace) -> int:
    """Serve one ``RouterRuntime`` with a single uvicorn worker.

    Uvicorn owns SIGTERM and SIGINT. On either signal it stops accepting connections,
    waits for in-flight requests up to ``timeout_graceful_shutdown``, then runs the app
    lifespan, which calls ``runtime.close()`` once. This command does not install its
    own signal handlers.

    ``workers`` is fixed at 1. A worker is a process: several workers would be several
    runtimes, each with its own Flagsmith client and refresher. Scale by running more
    processes, each invoking ``serve`` once.
    """
    # Fields come from the environment; the CLI only overrides the serve bind options.
    router_settings = RouterSettings()
    serve_settings = ServeSettings(**_serve_overrides(args))
    _configure_serve_logging(serve_settings.log_level)

    # Imported here so ``sync`` / ``doctor`` work without the serve extra installed.
    import uvicorn

    from mlflow_flagsmith.runtime import RouterRuntime
    from mlflow_flagsmith.serving import create_app

    with ExitStack() as resources:
        app = create_app(
            lambda: RouterRuntime.from_settings(router_settings),
            settings=serve_settings,
            extra_routers=_webhook_routers(router_settings.mlflow_tracking_uri, resources),
        )
        uvicorn.run(
            app,
            host=serve_settings.host,
            port=serve_settings.port,
            workers=1,
            log_level=serve_settings.log_level,
            access_log=False,
            timeout_graceful_shutdown=_graceful_shutdown_seconds(
                router_settings.shutdown_timeout_seconds
            ),
        )
    return EXIT_OK


_ADMIN_CREDENTIAL_ENV = ("MLFLOW_FLAGSMITH_ADMIN_API_URL", "MLFLOW_FLAGSMITH_ADMIN_API_KEY")


def _webhook_routers(tracking_uri: str | None, resources: ExitStack) -> tuple[Any, ...]:
    """The audit webhook router, or nothing when no webhook is configured.

    The webhook is opt-in: it is mounted only when ``MLFLOW_FLAGSMITH_WEBHOOK_SECRET``
    is set or ``MLFLOW_FLAGSMITH_ALLOW_UNSIGNED`` is true, so a plain inference server
    exposes no extra route. Clients it opens are registered on ``resources`` and
    closed after uvicorn returns.
    """
    audit_settings = AuditSettings()
    if audit_settings.webhook_secret is None and not audit_settings.allow_unsigned:
        return ()

    from mlflow import MlflowClient

    from mlflow_flagsmith.adapters.mlflow_tags import MlflowAuditStore
    from mlflow_flagsmith.webhook import WebhookHandler, create_webhook_router

    # Validates the admin settings before any MLflow store is opened.
    experiments, flag_states = _experiment_lookup(resources)
    handler = WebhookHandler(
        audit_settings,
        MlflowAuditStore(MlflowClient(tracking_uri=tracking_uri)),
        experiments,
        flag_states,
    )
    structlog.get_logger(__name__).info("serve.webhook_mounted", path=audit_settings.webhook_path)
    return (create_webhook_router(handler, audit_settings),)


def _experiment_lookup(
    resources: ExitStack,
) -> tuple[FlagsmithExperimentLookup | None, FlagsmithFlagStateLookup | None]:
    """Admin-API lookups for the webhook, when admin credentials are configured.

    Without them the webhook still records a strictly newer environment default, but
    not the cohort split, and an equal-timestamp delivery is ignored: that tie is a
    weight-only edit whose body cannot be ordered. Partially configured admin settings
    are a ``ValidationError`` rather than a silent downgrade.
    """
    if not any(os.environ.get(name) for name in _ADMIN_CREDENTIAL_ENV):
        structlog.get_logger(__name__).warning(
            "serve.webhook_without_experiment_lookup",
            reason=(
                "admin API settings are not configured; experiment cohort tags are skipped "
                "and equal-timestamp deliveries are ignored"
            ),
        )
        return None, None
    admin_settings = AdminSettings()
    client = FlagsmithAdminClient.from_settings(admin_settings)
    resources.callback(client.close)
    return (
        FlagsmithExperimentLookup(client, admin_settings.environment_key),
        FlagsmithFlagStateLookup(client, admin_settings.environment_key),
    )


def _dispatch(args: argparse.Namespace, settings: AdminSettings, deps: CliDeps, out: TextIO) -> int:
    handlers: dict[str, Callable[[], int]] = {
        "sync": lambda: _cmd_sync(args, settings, deps, out),
        "doctor": lambda: _cmd_doctor(args, settings, deps, out),
        "warehouse": lambda: _cmd_warehouse(args, settings, deps, out),
        "experiment": lambda: _cmd_experiment(args, settings, deps, out),
        "webhook": lambda: _cmd_webhook(args, settings, deps, out),
    }
    return handlers[args.command]()


def _emit(
    args: argparse.Namespace,
    out: TextIO,
    title: str,
    plan: Plan,
    result: ApplyResult | None,
    command: str,
) -> int:
    if args.output == "json":
        print(render_json(command, plan, result, apply=args.apply), file=out)
    else:
        print(render_text(title, plan, result, apply=args.apply), file=out)
    return exit_code(plan, apply=args.apply, result=result)


def _should_apply(args: argparse.Namespace, plan: Plan) -> bool:
    return bool(args.apply and plan.changes and not plan.is_blocked)


def _cmd_sync(args: argparse.Namespace, settings: AdminSettings, deps: CliDeps, out: TextIO) -> int:
    weights = parse_weights(args.weights)
    project_id = settings.project()
    model_name, flag_key = settings.model_and_flag()
    admin = deps.admin(settings, args.auth)
    try:
        desired = build_desired_state(
            settings, deps.reader(settings), weights=weights, prune=args.prune, enable=args.enable
        )
        current = read_current_state(admin, project_id, settings.environment_key, flag_key)
        plan = plan_sync(desired, current)
        result = None
        if _should_apply(args, plan):
            executor = SyncExecutor(
                admin,
                project_id=project_id,
                environment_key=settings.environment_key,
                feature_name=flag_key,
            )
            result = executor.apply(plan)
    finally:
        admin.close()
    title = f"sync {model_name} -> flag {flag_key!r}\n  {render_desired_summary(desired)}"
    return _emit(args, out, title, plan, result, "sync")


def _cmd_warehouse(
    args: argparse.Namespace, settings: AdminSettings, deps: CliDeps, out: TextIO
) -> int:
    admin = deps.admin(settings, args.auth)
    try:
        assessment = read_assessment(admin, settings.environment_key)
        plan = _guard_capability(plan_warehouse(assessment, allow_overwrite=args.overwrite), admin)
        result = None
        if _should_apply(args, plan):
            result = WarehouseExecutor(
                admin, settings.environment_key, assessment.connection
            ).apply(plan)
    finally:
        admin.close()
    return _emit(
        args, out, "warehouse ensure (Flagsmith database mode)", plan, result, "warehouse ensure"
    )


def _guard_capability(plan: Plan, admin: FlagsmithAdminPort) -> Plan:
    """Block a plan that has work to do when the server reports Experimentation disabled.

    The dry run is blocked too, so it shows what ``--apply`` would really do.
    """
    if not plan.changes:
        return plan
    reason = experimentation_blocker(admin)
    if reason is None:
        return plan
    return replace(plan, blockers=(*plan.blockers, reason))


def _cmd_doctor(
    args: argparse.Namespace, settings: AdminSettings, deps: CliDeps, out: TextIO
) -> int:
    admin = deps.admin(settings, args.auth)
    try:
        report = run_doctor(admin, deps.reader(settings), settings)
    finally:
        admin.close()
    print(report.to_json() if args.output == "json" else report.render(), file=out)
    return report.exit_code


def _cmd_experiment(
    args: argparse.Namespace, settings: AdminSettings, deps: CliDeps, out: TextIO
) -> int:
    admin = deps.admin(settings, args.auth)
    command = args.experiment_command
    try:
        ctx = read_experiment_context(admin, settings)
        if command == "status":
            report = build_status(admin, ctx, settings.environment_key, args.experiment_id)
            print(
                json.dumps(report.to_dict(), indent=2, sort_keys=True)
                if args.output == "json"
                else report.render(),
                file=out,
            )
            return EXIT_OK
        plan = _plan_experiment(args, settings, ctx)
        if command == "create":
            plan = _guard_capability(plan, admin)
        result = None
        if _should_apply(args, plan):
            result = ExperimentExecutor(admin, ctx, settings.environment_key).apply(plan)
    finally:
        admin.close()
    return _emit(args, out, f"experiment {command}", plan, result, f"experiment {command}")


def _cmd_webhook(
    args: argparse.Namespace, settings: AdminSettings, deps: CliDeps, out: TextIO
) -> int:
    admin = deps.admin(settings, args.auth)
    try:
        return register_webhook_command(args, settings, admin, out)
    finally:
        admin.close()


def _plan_experiment(args: argparse.Namespace, settings: AdminSettings, ctx: Any) -> Plan:
    command = args.experiment_command
    if command == "create":
        _, flag_key = settings.model_and_flag()
        event = args.metric_event
        request = CreateRequest(
            name=args.name or f"{flag_key}-experiment",
            hypothesis=args.hypothesis,
            metric_name=args.metric_name or f"{event} ({args.aggregation})",
            event=event,
            aggregation=args.aggregation,
            direction=args.direction,
            expected_direction=args.expected_direction,
            rollout_percentage=args.rollout_percentage,
            weights=parse_weights(args.weights),
        )
        return plan_create(ctx, request)
    if command == "start":
        return plan_start(ctx, args.experiment_id)
    return plan_complete(ctx, args.experiment_id, args.decision, args.variant)
