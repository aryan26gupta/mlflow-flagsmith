"""Minimal command-line entry point."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from mlflow_flagsmith import __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mlflow-flagsmith",
        description="MLflow plugin for routing inference between Model Registry aliases "
        "via Flagsmith.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return a process exit code."""
    parser = build_parser()
    parser.parse_args(argv)
    print(f"mlflow-flagsmith {__version__}")
    return 0
