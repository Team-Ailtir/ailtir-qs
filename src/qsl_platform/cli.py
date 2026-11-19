"""Command-line entry point."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from qsl_platform import __version__


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""

    parser = argparse.ArgumentParser(
        prog="qsl-platform",
        description="Auditable quantum-gravity survey modelling and experimental design.",
    )
    parser.add_argument("--version", action="version", version=__version__)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command-line interface."""

    build_parser().parse_args(argv)
    return 0
